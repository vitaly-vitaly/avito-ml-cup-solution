// Ultra-Fast OpenMP C++ Engine for TransGraph-Net v1 & LiveGraph-v3 (Strictly LOUO, Zero Labels!)
//
// Extracts TWO unified outputs per candidate row r in a contiguous 4-day window ([-96h, +96h]):
//   1. Chronological Mixed Event Sequence Tensor:
//        seq_f[N, L=20, D=16] (float32, cast to fp16 in Python)
//        seq_c[N, L=20, 3]    (int8: kind in {0:pad, 1:feed_past, 2:feed_fut, 3:hist_past, 4:hist_fut}, et in 0..10, es in 0..30)
//      Slots 0..9:  up to 10 closest same-item feed appearances (3 past + 7 future), EACH with:
//        [dt_h, log1p(|dt_m|), is_fut, obs_f5, df5, obs_phi, dphi, dphi_step, df4,
//         p_other_cavity, sum_comp_p_between, n_other_hist_between (EXPLAINING AWAY!),
//         cos(u_q, u_other), log1p(m_other), is_cold_q, is_cap_q]
//      Slots 10..19: up to 10 closest OTHER-USER history appearances (3 past + 7 future), EACH with:
//        [dt_h, log1p(|dt_m|), is_fut, hpos_norm, inv_hpos, cos(u_q, u_other),
//         is_fav(et==4), is_sim(et==1&es==4), is_feed(et==1&es==1), is_search(et==1&es==2),
//         is_contact(et==2|3), is_order_sold(et==5|6|8|9), hist_overlap_score, 0, is_cold_q, is_cap_q]
//   2. Granular 48-col Transductive Physics Summary Matrix `lgv3[N, 48]` (float32, rate-normalized per 10k local feeds!)
//      Separates fav (1.66x), similar (1.65x/2.39x), feed (1.41x), search (1.31x), contact (1.34x), order/sold (0.99x),
//      full 256-event in-window LOUO co-visitation, exact dt-bucket f5 jumps/drops, and explaining-away ratios!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <omp.h>

extern "C" {

static constexpr int32_t MAX_DT_SEC = 345600;   // +/- 96 hours (full 4-day window!)
static constexpr int32_t FUT_FLOOR_SEC = 128;   // Keep down to 2m so NN learns BOTH 2-16m drop AND 16m+ jump!
static constexpr int SEQ_L = 20;
static constexpr int SEQ_FEED_PAST = 3;
static constexpr int SEQ_FEED_FUT = 7;
static constexpr int SEQ_HIST_PAST = 3;
static constexpr int SEQ_HIST_FUT = 7;
static constexpr int SEQ_D = 16;
static constexpr int N_SUM = 48;

static inline float dot128(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
}

static inline float f5_to_phi(float f5, const float* knots) {
    if (f5 <= 1e-6f) return knots[0];
    float x = f5 * 62.0f;
    if (x <= 0.0f) return knots[0];
    if (x >= 62.0f) return knots[62];
    int idx = static_cast<int>(x);
    if (idx >= 62) idx = 61;
    float frac = x - static_cast<float>(idx);
    return knots[idx] + frac * (knots[idx + 1] - knots[idx]);
}

struct FeedObs {
    int32_t feed;
    int32_t user;
    int32_t ts;
    float f5;
    float f4;
    float p_cav;
    float log_m;
};

struct HistObs {
    int32_t feed;
    int32_t user;
    int32_t ts;
    int16_t rec;
    int8_t et;
    int8_t es;
};

struct PosPair {
    int32_t item;
    int16_t pos;
    int8_t et;
    int8_t es;
};

void extract_transgraph_v1(
    int32_t F,
    const int64_t* co,          // [F + 1]
    const int64_t* ho,          // [F + 1]
    const int32_t* feed_user,   // [F]
    const int32_t* feed_ts,     // [F]
    const float* user_unit,     // [F, 128]
    const int32_t* cand_item,   // [N_cand]
    const float* cand_f5,       // [N_cand]
    const float* cand_f4,       // [N_cand]
    const float* cand_p_cav,    // [N_cand]
    const int32_t* hist_item,   // [N_hist]
    const int8_t* hist_et,      // [N_hist]
    const int8_t* hist_es,      // [N_hist]
    const float* phi_knots,     // [63]
    float* out_seq_f,           // [N_cand, 20, 16]
    int8_t* out_seq_c,          // [N_cand, 20, 3]
    float* out_sum,             // [N_cand, 48]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    const int64_t n_cand = co[F];
    std::memset(out_seq_f, 0, static_cast<size_t>(n_cand) * SEQ_L * SEQ_D * sizeof(float));
    std::memset(out_seq_c, 0, static_cast<size_t>(n_cand) * SEQ_L * 3 * sizeof(int8_t));
    std::memset(out_sum, 0, static_cast<size_t>(n_cand) * N_SUM * sizeof(float));
    if (F <= 1 || n_cand <= 0) return;

    // 1. Local window available feed counts for exact rate normalization (per 10k feeds)
    std::vector<int32_t> ts_sorted(feed_ts, feed_ts + F);
    std::sort(ts_sorted.begin(), ts_sorted.end());
    std::vector<float> k_all(F), k_past(F), k_fut(F);
    for (int32_t f = 0; f < F; ++f) {
        int32_t tf = feed_ts[f];
        auto it_lo = std::lower_bound(ts_sorted.begin(), ts_sorted.end(), tf - MAX_DT_SEC);
        auto it_le = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf);
        auto it_fg = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf + 960);
        auto it_hi = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf + MAX_DT_SEC);
        int32_t n_all = std::max(0, static_cast<int32_t>(it_hi - it_lo) - 1);
        int32_t n_past = std::max(0, static_cast<int32_t>(it_le - it_lo) - 1);
        int32_t n_fut = std::max(0, static_cast<int32_t>(it_hi - it_fg));
        k_all[f] = std::max(static_cast<float>(n_all) / 10000.0f, 0.25f);
        k_past[f] = std::max(static_cast<float>(n_past) / 10000.0f, 0.25f);
        k_fut[f] = std::max(static_cast<float>(n_fut) / 10000.0f, 0.25f);
    }

    // 2. Map unique candidate items -> compact [0..n_uniq-1]
    std::unordered_map<int32_t, int32_t> item2id;
    item2id.reserve(static_cast<size_t>(n_cand / 2 + 1024));
    std::vector<int32_t> cand_cid(n_cand);
    int32_t n_uniq = 0;
    for (int64_t r = 0; r < n_cand; ++r) {
        int32_t it = cand_item[r];
        auto ins = item2id.emplace(it, n_uniq);
        if (ins.second) ++n_uniq;
        cand_cid[r] = ins.first->second;
    }

    // 3. Build chronological feed observation CSR per unique item
    std::vector<int32_t> imp_cnt(n_uniq, 0);
    for (int64_t r = 0; r < n_cand; ++r) imp_cnt[cand_cid[r]]++;
    std::vector<int64_t> imp_off(n_uniq + 1, 0);
    for (int32_t c = 0; c < n_uniq; ++c) imp_off[c + 1] = imp_off[c] + imp_cnt[c];
    std::vector<FeedObs> imp_csr(imp_off[n_uniq]);
    std::vector<int64_t> imp_cur = imp_off;
    for (int32_t f = 0; f < F; ++f) {
        int32_t uf = feed_user[f];
        int32_t tf = feed_ts[f];
        float lm = std::log1p(static_cast<float>(co[f + 1] - co[f]));
        for (int64_t r = co[f]; r < co[f + 1]; ++r) {
            int32_t c = cand_cid[r];
            imp_csr[imp_cur[c]++] = FeedObs{f, uf, tf, cand_f5[r], cand_f4[r], cand_p_cav[r], lm};
        }
    }
    #pragma omp parallel for schedule(dynamic, 4096)
    for (int32_t c = 0; c < n_uniq; ++c) {
        auto b = imp_csr.begin() + imp_off[c];
        auto e = imp_csr.begin() + imp_off[c + 1];
        if (e - b > 1) {
            std::sort(b, e, [](const FeedObs& x, const FeedObs& y) {
                return (x.ts < y.ts) || (x.ts == y.ts && x.feed < y.feed);
            });
        }
    }

    // 4. Build chronological granular history CSR per candidate item (keep strongest event per (feed, item)!)
    // Priority: fav(et=4) > sim(et=1,es=4) > contact(et=2|3) > feed(et=1,es=1) > search(et=1,es=2) > other > order(5,6,8,9)
    auto ev_prio = [](int8_t et, int8_t es) -> int {
        if (et == 4) return 7;
        if (et == 1 && es == 4) return 6;
        if (et == 2 || et == 3) return 5;
        if (et == 1 && es == 1) return 4;
        if (et == 1 && es == 2) return 3;
        if (et == 5 || et == 6 || et == 8 || et == 9) return 1;
        return 2;
    };
    struct DedupH {
        int32_t cid;
        int16_t rec;
        int8_t et;
        int8_t es;
        int prio;
    };
    std::vector<std::vector<DedupH>> pf_h(F);
    #pragma omp parallel for schedule(dynamic, 128)
    for (int32_t f = 0; f < F; ++f) {
        int64_t hb = ho[f], he = ho[f + 1];
        if (hb == he) continue;
        std::vector<DedupH> tmp;
        tmp.reserve(32);
        for (int64_t j = hb; j < he; ++j) {
            auto it = item2id.find(hist_item[j]);
            if (it != item2id.end()) {
                int16_t rec = static_cast<int16_t>(std::min<int64_t>(j - hb, 32767));
                int8_t et = hist_et[j], es = hist_es[j];
                tmp.push_back(DedupH{it->second, rec, et, es, ev_prio(et, es)});
            }
        }
        if (tmp.empty()) continue;
        std::sort(tmp.begin(), tmp.end(), [](const DedupH& a, const DedupH& b) {
            if (a.cid != b.cid) return a.cid < b.cid;
            if (a.prio != b.prio) return a.prio > b.prio;
            return a.rec < b.rec;
        });
        size_t w = 0;
        for (size_t i = 0; i < tmp.size(); ++i) {
            if (w > 0 && tmp[i].cid == tmp[w - 1].cid) {
                if (tmp[i].rec < tmp[w - 1].rec) tmp[w - 1].rec = tmp[i].rec;
            } else {
                tmp[w++] = tmp[i];
            }
        }
        tmp.resize(w);
        pf_h[f].swap(tmp);
    }
    std::vector<int32_t> h_cnt(n_uniq, 0);
    for (int32_t f = 0; f < F; ++f) for (const auto& d : pf_h[f]) h_cnt[d.cid]++;
    std::vector<int64_t> h_off(n_uniq + 1, 0);
    for (int32_t c = 0; c < n_uniq; ++c) h_off[c + 1] = h_off[c] + h_cnt[c];
    std::vector<HistObs> h_csr(h_off[n_uniq]);
    std::vector<int64_t> h_cur = h_off;
    for (int32_t f = 0; f < F; ++f) {
        int32_t uf = feed_user[f], tf = feed_ts[f];
        for (const auto& d : pf_h[f]) {
            h_csr[h_cur[d.cid]++] = HistObs{f, uf, tf, d.rec, d.et, d.es};
        }
        std::vector<DedupH>().swap(pf_h[f]);
    }
    #pragma omp parallel for schedule(dynamic, 4096)
    for (int32_t c = 0; c < n_uniq; ++c) {
        auto b = h_csr.begin() + h_off[c];
        auto e = h_csr.begin() + h_off[c + 1];
        if (e - b > 1) {
            std::sort(b, e, [](const HistObs& x, const HistObs& y) {
                return (x.ts < y.ts) || (x.ts == y.ts && x.feed < y.feed);
            });
        }
    }

    // 5. Build sorted full-256 history lookup per feed for exact 0-lag in-window co-visitation!
    std::vector<int64_t> fh_off(F + 1, 0);
    for (int32_t f = 0; f < F; ++f) fh_off[f + 1] = fh_off[f] + (ho[f + 1] - ho[f]);
    std::vector<PosPair> fh_pairs(fh_off[F]);
    #pragma omp parallel for schedule(static, 256)
    for (int32_t f = 0; f < F; ++f) {
        int64_t hb = ho[f], len = ho[f + 1] - hb;
        PosPair* dst = fh_pairs.data() + fh_off[f];
        for (int64_t k = 0; k < len; ++k) {
            dst[k] = PosPair{hist_item[hb + k], static_cast<int16_t>(k), hist_et[hb + k], hist_es[hb + k]};
        }
        std::sort(dst, dst + len, [](const PosPair& a, const PosPair& b) {
            return (a.item < b.item) || (a.item == b.item && a.pos < b.pos);
        });
    }

    // 6. Main parallel extraction per feed f!
    #pragma omp parallel for schedule(dynamic, 64)
    for (int32_t f = 0; f < F; ++f) {
        const int32_t uf = feed_user[f];
        const int32_t tf = feed_ts[f];
        const float* uq = user_unit + static_cast<int64_t>(f) * 128;
        const float inv_ka = 1.0f / k_all[f];
        const float inv_kp = 1.0f / k_past[f];
        const float inv_kf = 1.0f / k_fut[f];

        const int64_t qh_b = fh_off[f], qh_e = fh_off[f + 1];
        const int32_t qh_len = static_cast<int32_t>(qh_e - qh_b);

        for (int64_t r = co[f]; r < co[f + 1]; ++r) {
            const int32_t c = cand_cid[r];
            const int32_t q_it = cand_item[r];
            const float q_f5 = cand_f5[r];
            const float q_f4 = cand_f4[r];
            const float q_phi = f5_to_phi(q_f5, phi_knots);
            const float is_cold_q = (q_f5 > 0.001f && q_f5 < 0.017f) ? 1.0f : 0.0f;
            const float is_cap_q = (q_f5 > 0.983f) ? 1.0f : 0.0f;

            float* sf_base = out_seq_f + r * (SEQ_L * SEQ_D);
            int8_t* sc_base = out_seq_c + r * (SEQ_L * 3);
            float* sm = out_sum + r * N_SUM;

            // ---- A. Gather valid LOUO history observations for item c ----
            const int64_t hb = h_off[c], he = h_off[c + 1];
            std::vector<int64_t> hp_idx, hf_idx;
            // Summary accumulators
            float h_fut_all = 0, h_fut_fav = 0, h_fut_sim = 0, h_fut_feed = 0, h_fut_srch = 0, h_fut_cnt = 0, h_fut_ord = 0;
            float h_past_all = 0, h_past_fav = 0, h_past_sim = 0, h_past_feed = 0, h_past_cnt = 0, h_past_ord = 0;
            float h_fut_minrec = 300.0f, h_fut_fav_minrec = 300.0f, h_fut_maxcos = -1.0f, h_past_maxcos = -1.0f;
            float h_fut_cos_w = 0.0f, h_fut_rec_w = 0.0f;
            // Co-visitation accumulators (0-day-lag in-window!)
            float cov_all = 0, cov_fut = 0, cov_invd = 0, cov_fav = 0, cov_feed = 0, cov_cos = 0;

            for (int64_t j = hb; j < he; ++j) {
                const HistObs& ho_j = h_csr[j];
                if (ho_j.feed == f) continue;
                if (uf > 0 && ho_j.user == uf) continue;
                int32_t dt = ho_j.ts - tf;
                if (std::abs(dt) > MAX_DT_SEC) continue;

                float ucos = dot128(uq, user_unit + static_cast<int64_t>(ho_j.feed) * 128);
                bool is_fav = (ho_j.et == 4);
                bool is_sim = (ho_j.et == 1 && ho_j.es == 4);
                bool is_feed = (ho_j.et == 1 && ho_j.es == 1);
                bool is_srch = (ho_j.et == 1 && ho_j.es == 2);
                bool is_cnt = (ho_j.et == 2 || ho_j.et == 3);
                bool is_ord = (ho_j.et == 5 || ho_j.et == 6 || ho_j.et == 8 || ho_j.et == 9);

                // Check 0-lag co-visitation with query user's history (merge-join on sorted item lists, excluding q_it!)
                float ov_score = 0.0f;
                if (qh_len > 0) {
                    int64_t ob = fh_off[ho_j.feed], oe = fh_off[ho_j.feed + 1];
                    int64_t p1 = qh_b, p2 = ob;
                    while (p1 < qh_e && p2 < oe) {
                        int32_t i1 = fh_pairs[p1].item, i2 = fh_pairs[p2].item;
                        if (i1 == i2) {
                            if (i1 != q_it && i1 > 0) {
                                float w = 1.0f / (1.0f + 0.1f * static_cast<float>(fh_pairs[p1].pos) + 0.1f * static_cast<float>(std::abs(fh_pairs[p2].pos - ho_j.rec)));
                                ov_score += w;
                            }
                            ++p1; ++p2;
                        } else if (i1 < i2) {
                            ++p1;
                        } else {
                            ++p2;
                        }
                    }
                    if (ov_score > 0.0f) {
                        cov_all += 1.0f;
                        cov_invd += ov_score;
                        if (dt > 960) cov_fut += 1.0f;
                        if (is_fav) cov_fav += ov_score;
                        if (is_feed) cov_feed += ov_score;
                        cov_cos += ov_score * std::max(0.0f, ucos);
                    }
                }

                if (dt > 960) {
                    hf_idx.push_back(j);
                    h_fut_all += 1.0f;
                    if (is_fav) { h_fut_fav += 1.0f; h_fut_fav_minrec = std::min(h_fut_fav_minrec, static_cast<float>(ho_j.rec)); }
                    if (is_sim) h_fut_sim += 1.0f;
                    if (is_feed) h_fut_feed += 1.0f;
                    if (is_srch) h_fut_srch += 1.0f;
                    if (is_cnt) h_fut_cnt += 1.0f;
                    if (is_ord) h_fut_ord += 1.0f;
                    h_fut_minrec = std::min(h_fut_minrec, static_cast<float>(ho_j.rec));
                    h_fut_maxcos = std::max(h_fut_maxcos, ucos);
                    float rw = 1.0f / (1.0f + 0.05f * static_cast<float>(ho_j.rec));
                    h_fut_rec_w += rw * (is_ord ? 0.0f : (is_fav ? 1.8f : (is_sim ? 1.6f : 1.0f)));
                    h_fut_cos_w += std::max(0.0f, ucos) * rw * (is_ord ? 0.0f : 1.0f);
                } else if (dt <= 0) {
                    hp_idx.push_back(j);
                    h_past_all += 1.0f;
                    if (is_fav) h_past_fav += 1.0f;
                    if (is_sim) h_past_sim += 1.0f;
                    if (is_feed) h_past_feed += 1.0f;
                    if (is_cnt) h_past_cnt += 1.0f;
                    if (is_ord) h_past_ord += 1.0f;
                    h_past_maxcos = std::max(h_past_maxcos, ucos);
                }
            }

            // Fill history sequence slots [10..12 past (closest 3), 13..19 future (closest 7)]
            int n_hp = static_cast<int>(hp_idx.size());
            int p_start = std::max(0, n_hp - SEQ_HIST_PAST);
            for (int k = 0; k < std::min(n_hp, SEQ_HIST_PAST); ++k) {
                const HistObs& ho_j = h_csr[hp_idx[p_start + k]];
                int slot = 10 + k;
                float dt_s = static_cast<float>(ho_j.ts - tf);
                float ucos = dot128(uq, user_unit + static_cast<int64_t>(ho_j.feed) * 128);
                float* dst = sf_base + slot * SEQ_D;
                dst[0] = dt_s / 3600.0f;
                dst[1] = std::log1p(std::fabs(dt_s) / 60.0f);
                dst[2] = 0.0f;
                dst[3] = static_cast<float>(ho_j.rec) / 256.0f;
                dst[4] = 1.0f / (1.0f + static_cast<float>(ho_j.rec));
                dst[5] = ucos;
                dst[6] = (ho_j.et == 4) ? 1.0f : 0.0f;
                dst[7] = (ho_j.et == 1 && ho_j.es == 4) ? 1.0f : 0.0f;
                dst[8] = (ho_j.et == 1 && ho_j.es == 1) ? 1.0f : 0.0f;
                dst[9] = (ho_j.et == 1 && ho_j.es == 2) ? 1.0f : 0.0f;
                dst[10] = (ho_j.et == 2 || ho_j.et == 3) ? 1.0f : 0.0f;
                dst[11] = (ho_j.et == 5 || ho_j.et == 6 || ho_j.et == 8 || ho_j.et == 9) ? 1.0f : 0.0f;
                dst[12] = 0.0f;
                dst[13] = 0.0f;
                dst[14] = is_cold_q;
                dst[15] = is_cap_q;
                sc_base[slot * 3 + 0] = 3;
                sc_base[slot * 3 + 1] = std::max<int8_t>(0, std::min<int8_t>(10, ho_j.et));
                sc_base[slot * 3 + 2] = std::max<int8_t>(0, std::min<int8_t>(30, ho_j.es));
            }
            int n_hf = static_cast<int>(hf_idx.size());
            for (int k = 0; k < std::min(n_hf, SEQ_HIST_FUT); ++k) {
                const HistObs& ho_j = h_csr[hf_idx[k]];
                int slot = 13 + k;
                float dt_s = static_cast<float>(ho_j.ts - tf);
                float ucos = dot128(uq, user_unit + static_cast<int64_t>(ho_j.feed) * 128);
                float* dst = sf_base + slot * SEQ_D;
                dst[0] = dt_s / 3600.0f;
                dst[1] = std::log1p(std::fabs(dt_s) / 60.0f);
                dst[2] = 1.0f;
                dst[3] = static_cast<float>(ho_j.rec) / 256.0f;
                dst[4] = 1.0f / (1.0f + static_cast<float>(ho_j.rec));
                dst[5] = ucos;
                dst[6] = (ho_j.et == 4) ? 1.0f : 0.0f;
                dst[7] = (ho_j.et == 1 && ho_j.es == 4) ? 1.0f : 0.0f;
                dst[8] = (ho_j.et == 1 && ho_j.es == 1) ? 1.0f : 0.0f;
                dst[9] = (ho_j.et == 1 && ho_j.es == 2) ? 1.0f : 0.0f;
                dst[10] = (ho_j.et == 2 || ho_j.et == 3) ? 1.0f : 0.0f;
                dst[11] = (ho_j.et == 5 || ho_j.et == 6 || ho_j.et == 8 || ho_j.et == 9) ? 1.0f : 0.0f;
                dst[12] = 0.0f;
                dst[13] = 0.0f;
                dst[14] = is_cold_q;
                dst[15] = is_cap_q;
                sc_base[slot * 3 + 0] = 4;
                sc_base[slot * 3 + 1] = std::max<int8_t>(0, std::min<int8_t>(10, ho_j.et));
                sc_base[slot * 3 + 2] = std::max<int8_t>(0, std::min<int8_t>(30, ho_j.es));
            }

            // ---- B. Gather valid LOUO feed observations (f5 trajectory + competing feeds + EXPLAINING AWAY!) ----
            const int64_t ib = imp_off[c], ie = imp_off[c + 1];
            std::vector<int64_t> fp_idx, ff_idx;
            float imp_fut_cnt = 0, imp_past_cnt = 0, imp_maxcos_all = -1.0f;
            float df5_16_60 = 0, df5_1_4h = 0, df5_4_24h = 0, dphi_16_60 = 0, dphi_1_4h = 0;
            float drop_2_16 = 0, cold_jump = 0, cold_miss = 0;
            float exp_away_hist = 0, exp_away_comp = 0;
            bool got_16_60 = false, got_1_4h = false, got_4_24h = false, got_2_16 = false;

            for (int64_t j = ib; j < ie; ++j) {
                const FeedObs& fo_j = imp_csr[j];
                if (fo_j.feed == f) continue;
                if (uf > 0 && fo_j.user == uf) continue;
                int32_t dt = fo_j.ts - tf;
                if (std::abs(dt) > MAX_DT_SEC) continue;
                float ucos = dot128(uq, user_unit + static_cast<int64_t>(fo_j.feed) * 128);
                imp_maxcos_all = std::max(imp_maxcos_all, ucos);
                if (dt > 0) {
                    ff_idx.push_back(j);
                    imp_fut_cnt += 1.0f;
                    float df5 = fo_j.f5 - q_f5;
                    float dphi = f5_to_phi(fo_j.f5, phi_knots) - q_phi;
                    if (dt >= 128 && dt < 960 && !got_2_16) { drop_2_16 = (df5 < -1e-6f) ? 1.0f : 0.0f; got_2_16 = true; }
                    if (dt >= 960 && dt < 3600 && !got_16_60) { df5_16_60 = df5; dphi_16_60 = dphi; got_16_60 = true; }
                    if (dt >= 3600 && dt < 14400 && !got_1_4h) { df5_1_4h = df5; dphi_1_4h = dphi; got_1_4h = true; }
                    if (dt >= 14400 && dt <= 86400 && !got_4_24h) { df5_4_24h = df5; got_4_24h = true; }
                    if (is_cold_q > 0.5f && dt >= 960 && dt <= 14400) {
                        if (df5 > 1e-4f) cold_jump = 1.0f;
                        else if (dt >= 2100) cold_miss = 1.0f;
                    }
                } else {
                    fp_idx.push_back(j);
                    imp_past_cnt += 1.0f;
                }
            }

            // Fill feed past slots [0..2] (closest 3 past feeds, chronological)
            int n_fp = static_cast<int>(fp_idx.size());
            int fp_start = std::max(0, n_fp - SEQ_FEED_PAST);
            float prev_phi = q_phi;
            for (int k = 0; k < std::min(n_fp, SEQ_FEED_PAST); ++k) {
                const FeedObs& fo_j = imp_csr[fp_idx[fp_start + k]];
                int slot = k;
                float dt_s = static_cast<float>(fo_j.ts - tf);
                float ophi = f5_to_phi(fo_j.f5, phi_knots);
                float ucos = dot128(uq, user_unit + static_cast<int64_t>(fo_j.feed) * 128);
                float* dst = sf_base + slot * SEQ_D;
                dst[0] = dt_s / 3600.0f;
                dst[1] = std::log1p(std::fabs(dt_s) / 60.0f);
                dst[2] = 0.0f;
                dst[3] = fo_j.f5;
                dst[4] = fo_j.f5 - q_f5;
                dst[5] = ophi;
                dst[6] = ophi - q_phi;
                dst[7] = (k == 0) ? (ophi - q_phi) : (ophi - prev_phi);
                dst[8] = fo_j.f4 - q_f4;
                dst[9] = fo_j.p_cav;
                dst[10] = 0.0f;
                dst[11] = 0.0f;
                dst[12] = ucos;
                dst[13] = fo_j.log_m;
                dst[14] = is_cold_q;
                dst[15] = is_cap_q;
                sc_base[slot * 3 + 0] = 1;
                prev_phi = ophi;
            }

            // Fill feed future slots [3..9] (closest 7 future feeds, WITH exact sum_comp_p_between & n_other_hist_between!)
            int n_ff = static_cast<int>(ff_idx.size());
            float run_comp = 0.0f;
            prev_phi = q_phi;
            for (int k = 0; k < std::min(n_ff, SEQ_FEED_FUT); ++k) {
                const FeedObs& fo_j = imp_csr[ff_idx[k]];
                int slot = 3 + k;
                float dt_s = static_cast<float>(fo_j.ts - tf);
                float ophi = f5_to_phi(fo_j.f5, phi_knots);
                float ucos = dot128(uq, user_unit + static_cast<int64_t>(fo_j.feed) * 128);
                // Count OTHER users' recent history events in (tf, fo_j.ts + 1800] -> EXACT EXPLAINING AWAY!
                float n_hb = 0.0f;
                for (int64_t hj : hf_idx) {
                    const HistObs& h_o = h_csr[hj];
                    if (h_o.ts > tf && h_o.ts <= fo_j.ts + 1800 && h_o.rec < 40) {
                        n_hb += (h_o.et == 1 && h_o.es == 1) ? 1.0f : (h_o.et >= 2 ? 0.8f : 0.3f);
                    }
                }
                if (k == 0) {
                    exp_away_hist = n_hb;
                    exp_away_comp = run_comp;
                }
                float* dst = sf_base + slot * SEQ_D;
                dst[0] = dt_s / 3600.0f;
                dst[1] = std::log1p(std::fabs(dt_s) / 60.0f);
                dst[2] = 1.0f;
                dst[3] = fo_j.f5;
                dst[4] = fo_j.f5 - q_f5;
                dst[5] = ophi;
                dst[6] = ophi - q_phi;
                dst[7] = ophi - prev_phi;
                dst[8] = fo_j.f4 - q_f4;
                dst[9] = fo_j.p_cav;
                dst[10] = run_comp;
                dst[11] = std::log1p(n_hb);
                dst[12] = ucos;
                dst[13] = fo_j.log_m;
                dst[14] = is_cold_q;
                dst[15] = is_cap_q;
                sc_base[slot * 3 + 0] = 2;
                prev_phi = ophi;
                run_comp += fo_j.p_cav;
            }

            // ---- C. Populate 48-col Granular Summary `lgv3` (strictly parity rate-normalized!) ----
            sm[0]  = std::log1p(h_fut_all * inv_kf);
            sm[1]  = std::log1p(h_fut_fav * inv_kf);
            sm[2]  = std::log1p(h_fut_sim * inv_kf);
            sm[3]  = std::log1p(h_fut_feed * inv_kf);
            sm[4]  = std::log1p(h_fut_srch * inv_kf);
            sm[5]  = std::log1p(h_fut_cnt * inv_kf);
            sm[6]  = std::log1p(h_fut_ord * inv_kf);
            sm[7]  = (h_fut_all > 0) ? (1.0f / (1.0f + h_fut_minrec)) : 0.0f;
            sm[8]  = (h_fut_fav > 0) ? (1.0f / (1.0f + h_fut_fav_minrec)) : 0.0f;
            sm[9]  = (h_fut_all > 0) ? h_fut_maxcos : 0.0f;
            sm[10] = std::log1p(h_fut_rec_w * inv_kf);
            sm[11] = std::log1p(h_fut_cos_w * inv_kf);
            // Non-order positive-lift future hist ratio
            sm[12] = (h_fut_all > 0) ? (h_fut_fav + h_fut_sim + h_fut_feed + h_fut_cnt) / (h_fut_all + 1.0f) : 0.0f;
            sm[13] = (h_fut_all > 0) ? h_fut_ord / (h_fut_all + 1.0f) : 0.0f;

            sm[14] = std::log1p(h_past_all * inv_kp);
            sm[15] = std::log1p(h_past_fav * inv_kp);
            sm[16] = std::log1p(h_past_sim * inv_kp);
            sm[17] = std::log1p(h_past_feed * inv_kp);
            sm[18] = std::log1p(h_past_cnt * inv_kp);
            sm[19] = std::log1p(h_past_ord * inv_kp);
            sm[20] = (h_past_all > 0) ? h_past_maxcos : 0.0f;
            // Momentum: future vs past rate ratio!
            sm[21] = std::log1p(h_fut_all * inv_kf) - std::log1p(h_past_all * inv_kp);
            sm[22] = std::log1p((h_fut_fav + h_fut_sim + h_fut_feed) * inv_kf) - std::log1p((h_past_fav + h_past_sim + h_past_feed) * inv_kp);

            // 0-lag full-256 in-window co-visitation!
            sm[23] = std::log1p(cov_all * inv_ka);
            sm[24] = std::log1p(cov_fut * inv_kf);
            sm[25] = std::log1p(cov_invd * inv_ka);
            sm[26] = std::log1p(cov_fav * inv_ka);
            sm[27] = std::log1p(cov_feed * inv_ka);
            sm[28] = std::log1p(cov_cos * inv_ka);

            // Impression & f5 trajectory + explaining-away summaries!
            sm[29] = std::log1p(imp_fut_cnt * inv_kf);
            sm[30] = std::log1p(imp_past_cnt * inv_kp);
            sm[31] = (imp_fut_cnt + imp_past_cnt > 0) ? imp_maxcos_all : 0.0f;
            sm[32] = df5_16_60;
            sm[33] = df5_1_4h;
            sm[34] = df5_4_24h;
            sm[35] = dphi_16_60;
            sm[36] = dphi_1_4h;
            sm[37] = drop_2_16;
            sm[38] = cold_jump;
            sm[39] = cold_miss;
            sm[40] = std::log1p(exp_away_hist);
            sm[41] = exp_away_comp;
            sm[42] = (dphi_16_60 > 0.0f) ? dphi_16_60 / (1.0f + exp_away_hist + 5.0f * exp_away_comp) : dphi_16_60;
            sm[43] = (dphi_1_4h > 0.0f) ? dphi_1_4h / (1.0f + exp_away_hist + 5.0f * exp_away_comp) : dphi_1_4h;
            sm[44] = (imp_fut_cnt > 0) ? 1.0f : 0.0f;
            sm[45] = (h_fut_all > 0) ? 1.0f : 0.0f;
            sm[46] = (imp_past_cnt > 0) ? 1.0f : 0.0f;
            sm[47] = (h_past_all > 0) ? 1.0f : 0.0f;
        }
    }
}

}  // extern "C"
