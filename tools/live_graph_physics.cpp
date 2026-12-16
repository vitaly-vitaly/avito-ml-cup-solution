// Ultra-Fast OpenMP C++ Engine for LIVE-GRAPH Real-Time In-Window Physics (36 features/candidate):
//   Group A (0..10, 35): Real-Time Taste-Twin Co-Retrieval within |dt| <= 72h
//   Group B (11..23, 32..34): Cross-User Real-Time & Future-History Counter-Physics within |dt| <= 72h (deduped per feed)
//   Group C (24..31): Real-Time Distance-Weighted In-Split Co-Visitation (excluding cand_item itself!) & Co-Retrieval
//
// Strictly Leave-One-User-Out (excludes own feed_f AND same user_id when user_id > 0), ZERO labels,
// bounded local +/-72h window, and EVERY count/sum is rate-normalized by available local window feeds (per 10k feeds)
// so train_292k (6 shards), val (72h), test_pub (first 35.5h of 96h), and test_priv (last 60.5h of 96h) share exact parity!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <omp.h>

extern "C" {

static constexpr int32_t MAX_DT_SEC = 259200;  // 72 hours exact local window
static constexpr int32_t FUT_FLOOR_SEC = 960;  // 16m empirical ingestion floor
static constexpr int N_FEATS = 36;

static inline float dot128(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
}

static inline float cos128_unit_raw(const float* unit_a, const float* raw_b) {
    float dot = 0.0f, ss = 0.0f;
    for (int d = 0; d < 128; ++d) {
        float bv = raw_b[d];
        dot += unit_a[d] * bv;
        ss += bv * bv;
    }
    return (ss > 1e-12f) ? (dot / std::sqrt(ss)) : 0.0f;
}

struct ImpEntry {
    int32_t feed;
    int32_t user;
    int32_t ts;
    float s1;
};

struct HistEntry {
    int32_t feed;
    int32_t user;
    int32_t ts;
    int16_t rec;
    uint8_t flags;  // bit 0: has (et==1 && es==1), bit 1: has (et > 1)
};

// Compute 36 LIVE-GRAPH features for a single contiguous window/shard of F feeds.
// Outputs out[n_cand * 36] in float32.
void compute_live_graph_36(
    int32_t F,
    const int64_t* co,          // [F + 1]
    const int64_t* ho,          // [F + 1]
    const int32_t* feed_user,   // [F]
    const int32_t* feed_ts,     // [F]
    const float* user_unit,     // [F, 128]
    const float* hdec_unit,     // [F, 128]
    const int32_t* cand_item,   // [N_cand]
    const float* cand_s1,       // [N_cand]
    const int32_t* hist_item,   // [N_hist]
    const int8_t* hist_et,      // [N_hist]
    const int8_t* hist_es,      // [N_hist]
    float* out,                 // [N_cand, 36]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    const int64_t n_cand = co[F];
    std::memset(out, 0, static_cast<size_t>(n_cand) * N_FEATS * sizeof(float));
    if (F <= 1 || n_cand <= 0) return;

    // 1. Precompute sorted feed timestamps for exact local +/-72h available feed counts per feed f!
    std::vector<int32_t> ts_sorted(feed_ts, feed_ts + F);
    std::sort(ts_sorted.begin(), ts_sorted.end());
    std::vector<float> k_all(F), k_past(F), k_fut(F);
    for (int32_t f = 0; f < F; ++f) {
        int32_t tf = feed_ts[f];
        auto it_lo = std::lower_bound(ts_sorted.begin(), ts_sorted.end(), tf - MAX_DT_SEC);
        auto it_le = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf);
        auto it_fg = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf + FUT_FLOOR_SEC);
        auto it_hi = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf + MAX_DT_SEC);
        int32_t n_all = static_cast<int32_t>(it_hi - it_lo) - 1;
        int32_t n_past = static_cast<int32_t>(it_le - it_lo) - 1;
        int32_t n_fut = static_cast<int32_t>(it_hi - it_fg);
        k_all[f] = std::max(static_cast<float>(std::max(0, n_all)) / 10000.0f, 0.25f);
        k_past[f] = std::max(static_cast<float>(std::max(0, n_past)) / 10000.0f, 0.25f);
        k_fut[f] = std::max(static_cast<float>(std::max(0, n_fut)) / 10000.0f, 0.25f);
    }

    // 2. Map unique candidate items to compact IDs [0..n_uniq-1]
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

    // 3. Build impression CSR
    std::vector<int32_t> imp_cnt_tot(n_uniq, 0);
    for (int64_t r = 0; r < n_cand; ++r) imp_cnt_tot[cand_cid[r]]++;
    std::vector<int64_t> imp_off(n_uniq + 1, 0);
    for (int32_t c = 0; c < n_uniq; ++c) imp_off[c + 1] = imp_off[c] + imp_cnt_tot[c];
    std::vector<ImpEntry> imp_csr(imp_off[n_uniq]);
    std::vector<int64_t> imp_cur = imp_off;
    for (int32_t f = 0; f < F; ++f) {
        int32_t uf = feed_user[f];
        int32_t tf = feed_ts[f];
        for (int64_t r = co[f]; r < co[f + 1]; ++r) {
            int32_t c = cand_cid[r];
            imp_csr[imp_cur[c]++] = ImpEntry{f, uf, tf, cand_s1[r]};
        }
    }

    // 4. Build deduplicated-per-feed history CSR for candidate items ONLY!
    struct DedupRec {
        int32_t cid;
        int16_t rec;
        uint8_t flags;
    };
    std::vector<int32_t> h_cnt_tot(n_uniq, 0);
    std::vector<std::vector<DedupRec>> per_feed_h(F);
    #pragma omp parallel for schedule(dynamic, 128)
    for (int32_t f = 0; f < F; ++f) {
        int64_t hb = ho[f], he = ho[f + 1];
        if (hb == he) continue;
        std::vector<DedupRec> tmp;
        tmp.reserve(static_cast<size_t>(std::min<int64_t>(he - hb, 64)));
        for (int64_t j = hb; j < he; ++j) {
            auto it = item2id.find(hist_item[j]);
            if (it != item2id.end()) {
                int16_t rec = static_cast<int16_t>(std::min<int64_t>(j - hb, 32767));
                uint8_t fl = 0;
                if (hist_et[j] == 1 && hist_es[j] == 1) fl |= 1;
                if (hist_et[j] > 1) fl |= 2;
                tmp.push_back(DedupRec{it->second, rec, fl});
            }
        }
        if (tmp.empty()) continue;
        std::sort(tmp.begin(), tmp.end(), [](const DedupRec& a, const DedupRec& b) {
            return (a.cid < b.cid) || (a.cid == b.cid && a.rec < b.rec);
        });
        size_t w = 0;
        for (size_t i = 0; i < tmp.size(); ++i) {
            if (w > 0 && tmp[i].cid == tmp[w - 1].cid) {
                tmp[w - 1].flags |= tmp[i].flags;
            } else {
                tmp[w++] = tmp[i];
            }
        }
        tmp.resize(w);
        per_feed_h[f].swap(tmp);
    }
    for (int32_t f = 0; f < F; ++f) {
        for (const auto& d : per_feed_h[f]) h_cnt_tot[d.cid]++;
    }
    std::vector<int64_t> h_off(n_uniq + 1, 0);
    for (int32_t c = 0; c < n_uniq; ++c) h_off[c + 1] = h_off[c] + h_cnt_tot[c];
    std::vector<HistEntry> h_csr(h_off[n_uniq]);
    std::vector<int64_t> h_cur = h_off;
    for (int32_t f = 0; f < F; ++f) {
        int32_t uf = feed_user[f];
        int32_t tf = feed_ts[f];
        for (const auto& d : per_feed_h[f]) {
            h_csr[h_cur[d.cid]++] = HistEntry{f, uf, tf, d.rec, d.flags};
        }
        std::vector<DedupRec>().swap(per_feed_h[f]);
    }

    // 5. Build sorted per-feed history item->pos lookup (top 128 events per feed) for fast covisitation!
    struct PosPair {
        int32_t item;
        int16_t pos;
    };
    std::vector<int64_t> fh_off(F + 1, 0);
    for (int32_t f = 0; f < F; ++f) {
        int64_t len = std::min<int64_t>(ho[f + 1] - ho[f], 128);
        fh_off[f + 1] = fh_off[f] + len;
    }
    std::vector<PosPair> fh_pairs(fh_off[F]);
    #pragma omp parallel for schedule(static, 256)
    for (int32_t f = 0; f < F; ++f) {
        int64_t hb = ho[f];
        int64_t len = fh_off[f + 1] - fh_off[f];
        PosPair* dst = fh_pairs.data() + fh_off[f];
        for (int64_t k = 0; k < len; ++k) {
            dst[k] = PosPair{hist_item[hb + k], static_cast<int16_t>(k)};
        }
        std::sort(dst, dst + len, [](const PosPair& a, const PosPair& b) {
            return (a.item < b.item) || (a.item == b.item && a.pos < b.pos);
        });
    }

    // Fast sorted-merge intersection between feed f's history and feed v's history,
    // STRICTLY excluding target_item so co-visitation never contaminates with trivial in_hist!
    auto eval_covis_pair = [&](int32_t f, int32_t v, int32_t target_item, int16_t target_pos_v, float& best_dist_out) -> float {
        int64_t fb = fh_off[f], fe = fh_off[f + 1];
        int64_t vb = fh_off[v], ve = fh_off[v + 1];
        if (fb == fe || vb == ve) return 0.0f;
        float acc = 0.0f;
        int64_t i = fb, j = vb;
        while (i < fe && j < ve) {
            int32_t xi = fh_pairs[i].item;
            int32_t xj = fh_pairs[j].item;
            if (xi < xj) {
                ++i;
            } else if (xj < xi) {
                ++j;
            } else {
                if (xi != target_item) {
                    float u_rec_w = 1.0f / (1.0f + static_cast<float>(fh_pairs[i].pos) / 16.0f);
                    if (target_pos_v < 0) {
                        acc += u_rec_w * (1.0f / (1.0f + static_cast<float>(fh_pairs[j].pos) / 16.0f));
                    } else {
                        int32_t best_d = 9999;
                        int64_t jj = j;
                        while (jj < ve && fh_pairs[jj].item == xi) {
                            int32_t d = std::abs(static_cast<int32_t>(fh_pairs[jj].pos) - static_cast<int32_t>(target_pos_v));
                            if (d < best_d) best_d = d;
                            ++jj;
                        }
                        if (static_cast<float>(best_d) < best_dist_out) best_dist_out = static_cast<float>(best_d);
                        acc += u_rec_w / (1.0f + static_cast<float>(best_d));
                    }
                }
                while (i < fe && fh_pairs[i].item == xi) ++i;
                while (j < ve && fh_pairs[j].item == xi) ++j;
            }
        }
        return acc;
    };

    // 6. Parallel per-feed feature extraction!
    #pragma omp parallel for schedule(dynamic, 64)
    for (int32_t f = 0; f < F; ++f) {
        const int32_t uf = feed_user[f];
        const int32_t tf = feed_ts[f];
        const float* uu = user_unit + static_cast<size_t>(f) * 128;
        const float* hu = hdec_unit + static_cast<size_t>(f) * 128;
        const float ka = k_all[f];
        const float kp = k_past[f];
        const float kf = k_fut[f];
        const bool has_h = (fh_off[f + 1] > fh_off[f]);

        float usum[128], hsum[128], fusum[128];

        for (int64_t r = co[f]; r < co[f + 1]; ++r) {
            const int32_t c = cand_cid[r];
            const int32_t c_item = cand_item[r];
            float* dst = out + r * N_FEATS;

            // --- Group A: Other impressions of item c in local +/-72h window (LOO) ---
            int64_t ib = imp_off[c], ie = imp_off[c + 1];
            int64_t i_len = ie - ib;
            int64_t i_step = (i_len + 255) / 256;
            int64_t coret_sub = std::max<int64_t>(1, ((i_len + i_step - 1) / i_step + 63) / 64);
            int32_t n_oth = 0;
            int32_t n_tw55_cnt = 0;
            std::memset(usum, 0, sizeof(usum));
            std::memset(hsum, 0, sizeof(hsum));
            float ucos_max = -1.0f, hcos_max = -1.0f;
            float tw55 = 0.0f, tw65 = 0.0f;
            float s1_sum = 0.0f, s1_wsum = 0.0f, s1_wtot = 0.0f;
            float coret_cnt = 0.0f;
            int64_t idx_i = 0;

            for (int64_t p = ib; p < ie; p += i_step, ++idx_i) {
                const ImpEntry& e = imp_csr[p];
                if (e.feed == f || (uf > 0 && e.user == uf)) continue;
                int32_t dt = e.ts - tf;
                if (dt < -MAX_DT_SEC || dt > MAX_DT_SEC) continue;
                const float* uv = user_unit + static_cast<size_t>(e.feed) * 128;
                const float* hv = hdec_unit + static_cast<size_t>(e.feed) * 128;
                float cu = dot128(uu, uv);
                float ch = dot128(hu, hv);
                if (cu > ucos_max) ucos_max = cu;
                if (ch > hcos_max) hcos_max = ch;
                if (cu > 0.55f) {
                    tw55 += (cu - 0.55f);
                    n_tw55_cnt++;
                }
                if (cu > 0.65f) tw65 += (cu - 0.65f);
                for (int d = 0; d < 128; ++d) {
                    usum[d] += uv[d];
                    hsum[d] += hv[d];
                }
                s1_sum += e.s1;
                float w_tw = std::max(cu, 0.05f);
                s1_wsum += w_tw * e.s1;
                s1_wtot += w_tw;
                if (has_h && (idx_i % coret_sub == 0)) {
                    float dummy = 9999.0f;
                    if (eval_covis_pair(f, e.feed, c_item, -1, dummy) > 0.0f) {
                        coret_cnt += static_cast<float>(coret_sub);
                    }
                }
                n_oth++;
            }
            float eff_oth = static_cast<float>(n_oth) * static_cast<float>(i_step);
            if (n_oth > 0) {
                float ucos_m = cos128_unit_raw(uu, usum);
                float hcos_m = cos128_unit_raw(hu, hsum);
                float s1_m = s1_sum / static_cast<float>(n_oth);
                float s1_tw = s1_wsum / std::max(s1_wtot, 1e-6f);
                dst[0] = std::log1p(eff_oth / ka);
                dst[1] = ucos_m;
                dst[2] = ucos_m * (eff_oth / (eff_oth + 2.0f));
                dst[3] = ucos_max;
                dst[4] = std::log1p((tw55 * static_cast<float>(i_step)) / ka);
                dst[5] = std::log1p((tw65 * static_cast<float>(i_step)) / ka);
                dst[6] = hcos_max;
                dst[7] = hcos_m;
                dst[8] = s1_m;
                dst[9] = s1_tw;
                dst[10] = cand_s1[r] - s1_m;
                dst[31] = std::log1p((coret_cnt * static_cast<float>(i_step)) / ka);
                dst[35] = static_cast<float>(n_tw55_cnt) / static_cast<float>(n_oth);
            }

            // --- Group B & C: Other users' histories containing item c in local +/-72h window (LOO) ---
            int64_t hb = h_off[c], he = h_off[c + 1];
            int64_t h_len = he - hb;
            int64_t h_step = (h_len + 255) / 256;
            int32_t nh_oth = 0, nh_fut = 0;
            std::memset(usum, 0, sizeof(usum));
            std::memset(fusum, 0, sizeof(fusum));
            float h_ucos_max = -1.0f, h_hcos_max = -1.0f;
            float past_rec = 0.0f, fut_rec = 0.0f;
            float fut_k04 = 0.0f, fut_k515 = 0.0f, fut_es1 = 0.0f, fut_tx = 0.0f;
            float fut_tw = 0.0f, past_tw = 0.0f;
            int32_t min_k_fut = 9999, min_k_past = 9999;
            float cov_cnt = 0.0f, cov_invd = 0.0f, cov_fut = 0.0f, cov_past = 0.0f, cov_tx = 0.0f;
            float cov_min_d = 9999.0f, cov_max_u = -1.0f;

            for (int64_t p = hb; p < he; p += h_step) {
                const HistEntry& e = h_csr[p];
                if (e.feed == f || (uf > 0 && e.user == uf)) continue;
                int32_t dt = e.ts - tf;
                if (dt < -MAX_DT_SEC || dt > MAX_DT_SEC) continue;
                const float* uv = user_unit + static_cast<size_t>(e.feed) * 128;
                const float* hv = hdec_unit + static_cast<size_t>(e.feed) * 128;
                float cu = dot128(uu, uv);
                float ch = dot128(hu, hv);
                if (cu > h_ucos_max) h_ucos_max = cu;
                if (ch > h_hcos_max) h_hcos_max = ch;
                for (int d = 0; d < 128; ++d) usum[d] += uv[d];

                float rw = 1.0f / (1.0f + static_cast<float>(e.rec) / 8.0f);
                float cu_pos = std::max(cu, 0.0f);
                if (dt <= 0) {
                    past_rec += rw;
                    past_tw += rw * cu_pos;
                    if (e.rec < min_k_past) min_k_past = e.rec;
                } else if (dt > FUT_FLOOR_SEC) {
                    fut_rec += rw;
                    fut_tw += rw * cu_pos;
                    nh_fut++;
                    for (int d = 0; d < 128; ++d) fusum[d] += uv[d];
                    if (e.rec < min_k_fut) min_k_fut = e.rec;
                    if (e.rec < 5) fut_k04 += 1.0f;
                    else if (e.rec < 16) fut_k515 += 1.0f;
                    if (e.flags & 1) fut_es1 += 1.0f;
                    if (e.flags & 2) fut_tx += 1.0f;
                }

                if (has_h) {
                    float d_pair = 9999.0f;
                    float sc_cov = eval_covis_pair(f, e.feed, c_item, e.rec, d_pair);
                    if (sc_cov > 0.0f) {
                        cov_cnt += 1.0f;
                        cov_invd += sc_cov;
                        if (dt > FUT_FLOOR_SEC) cov_fut += sc_cov;
                        else if (dt <= 0) cov_past += sc_cov;
                        if (e.flags & 2) cov_tx += sc_cov;
                        if (d_pair < cov_min_d) cov_min_d = d_pair;
                        if (cu > cov_max_u) cov_max_u = cu;
                    }
                }
                nh_oth++;
            }

            if (nh_oth > 0) {
                float sc_step = static_cast<float>(h_step);
                float f_rate = (fut_rec * sc_step) / kf;
                float p_rate = (past_rec * sc_step) / kp;
                dst[11] = std::log1p((static_cast<float>(nh_oth) * sc_step) / ka);
                dst[12] = std::log1p(p_rate);
                dst[13] = std::log1p(f_rate);
                dst[14] = std::log1p((fut_k04 * sc_step) / kf);
                dst[15] = std::log1p((fut_k515 * sc_step) / kf);
                dst[16] = std::log1p((fut_es1 * sc_step) / kf);
                dst[17] = std::log1p((fut_tx * sc_step) / kf);
                dst[18] = (min_k_fut < 9999) ? (1.0f / (1.0f + static_cast<float>(min_k_fut))) : 0.0f;
                dst[19] = (min_k_past < 9999) ? (1.0f / (1.0f + static_cast<float>(min_k_past))) : 0.0f;
                dst[20] = std::log((f_rate + 0.05f) / (p_rate + 0.05f));
                dst[21] = cos128_unit_raw(uu, usum);
                dst[22] = h_ucos_max;
                dst[23] = h_hcos_max;
                dst[32] = std::log1p((fut_tw * sc_step) / kf);
                dst[33] = std::log1p((past_tw * sc_step) / kp);
                dst[34] = (nh_fut > 0) ? cos128_unit_raw(uu, fusum) : 0.0f;
                if (cov_cnt > 0.0f) {
                    dst[24] = std::log1p((cov_cnt * sc_step) / ka);
                    dst[25] = std::log1p((cov_invd * sc_step) / ka);
                    dst[26] = std::log1p((cov_fut * sc_step) / kf);
                    dst[27] = std::log1p((cov_past * sc_step) / kp);
                    dst[28] = (cov_min_d < 9999.0f) ? (1.0f / (1.0f + cov_min_d)) : 0.0f;
                    dst[29] = std::log1p((cov_tx * sc_step) / ka);
                    dst[30] = cov_max_u;
                }
            }
        }
    }
}

}  // extern "C"
