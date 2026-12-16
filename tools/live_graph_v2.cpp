// Ultra-Fast OpenMP C++ Engine for LIVE-GRAPH v2 Real-Time Multi-Horizon Event-Type Physics (28 NEW cols):
// Complements lg36 (33 zero-s1 cols) with ALL high-leverage real-time signals lg36 missed:
//   - Multi-horizon future/past time windows: +/-6h, +/-24h, continuous 1/(1 + dt_h/6.0) decay
//   - Exact time-to-next other-user history/impression event: 1/(1 + min_dt_fut_h / 3.0) (a0_dt analog!)
//   - All 10 Avito event types separated in future histories (et=1, 2, 3, 4, 5-6, 7-8, 9-10 + tx_frac)
//   - Time-decayed & high-intent future co-visitation (cov_fut_6h, cov_fut_24h, cov_fut_dt_decay, cov_fut_et_high, cov_fut_k04)
//   - Future & past co-retrieval rates (coret_fut, coret_past)
// Strictly Leave-One-User-Out, ZERO val labels, ZERO s1 cols, exact local horizon rate normalization (per 10k feeds)!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <omp.h>

extern "C" {

static constexpr int32_t MAX_DT_72H = 259200;  // 72h
static constexpr int32_t MAX_DT_24H = 86400;   // 24h
static constexpr int32_t MAX_DT_6H = 21600;    // 6h
static constexpr int32_t FUT_FLOOR_SEC = 960;  // 16m empirical ingestion floor
static constexpr int N_V2 = 28;

struct ImpEntry2 {
    int32_t feed;
    int32_t user;
    int32_t ts;
};

struct HistEntry2 {
    int32_t feed;
    int32_t user;
    int32_t ts;
    int16_t rec;
    uint16_t et_mask;  // bit (et-1) set for et in 1..10
};

void compute_live_graph_v2(
    int32_t F,
    const int64_t* co,          // [F + 1]
    const int64_t* ho,          // [F + 1]
    const int32_t* feed_user,   // [F]
    const int32_t* feed_ts,     // [F]
    const int32_t* cand_item,   // [N_cand]
    const int32_t* hist_item,   // [N_hist]
    const int8_t* hist_et,      // [N_hist]
    float* out,                 // [N_cand, 28]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    const int64_t n_cand = co[F];
    std::memset(out, 0, static_cast<size_t>(n_cand) * N_V2 * sizeof(float));
    if (F <= 1 || n_cand <= 0) return;

    // 1. Precompute exact local available feed counts for 6h, 24h, and 72h past/future windows (per 10k feeds)
    std::vector<int32_t> ts_sorted(feed_ts, feed_ts + F);
    std::sort(ts_sorted.begin(), ts_sorted.end());
    std::vector<float> k_f72(F), k_f24(F), k_f6(F), k_p24(F), k_p6(F), k_p72(F);
    for (int32_t f = 0; f < F; ++f) {
        int32_t tf = feed_ts[f];
        auto it_p72 = std::lower_bound(ts_sorted.begin(), ts_sorted.end(), tf - MAX_DT_72H);
        auto it_p24 = std::lower_bound(ts_sorted.begin(), ts_sorted.end(), tf - MAX_DT_24H);
        auto it_p6  = std::lower_bound(ts_sorted.begin(), ts_sorted.end(), tf - MAX_DT_6H);
        auto it_le  = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf);
        auto it_fg  = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf + FUT_FLOOR_SEC);
        auto it_f6  = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf + MAX_DT_6H);
        auto it_f24 = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf + MAX_DT_24H);
        auto it_f72 = std::upper_bound(ts_sorted.begin(), ts_sorted.end(), tf + MAX_DT_72H);
        k_p72[f] = std::max(static_cast<float>(std::max<int32_t>(0, static_cast<int32_t>(it_le - it_p72) - 1)) / 10000.0f, 0.25f);
        k_p24[f] = std::max(static_cast<float>(std::max<int32_t>(0, static_cast<int32_t>(it_le - it_p24) - 1)) / 10000.0f, 0.12f);
        k_p6[f]  = std::max(static_cast<float>(std::max<int32_t>(0, static_cast<int32_t>(it_le - it_p6)  - 1)) / 10000.0f, 0.05f);
        k_f72[f] = std::max(static_cast<float>(std::max<int32_t>(0, static_cast<int32_t>(it_f72 - it_fg))) / 10000.0f, 0.25f);
        k_f24[f] = std::max(static_cast<float>(std::max<int32_t>(0, static_cast<int32_t>(it_f24 - it_fg))) / 10000.0f, 0.12f);
        k_f6[f]  = std::max(static_cast<float>(std::max<int32_t>(0, static_cast<int32_t>(it_f6  - it_fg))) / 10000.0f, 0.05f);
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
    std::vector<ImpEntry2> imp_csr(imp_off[n_uniq]);
    std::vector<int64_t> imp_cur = imp_off;
    for (int32_t f = 0; f < F; ++f) {
        int32_t uf = feed_user[f];
        int32_t tf = feed_ts[f];
        for (int64_t r = co[f]; r < co[f + 1]; ++r) {
            int32_t c = cand_cid[r];
            imp_csr[imp_cur[c]++] = ImpEntry2{f, uf, tf};
        }
    }

    // 4. Build deduplicated-per-feed history CSR for candidate items with full 10-bit event_type mask!
    struct DedupRec2 {
        int32_t cid;
        int16_t rec;
        uint16_t et_mask;
    };
    std::vector<int32_t> h_cnt_tot(n_uniq, 0);
    std::vector<std::vector<DedupRec2>> per_feed_h(F);
    #pragma omp parallel for schedule(dynamic, 128)
    for (int32_t f = 0; f < F; ++f) {
        int64_t hb = ho[f], he = ho[f + 1];
        if (hb == he) continue;
        std::vector<DedupRec2> tmp;
        tmp.reserve(static_cast<size_t>(std::min<int64_t>(he - hb, 64)));
        for (int64_t j = hb; j < he; ++j) {
            auto it = item2id.find(hist_item[j]);
            if (it != item2id.end()) {
                int16_t rec = static_cast<int16_t>(std::min<int64_t>(j - hb, 32767));
                int et = static_cast<int>(hist_et[j]);
                uint16_t em = (et >= 1 && et <= 10) ? static_cast<uint16_t>(1u << (et - 1)) : 0u;
                tmp.push_back(DedupRec2{it->second, rec, em});
            }
        }
        if (tmp.empty()) continue;
        std::sort(tmp.begin(), tmp.end(), [](const DedupRec2& a, const DedupRec2& b) {
            return (a.cid < b.cid) || (a.cid == b.cid && a.rec < b.rec);
        });
        size_t w = 0;
        for (size_t i = 0; i < tmp.size(); ++i) {
            if (w > 0 && tmp[i].cid == tmp[w - 1].cid) {
                tmp[w - 1].et_mask |= tmp[i].et_mask;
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
    std::vector<HistEntry2> h_csr(h_off[n_uniq]);
    std::vector<int64_t> h_cur = h_off;
    for (int32_t f = 0; f < F; ++f) {
        int32_t uf = feed_user[f];
        int32_t tf = feed_ts[f];
        for (const auto& d : per_feed_h[f]) {
            h_csr[h_cur[d.cid]++] = HistEntry2{f, uf, tf, d.rec, d.et_mask};
        }
        std::vector<DedupRec2>().swap(per_feed_h[f]);
    }

    // 5. Per-feed top-128 history (item, pos, is_tx) sorted by item for fast co-visitation!
    struct PosPair2 {
        int32_t item;
        int16_t pos;
        uint8_t is_tx;
    };
    std::vector<int64_t> fh_off(F + 1, 0);
    for (int32_t f = 0; f < F; ++f) {
        int64_t len = std::min<int64_t>(ho[f + 1] - ho[f], 128);
        fh_off[f + 1] = fh_off[f] + len;
    }
    std::vector<PosPair2> fh_pairs(fh_off[F]);
    #pragma omp parallel for schedule(static, 256)
    for (int32_t f = 0; f < F; ++f) {
        int64_t hb = ho[f];
        int64_t len = fh_off[f + 1] - fh_off[f];
        PosPair2* dst = fh_pairs.data() + fh_off[f];
        for (int64_t k = 0; k < len; ++k) {
            dst[k] = PosPair2{hist_item[hb + k], static_cast<int16_t>(k), static_cast<uint8_t>(hist_et[hb + k] > 1 ? 1 : 0)};
        }
        std::sort(dst, dst + len, [](const PosPair2& a, const PosPair2& b) {
            return (a.item < b.item) || (a.item == b.item && a.pos < b.pos);
        });
    }

    auto eval_covis2 = [&](int32_t f, int32_t v, int32_t target_item, int16_t target_pos_v, float& tx_match_out) -> float {
        int64_t fb = fh_off[f], fe = fh_off[f + 1];
        int64_t vb = fh_off[v], ve = fh_off[v + 1];
        if (fb == fe || vb == ve) return 0.0f;
        float acc = 0.0f;
        float tx_acc = 0.0f;
        int64_t i = fb, j = vb;
        while (i < fe && j < ve) {
            int32_t xi = fh_pairs[i].item;
            int32_t xj = fh_pairs[j].item;
            if (xi < xj) {
                ++i;
            } else if (xj < xi) {
                ++j;
            } else {
                uint8_t f_tx = 0, v_tx = 0;
                int16_t f_pos = fh_pairs[i].pos;
                int64_t ii = i;
                while (ii < fe && fh_pairs[ii].item == xi) {
                    f_tx |= fh_pairs[ii].is_tx;
                    ++ii;
                }
                int32_t best_d = 9999;
                int16_t v_pos = fh_pairs[j].pos;
                int64_t jj = j;
                while (jj < ve && fh_pairs[jj].item == xi) {
                    v_tx |= fh_pairs[jj].is_tx;
                    if (target_pos_v >= 0) {
                        int32_t d = std::abs(static_cast<int32_t>(fh_pairs[jj].pos) - static_cast<int32_t>(target_pos_v));
                        if (d < best_d) best_d = d;
                    }
                    ++jj;
                }
                if (xi != target_item) {
                    float u_rec_w = 1.0f / (1.0f + static_cast<float>(f_pos) / 16.0f);
                    float w_pair = (target_pos_v < 0)
                        ? (u_rec_w * (1.0f / (1.0f + static_cast<float>(v_pos) / 16.0f)))
                        : (u_rec_w / (1.0f + static_cast<float>(best_d)));
                    acc += w_pair;
                    if (f_tx && v_tx) tx_acc += w_pair;
                }
                i = ii;
                j = jj;
            }
        }
        tx_match_out = tx_acc;
        return acc;
    };

    // 6. Parallel per-feed feature extraction!
    #pragma omp parallel for schedule(dynamic, 64)
    for (int32_t f = 0; f < F; ++f) {
        const int32_t uf = feed_user[f];
        const int32_t tf = feed_ts[f];
        const float kf72 = k_f72[f], kf24 = k_f24[f], kf6 = k_f6[f];
        const float kp72 = k_p72[f], kp24 = k_p24[f], kp6 = k_p6[f];
        const bool has_h = (fh_off[f + 1] > fh_off[f]);

        for (int64_t r = co[f]; r < co[f + 1]; ++r) {
            const int32_t c = cand_cid[r];
            const int32_t c_item = cand_item[r];
            float* dst = out + r * N_V2;

            // --- Impressions: +/-24h surge, min_dt_fut_inv, coret_fut/past ---
            int64_t ib = imp_off[c], ie = imp_off[c + 1];
            int64_t i_len = ie - ib;
            int64_t i_step = (i_len + 255) / 256;
            int64_t coret_sub = std::max<int64_t>(1, ((i_len + i_step - 1) / i_step + 63) / 64);
            float imp_f24 = 0.0f, imp_p24 = 0.0f;
            float imp_min_dt_f = 1e9f;
            float coret_f = 0.0f, coret_p = 0.0f;
            int64_t idx_i = 0;

            for (int64_t p = ib; p < ie; p += i_step, ++idx_i) {
                const ImpEntry2& e = imp_csr[p];
                if (e.feed == f || (uf > 0 && e.user == uf)) continue;
                int32_t dt = e.ts - tf;
                if (dt < -MAX_DT_72H || dt > MAX_DT_72H) continue;
                if (dt > FUT_FLOOR_SEC) {
                    float dt_h = static_cast<float>(dt) / 3600.0f;
                    if (dt_h < imp_min_dt_f) imp_min_dt_f = dt_h;
                    if (dt <= MAX_DT_24H) imp_f24 += 1.0f;
                } else if (dt <= 0 && dt >= -MAX_DT_24H) {
                    imp_p24 += 1.0f;
                }
                if (has_h && (idx_i % coret_sub == 0)) {
                    float dummy = 0.0f;
                    float sc = eval_covis2(f, e.feed, c_item, -1, dummy);
                    if (sc > 0.0f) {
                        if (dt > FUT_FLOOR_SEC) coret_f += static_cast<float>(coret_sub);
                        else if (dt <= 0) coret_p += static_cast<float>(coret_sub);
                    }
                }
            }
            if (i_len > 0) {
                float sc_i = static_cast<float>(i_step);
                float rf24 = (imp_f24 * sc_i) / kf24;
                float rp24 = (imp_p24 * sc_i) / kp24;
                dst[0] = std::log1p(rf24);
                dst[1] = std::log1p(rp24);
                dst[2] = std::log((rf24 + 0.05f) / (rp24 + 0.05f));
                dst[3] = (imp_min_dt_f < 1e8f) ? (1.0f / (1.0f + imp_min_dt_f / 3.0f)) : 0.0f;
                dst[4] = std::log1p((coret_f * sc_i) / kf72);
                dst[5] = std::log1p((coret_p * sc_i) / kp72);
            }

            // --- Histories: Multi-horizon +/-6h/+/-24h/dt_decay + exact min_dt + 10 event types + time-decayed covis! ---
            int64_t hb = h_off[c], he = h_off[c + 1];
            int64_t h_len = he - hb;
            int64_t h_step = (h_len + 255) / 256;
            float hf6 = 0.0f, hf24 = 0.0f, hp6 = 0.0f, hp24 = 0.0f;
            float hf_dt_dec = 0.0f;
            float h_min_dt_f = 1e9f, h_min_dt_p = 1e9f;
            float nh_fut = 0.0f, nh_fut_tx = 0.0f;
            float et1 = 0.0f, et2 = 0.0f, et3 = 0.0f, et4 = 0.0f, et56 = 0.0f, et78 = 0.0f, et910 = 0.0f;
            float cov_f6 = 0.0f, cov_f24 = 0.0f, cov_f_dec = 0.0f, cov_f_txm = 0.0f, cov_f_k04 = 0.0f;

            for (int64_t p = hb; p < he; p += h_step) {
                const HistEntry2& e = h_csr[p];
                if (e.feed == f || (uf > 0 && e.user == uf)) continue;
                int32_t dt = e.ts - tf;
                if (dt < -MAX_DT_72H || dt > MAX_DT_72H) continue;
                float rw = 1.0f / (1.0f + static_cast<float>(e.rec) / 8.0f);
                if (dt <= 0) {
                    float adt_h = static_cast<float>(-dt) / 3600.0f;
                    if (adt_h < h_min_dt_p) h_min_dt_p = adt_h;
                    if (dt >= -MAX_DT_6H) hp6 += rw;
                    if (dt >= -MAX_DT_24H) hp24 += rw;
                } else if (dt > FUT_FLOOR_SEC) {
                    float dt_h = static_cast<float>(dt) / 3600.0f;
                    float dw = 1.0f / (1.0f + dt_h / 6.0f);
                    if (dt_h < h_min_dt_f) h_min_dt_f = dt_h;
                    if (dt <= MAX_DT_6H) hf6 += rw;
                    if (dt <= MAX_DT_24H) hf24 += rw;
                    hf_dt_dec += rw * dw;
                    nh_fut += 1.0f;
                    uint16_t em = e.et_mask;
                    if (em & 0x0001u) et1 += 1.0f;
                    if (em & 0x0002u) et2 += 1.0f;
                    if (em & 0x0004u) et3 += 1.0f;
                    if (em & 0x0008u) et4 += 1.0f;
                    if (em & 0x0030u) et56 += 1.0f;
                    if (em & 0x00C0u) et78 += 1.0f;
                    if (em & 0x0300u) et910 += 1.0f;
                    if (em & 0x03FEu) nh_fut_tx += 1.0f;

                    if (has_h) {
                        float tx_m = 0.0f;
                        float sc = eval_covis2(f, e.feed, c_item, e.rec, tx_m);
                        if (sc > 0.0f) {
                            if (dt <= MAX_DT_6H) cov_f6 += sc;
                            if (dt <= MAX_DT_24H) cov_f24 += sc;
                            cov_f_dec += sc * dw;
                            if (tx_m > 0.0f && (em & 0x03FEu)) cov_f_txm += tx_m;
                            if (e.rec < 5) cov_f_k04 += sc;
                        }
                    }
                }
            }

            if (h_len > 0) {
                float sc_h = static_cast<float>(h_step);
                float rf6 = (hf6 * sc_h) / kf6;
                float rf24 = (hf24 * sc_h) / kf24;
                float rp6 = (hp6 * sc_h) / kp6;
                float rp24 = (hp24 * sc_h) / kp24;
                dst[6]  = std::log1p(rf6);
                dst[7]  = std::log1p(rf24);
                dst[8]  = std::log1p(rp6);
                dst[9]  = std::log1p(rp24);
                dst[10] = std::log((rf6 + 0.05f) / (rp6 + 0.05f));
                dst[11] = std::log((rf24 + 0.05f) / (rp24 + 0.05f));
                dst[12] = std::log1p((hf_dt_dec * sc_h) / kf72);
                dst[13] = (h_min_dt_f < 1e8f) ? (1.0f / (1.0f + h_min_dt_f / 3.0f)) : 0.0f;
                dst[14] = (h_min_dt_p < 1e8f) ? (1.0f / (1.0f + h_min_dt_p / 3.0f)) : 0.0f;
                dst[15] = std::log1p((et1 * sc_h) / kf72);
                dst[16] = std::log1p((et2 * sc_h) / kf72);
                dst[17] = std::log1p((et3 * sc_h) / kf72);
                dst[18] = std::log1p((et4 * sc_h) / kf72);
                dst[19] = std::log1p((et56 * sc_h) / kf72);
                dst[20] = std::log1p((et78 * sc_h) / kf72);
                dst[21] = std::log1p((et910 * sc_h) / kf72);
                dst[22] = (nh_fut > 0.0f) ? (nh_fut_tx / nh_fut) : 0.0f;
                dst[23] = std::log1p((cov_f6 * sc_h) / kf6);
                dst[24] = std::log1p((cov_f24 * sc_h) / kf24);
                dst[25] = std::log1p((cov_f_dec * sc_h) / kf72);
                dst[26] = std::log1p((cov_f_txm * sc_h) / kf72);
                dst[27] = std::log1p((cov_f_k04 * sc_h) / kf72);
            }
        }
    }
}

}  // extern "C"
