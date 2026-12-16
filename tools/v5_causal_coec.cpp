// Fast OpenMP C++ builders for Phase 2 clean causal CPU features:
//   1. Multi-horizon (1d / 3d / 14d) strictly-causal expanding-day position-debiased Item COEC & Velocity
//      computed across ALL 246.7M train rows (day' < day on train; full train on val/test)!
//   2. User-history diversity & intent concentration features (8 cols per candidate row).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <omp.h>

extern "C" {

// Computes 12 strictly-causal expanding-day Item COEC & Velocity features for query rows:
//   0: log1p(imp_all)           (all strictly-past days)
//   1: log1p(imp_3d)            (past 3 days)
//   2: log1p(imp_1d)            (past 1 day)
//   3: log_ratio_1d_all         (log((imp_1d+0.5)/(imp_all/max(days_seen,1)+0.5)) -> velocity!)
//   4: log_ratio_3d_all         (3-day velocity)
//   5: coec_all_a5              (log((clk_all + 5*p0) / (exp_all + 5*p0)) -> position-debiased CTR excess!)
//   6: coec_all_a20             (stronger-shrinkage COEC)
//   7: coec_3d_a3               (recent 3-day COEC)
//   8: coec_1d_a2               (recent 1-day COEC)
//   9: coec_mom_3d_all          (coec_3d_a3 - coec_all_a5 -> CTR trend!)
//  10: rand_ctr_a3              (causal random-feed-only log((rclk + 3*0.015)/(rimp + 3) / 0.015))
//  11: exp_ctr_ratio            (log((exp_all/(imp_all+1e-3)) / 0.015) -> average production position quality!)
//
// Inputs:
//   Train rows sorted/grouped by Moscow day [0..n_days-1] via day_offsets[n_days+1] and day_row_order[n_tr]:
//     For day d in 0..n_days-1:
//       - First query all train_292k rows belonging to day d using strictly-past accumulators (days < d)
//       - Then update accumulators with day d's train rows!
//   After all train days finish, query val & test rows using full train accumulators!
void compute_causal_coec12(
    int64_t n_items,
    int32_t n_days,
    const int64_t* tr_day_off,     // [n_days + 1]
    const int64_t* tr_day_rows,    // [n_tr]
    const int32_t* tr_iid,         // [n_tr]
    const uint8_t* tr_y,           // [n_tr]
    const float* tr_exp_y,         // [n_tr]
    const uint8_t* tr_is_rand,     // [n_tr]
    // Query subset of train (292k feeds): grouped by day!
    const int64_t* qtr_day_off,    // [n_days + 1]
    const int64_t* qtr_day_idx,    // [n_qtr] index into out_qtr [0..n_qtr-1]
    const int32_t* qtr_iid,        // [n_qtr]
    float* out_qtr,                // [n_qtr, 12]
    // Val & Test queries (scored after all train days)
    int64_t n_val,
    const int32_t* val_iid,
    float* out_val,                // [n_val, 12]
    int64_t n_test,
    const int32_t* test_iid,
    float* out_test,               // [n_test, 12]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    const float P0 = 0.0155f;

    // Compact per-item stats: total (all past days) + ring buffer of last 3 days!
    // Use per-day sparse deltas? Wait: n_items = 111.3M -> 4 bytes * 111.3M = 445 MB per array.
    // All-days accumulators (5 arrays * 445 MB = 2.2 GB):
    std::vector<float> imp_all(n_items, 0.0f);
    std::vector<float> clk_all(n_items, 0.0f);
    std::vector<float> exp_all(n_items, 0.0f);
    std::vector<float> rimp_all(n_items, 0.0f);
    std::vector<float> rclk_all(n_items, 0.0f);

    // Last 3 days ring buffer (3 * 3 arrays * 445 MB = 4.0 GB — tiny on 117 GiB RAM!):
    std::vector<float> d_imp[3], d_clk[3], d_exp[3];
    for (int k = 0; k < 3; ++k) {
        d_imp[k].assign(n_items, 0.0f);
        d_clk[k].assign(n_items, 0.0f);
        d_exp[k].assign(n_items, 0.0f);
    }

    auto fill_row = [&](float* dst, int32_t it, int32_t cur_d, int32_t prev1, int32_t prev2, int32_t prev3) {
        if (it < 0 || it >= n_items) {
            for (int f = 0; f < 12; ++f) dst[f] = 0.0f;
            return;
        }
        float ia = imp_all[it];
        float ca = clk_all[it];
        float ea = exp_all[it];
        float ri = rimp_all[it];
        float rc = rclk_all[it];

        float i1 = (prev1 >= 0) ? d_imp[prev1][it] : 0.0f;
        float c1 = (prev1 >= 0) ? d_clk[prev1][it] : 0.0f;
        float e1 = (prev1 >= 0) ? d_exp[prev1][it] : 0.0f;

        float i3 = i1 + ((prev2 >= 0) ? d_imp[prev2][it] : 0.0f) + ((prev3 >= 0) ? d_imp[prev3][it] : 0.0f);
        float c3 = c1 + ((prev2 >= 0) ? d_clk[prev2][it] : 0.0f) + ((prev3 >= 0) ? d_clk[prev3][it] : 0.0f);
        float e3 = e1 + ((prev2 >= 0) ? d_exp[prev2][it] : 0.0f) + ((prev3 >= 0) ? d_exp[prev3][it] : 0.0f);

        float days_norm = std::max(1.0f, static_cast<float>(cur_d));
        float daily_avg = ia / days_norm;
        float coec_a5 = std::log((ca + 5.0f * P0) / (ea + 5.0f * P0));
        float coec_a20 = std::log((ca + 20.0f * P0) / (ea + 20.0f * P0));
        float coec_3d = std::log((c3 + 3.0f * P0) / (e3 + 3.0f * P0));
        float coec_1d = std::log((c1 + 2.0f * P0) / (e1 + 2.0f * P0));

        dst[0] = std::log1p(ia);
        dst[1] = std::log1p(i3);
        dst[2] = std::log1p(i1);
        dst[3] = std::log((i1 + 0.5f) / (daily_avg + 0.5f));
        dst[4] = std::log((i3 / 3.0f + 0.5f) / (daily_avg + 0.5f));
        dst[5] = coec_a5;
        dst[6] = coec_a20;
        dst[7] = coec_3d;
        dst[8] = coec_1d;
        dst[9] = coec_3d - coec_a5;
        dst[10] = std::log(((rc + 3.0f * P0) / (ri + 3.0f)) / P0);
        dst[11] = (ia > 0.5f) ? std::log(std::max(ea / ia, 1e-4f) / P0) : 0.0f;
    };

    for (int32_t d = 0; d < n_days; ++d) {
        int32_t prev1 = (d >= 1) ? ((d - 1) % 3) : -1;
        int32_t prev2 = (d >= 2) ? ((d - 2) % 3) : -1;
        int32_t prev3 = (d >= 3) ? ((d - 3) % 3) : -1;

        // 1. Score all train_292k queries on day d using STRICTLY PAST days (< d)
        int64_t qb = qtr_day_off[d], qe = qtr_day_off[d + 1];
        #pragma omp parallel for schedule(static, 4096)
        for (int64_t p = qb; p < qe; ++p) {
            int64_t qid = qtr_day_idx[p];
            fill_row(out_qtr + qid * 12, qtr_iid[qid], d, prev1, prev2, prev3);
        }

        // 2. Clear ring slot cur = d % 3 and accumulate day d's train rows (single-threaded scatter is ~0.3s/day for 20M rows!)
        int32_t cur = d % 3;
        #pragma omp parallel for schedule(static, 65536)
        for (int64_t it = 0; it < n_items; ++it) {
            d_imp[cur][it] = 0.0f;
            d_clk[cur][it] = 0.0f;
            d_exp[cur][it] = 0.0f;
        }
        int64_t tb = tr_day_off[d], te = tr_day_off[d + 1];
        for (int64_t p = tb; p < te; ++p) {
            int64_t r = tr_day_rows[p];
            int32_t it = tr_iid[r];
            if (it < 0 || it >= n_items) continue;
            float yv = static_cast<float>(tr_y[r]);
            float ev = tr_exp_y[r];
            imp_all[it] += 1.0f;
            clk_all[it] += yv;
            exp_all[it] += ev;
            d_imp[cur][it] += 1.0f;
            d_clk[cur][it] += yv;
            d_exp[cur][it] += ev;
            if (tr_is_rand[r]) {
                rimp_all[it] += 1.0f;
                rclk_all[it] += yv;
            }
        }
    }

    // 3. Score val & test using ALL train days (strictly causal!)
    int32_t prev1 = (n_days >= 1) ? ((n_days - 1) % 3) : -1;
    int32_t prev2 = (n_days >= 2) ? ((n_days - 2) % 3) : -1;
    int32_t prev3 = (n_days >= 3) ? ((n_days - 3) % 3) : -1;

    #pragma omp parallel for schedule(static, 4096)
    for (int64_t i = 0; i < n_val; ++i) {
        fill_row(out_val + i * 12, val_iid[i], n_days, prev1, prev2, prev3);
    }
    #pragma omp parallel for schedule(static, 4096)
    for (int64_t i = 0; i < n_test; ++i) {
        fill_row(out_test + i * 12, test_iid[i], n_days, prev1, prev2, prev3);
    }
}

// Computes 8 User-History Diversity & Intent Concentration features per candidate row:
//   0: hist_cat_entropy        (Shannon entropy of user's history categories)
//   1: hist_top1_cat_share     (share of user's #1 category in history)
//   2: hist_top2_cat_share     (share of user's #2 category in history)
//   3: cand_is_hist_top1_cat   (1 if cand_cat == user's #1 history category)
//   4: cand_is_hist_top2_cat   (1 if cand_cat == user's #2 history category)
//   5: hist_et1_share          (fraction of history events with event_type==1)
//   6: hist_tx_share           (fraction of history events with event_type>=2)
//   7: hist_recent16_cat_match (fraction of last 16 history events matching cand_cat)
void compute_hist_diversity8(
    int64_t n_feeds,
    const int64_t* co,
    const int32_t* m,
    const int64_t* ho,
    const int32_t* h,
    const int8_t* cand_cat,
    const int8_t* hist_cat,
    const int8_t* hist_et,
    float* out,   // [n_cand, 8]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static, 512)
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t cb = co[f], hb = ho[f];
        int32_t mf = m[f], hf = h[f];
        int32_t cat_cnt[128] = {0};
        int32_t cat_r16[128] = {0};
        int32_t et1_c = 0, tx_c = 0;
        int32_t h_use = std::min(hf, 256);
        int32_t r16_lim = std::min(h_use, 16);
        for (int32_t j = 0; j < h_use; ++j) {
            int c = static_cast<int>(hist_cat[hb + j]);
            if (c >= 0 && c < 128) {
                cat_cnt[c]++;
                if (j < r16_lim) cat_r16[c]++;
            }
            int et = static_cast<int>(hist_et[hb + j]);
            if (et == 1) et1_c++;
            else if (et >= 2) tx_c++;
        }
        float ent = 0.0f, s1 = 0.0f, s2 = 0.0f;
        int top1_c = -1, top2_c = -1;
        int top1_v = 0, top2_v = 0;
        float inv_h = (h_use > 0) ? (1.0f / static_cast<float>(h_use)) : 0.0f;
        float inv_r16 = (r16_lim > 0) ? (1.0f / static_cast<float>(r16_lim)) : 0.0f;
        if (h_use > 0) {
            for (int c = 0; c < 128; ++c) {
                int v = cat_cnt[c];
                if (v > 0) {
                    float p = static_cast<float>(v) * inv_h;
                    ent -= p * std::log(p);
                    if (v > top1_v) {
                        top2_v = top1_v; top2_c = top1_c;
                        top1_v = v; top1_c = c;
                    } else if (v > top2_v) {
                        top2_v = v; top2_c = c;
                    }
                }
            }
            s1 = static_cast<float>(top1_v) * inv_h;
            s2 = static_cast<float>(top2_v) * inv_h;
        }
        float et1_sh = static_cast<float>(et1_c) * inv_h;
        float tx_sh = static_cast<float>(tx_c) * inv_h;

        for (int32_t i = 0; i < mf; ++i) {
            float* dst = out + (cb + i) * 8;
            int cc = static_cast<int>(cand_cat[cb + i]);
            dst[0] = ent;
            dst[1] = s1;
            dst[2] = s2;
            dst[3] = (cc == top1_c && top1_c >= 0) ? 1.0f : 0.0f;
            dst[4] = (cc == top2_c && top2_c >= 0) ? 1.0f : 0.0f;
            dst[5] = et1_sh;
            dst[6] = tx_sh;
            dst[7] = (cc >= 0 && cc < 128) ? (static_cast<float>(cat_r16[cc]) * inv_r16) : 0.0f;
        }
    }
}

}  // extern "C"
