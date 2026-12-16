#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <omp.h>

static inline float dot_i8(const int8_t* __restrict__ a, const int8_t* __restrict__ b) {
    int32_t acc = 0;
    #pragma omp simd reduction(+:acc)
    for (int d = 0; d < 128; ++d) {
        acc += (int32_t)a[d] * (int32_t)b[d];
    }
    return (float)acc;
}

extern "C" {

// Extracts 16 behavioral + high-intent raw exemplar + behavioral slate features per candidate row!
// Output layout (16 cols per row):
//   0: bp_max1            (max behavioral cosine to user history)
//   1: bp_top3            (mean of top-3 behavioral cosines to history)
//   2: bp_rec12           (recency-weighted behavioral cosine, decay=0.15)
//   3: bp_sharp           (bp_max1 - bp_mean)
//   4: bp_samecat_max     (max behavioral cosine among same-cat history)
//   5: bp_et2p_max        (max behavioral cosine among et>=2 history)
//   6: bp_es4p_max        (max behavioral cosine among es>=4 history)
//   7: bp_delta_vs_raw    (bp_max1 - raw_max1)
//   8: bp_slate_max_any   (max behavioral cosine to any peer in slate)
//   9: bp_slate_mean      (mean behavioral cosine to peers in slate)
//  10: bp_cos_top1        (behavioral cosine to feed #1 under s_prior)
//  11: bp_cos_top1_xgap   (bp_cos_top1 * max(0, top1_s - cand_s))
//  12: bp_max_hi          (max behavioral cosine to ANY strictly higher-ranked peer under s_prior)
//  13: bp_cnt_hi85        (count of higher-ranked peers with bp_cos > 0.85)
//  14: raw_es4_max1       (max RAW content cosine among es>=4 history)
//  15: raw_es4_top3       (mean top-3 RAW content cosine among es>=4 history)
void extract_behav_and_slate_cpp(
    int64_t n_feeds,
    const int32_t* m,
    const int32_t* h,
    const int64_t* co,
    const int64_t* hco,
    const int32_t* c_uidx,   // [N_rows], -1 if missing
    const int32_t* h_uidx,   // [N_hist], -1 if missing
    const int8_t*  c_cat,    // [N_rows]
    const int8_t*  h_cat,    // [N_hist]
    const int8_t*  h_et,     // [N_hist]
    const int8_t*  h_es,     // [N_hist]
    const float*   s_prior,  // [N_rows] un-memorized L6+M6
    const int8_t*  B_emb,    // [N_uniq, 128]
    const float*   B_inv,    // [N_uniq]
    const int8_t*  R_emb,    // [N_uniq, 128]
    const float*   R_inv,    // [N_uniq]
    float*         out,      // [N_rows * 16]
    int            n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        std::vector<int> ord;
        std::vector<int> h_valid;
        std::vector<float> h_wrec;
        ord.reserve(512);
        h_valid.reserve(256);
        h_wrec.reserve(256);

        #pragma omp for schedule(dynamic, 256)
        for (int64_t f = 0; f < n_feeds; ++f) {
            const int64_t cs = co[f];
            const int32_t M  = m[f];
            const int64_t hs = hco[f];
            const int32_t H  = h[f];

            // Collect valid history positions (keep last 96 most recent for speed & SNR!)
            h_valid.clear();
            h_wrec.clear();
            const int32_t h_start = (H > 96) ? (H - 96) : 0;
            for (int32_t k = h_start; k < H; ++k) {
                if (h_uidx[hs + k] >= 0) {
                    h_valid.push_back(k);
                    h_wrec.push_back(std::exp(-0.15f * (float)(H - 1 - k)));
                }
            }
            const int n_hv = (int)h_valid.size();

            // Sort candidate indices descending by s_prior for behavioral slate cannibalization!
            ord.resize(M);
            for (int i = 0; i < M; ++i) ord[i] = i;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                return s_prior[cs + a] > s_prior[cs + b];
            });
            const int top1_loc = (M > 0) ? ord[0] : -1;
            const float top1_s = (M > 0) ? s_prior[cs + top1_loc] : 0.0f;
            const int32_t top1_u = (top1_loc >= 0) ? c_uidx[cs + top1_loc] : -1;
            const int8_t* top1_B = (top1_u >= 0) ? (B_emb + (int64_t)top1_u * 128) : nullptr;
            const float top1_Bi  = (top1_u >= 0) ? B_inv[top1_u] : 0.0f;

            // Only compare slate peers among top-48 under s_prior for O(M*min(M,48)) speed!
            const int K_sl = (M < 48) ? M : 48;

            for (int rk = 0; rk < M; ++rk) {
                const int i = ord[rk];
                const int64_t row = cs + i;
                float* o = out + row * 16;
                for (int j = 0; j < 16; ++j) o[j] = 0.0f;

                const int32_t cu = c_uidx[row];
                if (cu < 0) continue;
                const int8_t* cB = B_emb + (int64_t)cu * 128;
                const float   cBi = B_inv[cu];
                const int8_t* cR = R_emb + (int64_t)cu * 128;
                const float   cRi = R_inv[cu];
                const int8_t  cc = c_cat[row];

                // 1. History behavioral & high-intent raw exemplars
                if (n_hv > 0) {
                    float b1 = -2.0f, b2 = -2.0f, b3 = -2.0f;
                    float b_sum = 0.0f, b_wsum = 0.0f, w_tot = 0.0f;
                    float b_sc = -2.0f, b_et2 = -2.0f, b_es4 = -2.0f;
                    float r_max = -2.0f;
                    float re1 = -2.0f, re2 = -2.0f, re3 = -2.0f;
                    int n_sc = 0, n_et2 = 0, n_es4 = 0;

                    for (int t = 0; t < n_hv; ++t) {
                        const int32_t k = h_valid[t];
                        const int64_t hrow = hs + k;
                        const int32_t hu = h_uidx[hrow];
                        const float bc = dot_i8(cB, B_emb + (int64_t)hu * 128) * (cBi * B_inv[hu]);
                        const float rc = dot_i8(cR, R_emb + (int64_t)hu * 128) * (cRi * R_inv[hu]);

                        if (bc > b1) { b3 = b2; b2 = b1; b1 = bc; }
                        else if (bc > b2) { b3 = b2; b2 = bc; }
                        else if (bc > b3) { b3 = bc; }
                        b_sum += bc;
                        const float wr = h_wrec[t];
                        b_wsum += wr * bc;
                        w_tot += wr;
                        if (rc > r_max) r_max = rc;

                        if (h_cat[hrow] == cc) {
                            if (bc > b_sc) b_sc = bc;
                            ++n_sc;
                        }
                        if (h_et[hrow] >= 2) {
                            if (bc > b_et2) b_et2 = bc;
                            ++n_et2;
                        }
                        if (h_es[hrow] >= 4) {
                            if (bc > b_es4) b_es4 = bc;
                            if (rc > re1) { re3 = re2; re2 = re1; re1 = rc; }
                            else if (rc > re2) { re3 = re2; re2 = rc; }
                            else if (rc > re3) { re3 = rc; }
                            ++n_es4;
                        }
                    }

                    const float b_mean = b_sum / (float)n_hv;
                    float b_t3 = b1;
                    if (n_hv >= 3) b_t3 = (b1 + b2 + b3) / 3.0f;
                    else if (n_hv == 2) b_t3 = 0.5f * (b1 + b2);

                    o[0] = b1;
                    o[1] = b_t3;
                    o[2] = (w_tot > 0.0f) ? (b_wsum / w_tot) : 0.0f;
                    o[3] = b1 - b_mean;
                    o[4] = (n_sc > 0) ? b_sc : 0.0f;
                    o[5] = (n_et2 > 0) ? b_et2 : 0.0f;
                    o[6] = (n_es4 > 0) ? b_es4 : 0.0f;
                    o[7] = b1 - r_max;
                    if (n_es4 > 0) {
                        o[14] = re1;
                        if (n_es4 >= 3) o[15] = (re1 + re2 + re3) / 3.0f;
                        else if (n_es4 == 2) o[15] = 0.5f * (re1 + re2);
                        else o[15] = re1;
                    }
                }

                // 2. Behavioral slate cannibalization against top-48 peers under s_prior
                if (M > 1) {
                    float sl_max = -2.0f, sl_sum = 0.0f;
                    int sl_cnt = 0;
                    float hi_max = -2.0f;
                    int hi_cnt85 = 0;

                    for (int p = 0; p < K_sl; ++p) {
                        const int j = ord[p];
                        if (j == i) continue;
                        const int32_t ju = c_uidx[cs + j];
                        if (ju < 0) continue;
                        const float sc = dot_i8(cB, B_emb + (int64_t)ju * 128) * (cBi * B_inv[ju]);
                        if (sc > sl_max) sl_max = sc;
                        sl_sum += sc;
                        ++sl_cnt;
                        if (p < rk) {
                            if (sc > hi_max) hi_max = sc;
                            if (sc > 0.85f) ++hi_cnt85;
                        }
                    }
                    if (sl_cnt > 0) {
                        o[8] = sl_max;
                        o[9] = sl_sum / (float)sl_cnt;
                    }
                    if (rk > 0 && top1_B != nullptr) {
                        const float c1 = dot_i8(cB, top1_B) * (cBi * top1_Bi);
                        o[10] = c1;
                        const float gap = top1_s - s_prior[row];
                        o[11] = c1 * (gap > 0.0f ? gap : 0.0f);
                    }
                    if (rk > 0 && hi_max > -1.5f) {
                        o[12] = hi_max;
                        o[13] = (float)hi_cnt85;
                    }
                }
            }
        }
    }
}

// Semantic 8192-codebook Markov + exact c2 recency/et2p/slate-dup (5 cols/row)
//   0: c2_exact_rec   (recency-weighted exact fine-cluster 8192 match)
//   1: c2_exact_et2p  (exact fine-cluster match with et>=2)
//   2: c2_slate_dup   (log1p count of peers in candidate slate with same c2!)
//   3: c1_pmi_max     (max directed coarse-cluster PMI from recent 16 history items)
//   4: c1_clift_max   (max supervised click-lift from recent 16 history items)
void extract_sem_markov_cpp(
    int64_t n_feeds,
    const int32_t* m,
    const int32_t* h,
    const int64_t* co,
    const int64_t* hco,
    const int16_t* c_cl,      // [N_rows] in [0..8191] or 8192 if missing
    const int16_t* h_cl,      // [N_hist] in [0..8191] or 8192 if missing
    const int8_t*  h_et,      // [N_hist]
    const float*   pmi_c1,    // [128 * 128]
    const float*   clift_c1,  // [128 * 128]
    float*         out,       // [N_rows * 5]
    int            n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 512)
    for (int64_t f = 0; f < n_feeds; ++f) {
        const int64_t cs = co[f];
        const int32_t M  = m[f];
        const int64_t hs = hco[f];
        const int32_t H  = h[f];

        // Collect recent 64 history codes & recent 16 coarse codes
        const int32_t h0 = (H > 64) ? (H - 64) : 0;
        const int32_t h16 = (H > 16) ? (H - 16) : 0;

        for (int32_t i = 0; i < M; ++i) {
            const int64_t row = cs + i;
            float* o = out + row * 5;
            o[0] = o[1] = o[2] = o[3] = o[4] = 0.0f;
            const int16_t cc = c_cl[row];
            if (cc < 0 || cc >= 8192) continue;
            const int c1_cand = cc >> 6;

            float rec = 0.0f, et2 = 0.0f;
            float best_pmi = -10.0f, best_cl = -10.0f;
            int has_c1 = 0;
            for (int32_t k = h0; k < H; ++k) {
                const int16_t hc = h_cl[hs + k];
                if (hc < 0 || hc >= 8192) continue;
                if (hc == cc) {
                    const float w = std::exp(-0.12f * (float)(H - 1 - k));
                    rec += w;
                    if (h_et[hs + k] >= 2) et2 += w;
                }
                if (k >= h16) {
                    const int c1_h = hc >> 6;
                    const float pv = pmi_c1[c1_h * 128 + c1_cand];
                    const float cv = clift_c1[c1_h * 128 + c1_cand];
                    if (pv > best_pmi) best_pmi = pv;
                    if (cv > best_cl) best_cl = cv;
                    has_c1 = 1;
                }
            }
            int dup = 0;
            for (int32_t j = 0; j < M; ++j) {
                if (j != i && c_cl[cs + j] == cc) ++dup;
            }
            o[0] = std::log1p(rec);
            o[1] = std::log1p(et2);
            o[2] = std::log1p((float)dup);
            o[3] = has_c1 ? best_pmi : 0.0f;
            o[4] = has_c1 ? best_cl  : 0.0f;
        }
    }
}

// Blazing-fast exact per-feed QuerySoftMax gradient & diagonal Hessian on 27.2M rows (~0.04s!)
void qsm_grad_hess_cpp(
    int64_t n_feeds,
    const int32_t* m,
    const int64_t* co,
    const double*  preds,
    const float*   y,
    double*        grad,
    double*        hess,
    int            n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (int64_t f = 0; f < n_feeds; ++f) {
        const int64_t s = co[f];
        const int32_t M = m[f];
        double pos = 0.0;
        for (int32_t i = 0; i < M; ++i) pos += (double)y[s + i];
        if (pos <= 0.0) {
            for (int32_t i = 0; i < M; ++i) {
                grad[s + i] = 0.0;
                hess[s + i] = 1e-6;
            }
            continue;
        }
        double mx = preds[s];
        for (int32_t i = 1; i < M; ++i) {
            if (preds[s + i] > mx) mx = preds[s + i];
        }
        double sm = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            double e = std::exp(preds[s + i] - mx);
            grad[s + i] = e;
            sm += e;
        }
        const double inv_sm = 1.0 / sm;
        const double inv_pos = 1.0 / pos;
        for (int32_t i = 0; i < M; ++i) {
            const double p = grad[s + i] * inv_sm;
            grad[s + i] = p - (double)y[s + i] * inv_pos;
            const double h = p * (1.0 - p);
            hess[s + i] = (h > 1e-4) ? h : 1e-4;
        }
    }
}

// Float32 version for XGBoost (which passes float32 preds/grad/hess!)
void qsm_grad_hess_f32_cpp(
    int64_t n_feeds,
    const int32_t* m,
    const int64_t* co,
    const float*   preds,
    const float*   y,
    float*         grad,
    float*         hess,
    int            n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (int64_t f = 0; f < n_feeds; ++f) {
        const int64_t s = co[f];
        const int32_t M = m[f];
        double pos = 0.0;
        for (int32_t i = 0; i < M; ++i) pos += (double)y[s + i];
        if (pos <= 0.0) {
            for (int32_t i = 0; i < M; ++i) {
                grad[s + i] = 0.0f;
                hess[s + i] = 1e-6f;
            }
            continue;
        }
        double mx = (double)preds[s];
        for (int32_t i = 1; i < M; ++i) {
            if ((double)preds[s + i] > mx) mx = (double)preds[s + i];
        }
        double sm = 0.0;
        for (int32_t i = 0; i < M; ++i) {
            double e = std::exp((double)preds[s + i] - mx);
            grad[s + i] = (float)e;
            sm += e;
        }
        const double inv_sm = 1.0 / sm;
        const double inv_pos = 1.0 / pos;
        for (int32_t i = 0; i < M; ++i) {
            const double p = (double)grad[s + i] * inv_sm;
            grad[s + i] = (float)(p - (double)y[s + i] * inv_pos);
            const double h = p * (1.0 - p);
            hess[s + i] = (float)((h > 1e-4) ? h : 1e-4);
        }
    }
}

} // extern "C"
