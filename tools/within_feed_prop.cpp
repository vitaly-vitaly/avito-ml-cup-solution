// Blazing-fast C++ OpenMP Within-Feed Embedding-Cosine f5 Posterior Propagation (18 features).
// Strictly leave-one-out (i != j), zero leakage, identical on 122k random train feeds, val, and test!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

extern "C" {

static inline void norm128_i8(const int8_t* src, float* dst) {
    float ss = 0.0f;
    for (int d = 0; d < 128; ++d) {
        float v = static_cast<float>(src[d]);
        dst[d] = v;
        ss += v * v;
    }
    float n = std::sqrt(ss);
    if (n > 1e-6f) {
        float inv = 1.0f / n;
        for (int d = 0; d < 128; ++d) dst[d] *= inv;
    } else {
        for (int d = 0; d < 128; ++d) dst[d] = 0.0f;
    }
}

static inline float dot128_f(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
}

void compute_within_feed_prop(
    int64_t n_feeds,
    const int32_t* m_arr,
    const int64_t* co_arr,
    const int32_t* eidx_arr,
    const int8_t* cat_arr,
    const float* f2_arr,
    const float* dp_arr,       // p_post - p_prior (0 if not observed)
    const float* dlog_arr,     // clipped b_i (0 if not observed)
    const uint8_t* has_obs,    // 1 if observed (f5 obs OR hit OR repeat_neg)
    const int8_t* emb_tbl,
    float* out,                // [total_rows, 18]
    int n_threads
) {
    const int NF = 18;
    omp_set_num_threads(n_threads);

    #pragma omp parallel
    {
        std::vector<float> ce, sim;
        std::vector<uint8_t> ok;

        #pragma omp for schedule(dynamic, 64)
        for (int64_t f = 0; f < n_feeds; ++f) {
            int M = m_arr[f];
            int64_t ca = co_arr[f];

            // Quick check: does feed have ANY observed row?
            bool any_obs = false;
            for (int i = 0; i < M; ++i) {
                if (has_obs[ca + i]) { any_obs = true; break; }
            }
            if (!any_obs) {
                std::memset(out + ca * NF, 0, static_cast<size_t>(M) * NF * sizeof(float));
                continue;
            }

            ce.resize(static_cast<size_t>(M) * 128);
            ok.resize(M);
            for (int i = 0; i < M; ++i) {
                int32_t ei = eidx_arr[ca + i];
                if (ei >= 0) {
                    ok[i] = 1;
                    norm128_i8(emb_tbl + static_cast<int64_t>(ei) * 128, ce.data() + static_cast<size_t>(i) * 128);
                } else {
                    ok[i] = 0;
                    std::memset(ce.data() + static_cast<size_t>(i) * 128, 0, 128 * sizeof(float));
                }
            }

            // Only need similarities between all j and observed i!
            for (int j = 0; j < M; ++j) {
                float* row = out + (ca + j) * NF;
                const float* cj = ce.data() + static_cast<size_t>(j) * 128;
                int cat_j = static_cast<int>(cat_arr[ca + j]);
                float f2_j = f2_arr[ca + j];

                float sum_pos_e8 = 0.0f, sum_pos_e4 = 0.0f, sum_pos_hi72 = 0.0f;
                float max_pos_sim = 0.0f, max_sim_jmp15 = 0.0f;
                float sum_pos_sc = 0.0f, sum_pos_dc = 0.0f, sum_pos_f2 = 0.0f;
                float sum_neg_e8 = 0.0f, sum_neg_sc = 0.0f, sum_neg_dc = 0.0f;
                float w_obs_e8 = 0.0f, wdlog_e8 = 0.0f, wdp_e8 = 0.0f;
                float sc_dlog_sum = 0.0f;
                int sc_obs_cnt = 0;
                float sum_pos_tot = 0.0f;

                for (int i = 0; i < M; ++i) {
                    if (i == j || !has_obs[ca + i]) continue;
                    float dpi = dp_arr[ca + i];
                    float dli = dlog_arr[ca + i];
                    float dp_pos = (dpi > 0.0f) ? dpi : 0.0f;
                    float dp_neg = (dpi < 0.0f) ? dpi : 0.0f;
                    sum_pos_tot += dp_pos;

                    bool sc = (cat_j > 0 && static_cast<int>(cat_arr[ca + i]) == cat_j);
                    bool sf2 = (f2_j > 0.0f && std::fabs(f2_arr[ca + i] - f2_j) < 1e-6f);
                    float s = (ok[j] && ok[i]) ? dot128_f(cj, ce.data() + static_cast<size_t>(i) * 128) : -1.0f;
                    float e8 = (ok[j] && ok[i]) ? std::exp(8.0f * (s - 1.0f)) : 0.0f;
                    float e4 = (ok[j] && ok[i]) ? std::exp(4.0f * (s - 1.0f)) : 0.0f;

                    if (dp_pos > 0.0f) {
                        sum_pos_e8 += e8 * dp_pos;
                        sum_pos_e4 += e4 * dp_pos;
                        if (s > 0.72f) sum_pos_hi72 += (s - 0.50f) * dp_pos;
                        float ms = std::max(0.0f, s - 0.30f) * dp_pos;
                        if (ms > max_pos_sim) max_pos_sim = ms;
                        if (dpi > 0.15f && s > max_sim_jmp15) max_sim_jmp15 = s;
                        if (sc) sum_pos_sc += dp_pos;
                        else    sum_pos_dc += dp_pos;
                        if (sf2) sum_pos_f2 += dp_pos;
                    }
                    if (dp_neg < 0.0f) {
                        sum_neg_e8 += e8 * dp_neg;
                        if (sc) sum_neg_sc += dp_neg;
                        else    sum_neg_dc += dp_neg;
                    }
                    if (e8 > 0.0f) {
                        w_obs_e8 += e8;
                        wdlog_e8 += e8 * dli;
                        wdp_e8   += e8 * dpi;
                    }
                    if (sc) {
                        sc_dlog_sum += dli;
                        ++sc_obs_cnt;
                    }
                }

                row[0]  = sum_pos_e8;
                row[1]  = sum_pos_e4;
                row[2]  = sum_pos_hi72;
                row[3]  = max_pos_sim;
                row[4]  = max_sim_jmp15;
                row[5]  = sum_pos_sc;
                row[6]  = sum_pos_dc;
                row[7]  = sum_pos_f2;
                row[8]  = sum_neg_e8;
                row[9]  = sum_neg_sc;
                row[10] = sum_neg_dc;
                row[11] = wdlog_e8 / (w_obs_e8 + 0.5f);
                row[12] = wdp_e8   / (w_obs_e8 + 0.5f);
                row[13] = sc_dlog_sum / (static_cast<float>(sc_obs_cnt) + 1.0f);
                row[14] = sum_pos_tot;
                row[15] = sum_pos_e4 / (sum_pos_tot + 0.2f);
                row[16] = static_cast<float>(has_obs[ca + j]);
                row[17] = dp_arr[ca + j];
            }
        }
    }
}

}  // extern "C"
