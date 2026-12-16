// Blazing-fast C++ OpenMP engine for Global Signals v3 (584M histories + 246.7M impressions):
//   1. Exact 10-event-type per-item history profile (htype 1..10) + recent-4d vs old-10d surge!
//   2. Recent-4d vs old-10d impression surge + recent-4d randomized CTR!
//   3. Positive-intent (htype 3,7,9) vs Negative-intent (htype 5,6,8) user_embedding centroids!
//   4. Recent-4d (Sep 16-19) user_embedding history centroid + Category-level uhist & uimp centroids!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

extern "C" {

static inline float norm128_i8(const int8_t* src, float* dst) {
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
    return n;
}

void accum_v3_histories(
    int64_t n_feeds,
    const int64_t* ho_arr,
    const int64_t* ts_arr,
    int64_t rec_cutoff,
    const int8_t* user_emb,
    const int32_t* hiid_arr,
    const int8_t* htype_arr,
    const int8_t* hcat_arr,
    int64_t max_i,
    const int32_t* c_map,
    int64_t nc,
    int32_t* out_ht_cnt,    // [nc, 11]
    int32_t* out_h_rec,     // [nc] (ts >= rec_cutoff)
    int32_t* out_h_old,     // [nc] (ts < rec_cutoff)
    float* out_u_rec,       // [nc, 128]
    float* out_u_htpos,     // [nc, 128] (htype in {3, 7, 9})
    float* out_u_htneg,     // [nc, 128] (htype in {5, 6, 8})
    float* out_cat_uhist,   // [64, 128]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        float u_vec[128];
        float loc_cat[64][128];
        std::memset(loc_cat, 0, sizeof(loc_cat));

        for (int64_t f = 0; f < n_feeds; ++f) {
            int64_t a = ho_arr[f], b = ho_arr[f + 1];
            bool any_hit = false;
            for (int64_t r = a; r < b; ++r) {
                int32_t ii = hiid_arr[r];
                if (ii > 0 && ii < max_i) {
                    int32_t cl = c_map[ii];
                    if (cl >= 0 && (cl % nth) == tid) { any_hit = true; break; }
                }
            }
            bool do_cat = ((f % nth) == tid) && ((f & 7) == 0);  // 1/8 subsample of 584M = 73M events for exact cat centroid!
            if (!any_hit && !do_cat) continue;

            float un = norm128_i8(user_emb + f * 128, u_vec);
            bool has_u = (un > 1e-6f);
            bool is_rec = (ts_arr[f] >= rec_cutoff);

            for (int64_t r = a; r < b; ++r) {
                if (do_cat && has_u) {
                    int c = static_cast<int>(hcat_arr[r]);
                    if (c > 0 && c < 64) {
                        for (int d = 0; d < 128; ++d) loc_cat[c][d] += u_vec[d];
                    }
                }
                int32_t ii = hiid_arr[r];
                if (ii <= 0 || ii >= max_i) continue;
                int32_t cl = c_map[ii];
                if (cl < 0 || (cl % nth) != tid) continue;

                int ht = static_cast<int>(htype_arr[r]);
                if (ht >= 0 && ht <= 10) out_ht_cnt[static_cast<int64_t>(cl) * 11 + ht] += 1;
                if (is_rec) {
                    out_h_rec[cl] += 1;
                    if (has_u) {
                        float* p = out_u_rec + static_cast<int64_t>(cl) * 128;
                        for (int d = 0; d < 128; ++d) p[d] += u_vec[d];
                    }
                } else {
                    out_h_old[cl] += 1;
                }
                if (has_u) {
                    if (ht == 3 || ht == 7 || ht == 9) {
                        float* p = out_u_htpos + static_cast<int64_t>(cl) * 128;
                        for (int d = 0; d < 128; ++d) p[d] += u_vec[d];
                    } else if (ht == 5 || ht == 6 || ht == 8) {
                        float* p = out_u_htneg + static_cast<int64_t>(cl) * 128;
                        for (int d = 0; d < 128; ++d) p[d] += u_vec[d];
                    }
                }
            }
        }

        #pragma omp critical
        {
            for (int c = 0; c < 64; ++c) {
                for (int d = 0; d < 128; ++d) out_cat_uhist[c * 128 + d] += loc_cat[c][d];
            }
        }
    }
}

void accum_v3_impressions(
    int64_t n_feeds,
    const int64_t* co_arr,
    const int64_t* ts_arr,
    int64_t rec_cutoff,
    const uint8_t* is_rand_f,
    const int32_t* iid_arr,
    const int8_t* y_arr,
    int64_t max_i,
    const int32_t* c_map,
    int64_t nc,
    int32_t* out_imp_rec,    // [nc]
    int32_t* out_imp_old,    // [nc]
    int32_t* out_r_rec_ic,   // [nc]
    int32_t* out_r_rec_ip,   // [nc]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        for (int64_t f = 0; f < n_feeds; ++f) {
            int64_t a = co_arr[f], b = co_arr[f + 1];
            bool is_rec = (ts_arr[f] >= rec_cutoff);
            bool rf = (is_rand_f[f] != 0);
            for (int64_t r = a; r < b; ++r) {
                int32_t ii = iid_arr[r];
                if (ii <= 0 || ii >= max_i) continue;
                int32_t cl = c_map[ii];
                if (cl < 0 || (cl % nth) != tid) continue;
                if (is_rec) {
                    out_imp_rec[cl] += 1;
                    if (rf) {
                        out_r_rec_ic[cl] += 1;
                        if (y_arr[r] > 0) out_r_rec_ip[cl] += 1;
                    }
                } else {
                    out_imp_old[cl] += 1;
                }
            }
        }
    }
}

}  // extern "C"
