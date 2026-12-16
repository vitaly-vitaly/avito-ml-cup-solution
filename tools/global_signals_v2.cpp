// Blazing-fast C++ OpenMP engine for Global Signals v2 (830M train interactions):
//   1. Precomputes normalized recent history centroid h_dec32 [nf, 128] int8 for all 2.54M train feeds (~325 MB).
//   2. Streams 246.7M train impressions (zero-lock modulo sharding across threads):
//        - Exact hubness stats: item mean/std cos(ce, u) + click mean cos(ce, u)
//        - Position-bias-free randomized train item CTR (adv > 0.5 feeds only!)
//        - Exact f1/f3 variance + f5 min/max/first/last/slope over train
//        - Item-space impression co-context centroid i_co_imp [nc, 128] + user audience norm i_uimp
//   3. Streams 584M train histories (zero-lock modulo sharding):
//        - Item-space collaborative co-interaction centroid i_co_hist [nc, 128] + user audience norm i_uhist
//   4. Computes dot products & norms cleanly in parallel!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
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

static inline void quantize128_f(const float* src, int8_t* dst) {
    float mx = 0.0f;
    for (int d = 0; d < 128; ++d) {
        float a = std::fabs(src[d]);
        if (a > mx) mx = a;
    }
    if (mx < 1e-7f) {
        std::memset(dst, 0, 128);
        return;
    }
    float sc = 127.0f / mx;
    for (int d = 0; d < 128; ++d) {
        int v = static_cast<int>(std::lrintf(src[d] * sc));
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        dst[d] = static_cast<int8_t>(v);
    }
}

static inline float dot128_f(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
}

void build_feed_hdec32(
    int64_t n_feeds,
    const int32_t* h_arr,
    const int64_t* ho_arr,
    const int32_t* heidx_arr,
    const int8_t* emb_tbl,
    int8_t* out_hdec,  // [n_feeds, 128]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        float acc[128], tmp[128];
        #pragma omp for schedule(static, 4096)
        for (int64_t f = 0; f < n_feeds; ++f) {
            int H = std::min<int>(h_arr[f], 32);
            int64_t ha = ho_arr[f];
            std::memset(acc, 0, sizeof(acc));
            float w = 1.0f;
            bool any = false;
            for (int j = 0; j < H; ++j) {
                int32_t ei = heidx_arr[ha + j];
                if (ei >= 0) {
                    norm128_i8(emb_tbl + static_cast<int64_t>(ei) * 128, tmp);
                    for (int d = 0; d < 128; ++d) acc[d] += w * tmp[d];
                    any = true;
                }
                w *= 0.90f;
            }
            if (any) {
                float ss = 0.0f;
                for (int d = 0; d < 128; ++d) ss += acc[d] * acc[d];
                if (ss > 1e-12f) {
                    float inv = 1.0f / std::sqrt(ss);
                    for (int d = 0; d < 128; ++d) acc[d] *= inv;
                }
                quantize128_f(acc, out_hdec + f * 128);
            } else {
                std::memset(out_hdec + f * 128, 0, 128);
            }
        }
    }
}

// Stream all train impressions for candidate items in c_map!
// Scalar outputs per candidate item [nc, 16]:
//   0: cnt_all, 1: sum_ucos, 2: sq_ucos, 3: cnt_ucos,
//   4: sum_pos_ucos, 5: cnt_pos_ucos,
//   6: rand_ic, 7: rand_ip,
//   8: sum_f1, 9: sq_f1, 10: sum_f3, 11: sq_f3,
//   12: f5_min, 13: f5_max, 14: sum_f5_t, 15: sum_t_f5 (or first/last via separate arrays!)
void accum_train_impressions_v2(
    int64_t n_feeds,
    const int32_t* m_arr,
    const int64_t* co_arr,
    const int64_t* ts_arr,
    const uint8_t* is_rand_f,
    const int8_t* user_emb,
    const int8_t* feed_hdec,
    const int32_t* iid_arr,
    const int32_t* eidx_arr,
    const int8_t* y_arr,
    const uint16_t* f1_f16,
    const uint16_t* f3_f16,
    const uint16_t* f5_f16,
    const int8_t* emb_tbl,
    int64_t max_i,
    const int32_t* c_map,
    int64_t nc,
    float* out_co_imp,   // [nc, 128]
    float* out_uimp,     // [nc, 128]
    int32_t* out_cimp,   // [nc]
    double* out_scal,    // [nc, 14]
    float* out_f5_first, // [nc]
    float* out_f5_last,  // [nc]
    int64_t* out_ts_first,
    int64_t* out_ts_last,
    int n_threads
) {
    // Helper to convert IEEE-754 binary16 (uint16_t) to float
    auto f16_to_f32 = [](uint16_t h) -> float {
        uint32_t sign = (h & 0x8000u) << 16;
        uint32_t exp  = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x03FFu;
        uint32_t f;
        if (exp == 0) {
            if (mant == 0) {
                f = sign;
            } else {
                exp = 1;
                while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
                mant &= 0x03FFu;
                f = sign | ((exp + 112) << 23) | (mant << 13);
            }
        } else if (exp == 31) {
            f = sign | 0x7F800000u | (mant << 13);
        } else {
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
        float res;
        std::memcpy(&res, &f, sizeof(float));
        return res;
    };

    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        float u_vec[128], h_vec[128], c_vec[128];

        for (int64_t f = 0; f < n_feeds; ++f) {
            int64_t a = co_arr[f], b = co_arr[f + 1];
            // Quick scan: does this feed contain ANY candidate belonging to this thread?
            bool any_hit = false;
            for (int64_t r = a; r < b; ++r) {
                int32_t ii = iid_arr[r];
                if (ii > 0 && ii < max_i) {
                    int32_t cl = c_map[ii];
                    if (cl >= 0 && (cl % nth) == tid) { any_hit = true; break; }
                }
            }
            if (!any_hit) continue;

            float un = norm128_i8(user_emb + f * 128, u_vec);
            float hn = norm128_i8(feed_hdec + f * 128, h_vec);
            bool has_h = (hn > 1e-6f);
            bool has_u = (un > 1e-6f);
            bool rf = (is_rand_f[f] != 0);
            int64_t tsf = ts_arr[f];

            for (int64_t r = a; r < b; ++r) {
                int32_t ii = iid_arr[r];
                if (ii <= 0 || ii >= max_i) continue;
                int32_t cl = c_map[ii];
                if (cl < 0 || (cl % nth) != tid) continue;

                double* sc = out_scal + static_cast<int64_t>(cl) * 14;
                sc[0] += 1.0;

                if (has_u) {
                    float* uo = out_uimp + static_cast<int64_t>(cl) * 128;
                    for (int d = 0; d < 128; ++d) uo[d] += u_vec[d];
                    out_cimp[cl] += 1;
                }
                if (has_h) {
                    float* co_p = out_co_imp + static_cast<int64_t>(cl) * 128;
                    for (int d = 0; d < 128; ++d) co_p[d] += h_vec[d];
                }

                int8_t yy = y_arr[r];
                if (rf) {
                    sc[6] += 1.0;
                    if (yy > 0) sc[7] += 1.0;
                }

                int32_t ei = eidx_arr[r];
                if (ei >= 0 && has_u) {
                    norm128_i8(emb_tbl + static_cast<int64_t>(ei) * 128, c_vec);
                    float ucos = dot128_f(c_vec, u_vec);
                    sc[1] += ucos;
                    sc[2] += static_cast<double>(ucos) * ucos;
                    sc[3] += 1.0;
                    if (yy > 0) {
                        sc[4] += ucos;
                        sc[5] += 1.0;
                    }
                }

                float v1 = f16_to_f32(f1_f16[r]);
                float v3 = f16_to_f32(f3_f16[r]);
                float v5 = f16_to_f32(f5_f16[r]);
                sc[8]  += v1;
                sc[9]  += static_cast<double>(v1) * v1;
                sc[10] += v3;
                sc[11] += static_cast<double>(v3) * v3;
                if (v5 > 0.0f) {
                    if (v5 < sc[12]) sc[12] = v5;
                    if (v5 > sc[13]) sc[13] = v5;
                    if (tsf < out_ts_first[cl]) {
                        out_ts_first[cl] = tsf;
                        out_f5_first[cl] = v5;
                    }
                    if (tsf >= out_ts_last[cl]) {
                        out_ts_last[cl] = tsf;
                        out_f5_last[cl] = v5;
                    }
                }
            }
        }
    }
}

void accum_train_histories_v2(
    int64_t n_feeds,
    const int64_t* ho_arr,
    const int8_t* user_emb,
    const int8_t* feed_hdec,
    const int32_t* hiid_arr,
    const int8_t* htype_arr,
    int64_t max_i,
    const int32_t* c_map,
    int64_t nc,
    float* out_co_hist,    // [nc, 128]
    float* out_uhist,      // [nc, 128]
    int32_t* out_chist,    // [nc]
    int32_t* out_co_chist, // [nc]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        float u_vec[128], h_vec[128];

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
            if (!any_hit) continue;

            float un = norm128_i8(user_emb + f * 128, u_vec);
            float hn = norm128_i8(feed_hdec + f * 128, h_vec);
            bool has_u = (un > 1e-6f);
            bool has_h = (hn > 1e-6f);

            for (int64_t r = a; r < b; ++r) {
                int32_t ii = hiid_arr[r];
                if (ii <= 0 || ii >= max_i) continue;
                int32_t cl = c_map[ii];
                if (cl < 0 || (cl % nth) != tid) continue;
                float w = (htype_arr[r] > 1) ? 2.0f : 1.0f;
                if (has_u) {
                    float* uo = out_uhist + static_cast<int64_t>(cl) * 128;
                    for (int d = 0; d < 128; ++d) uo[d] += u_vec[d];
                    out_chist[cl] += 1;
                }
                if (has_h) {
                    float* co_p = out_co_hist + static_cast<int64_t>(cl) * 128;
                    for (int d = 0; d < 128; ++d) co_p[d] += w * h_vec[d];
                    out_co_chist[cl] += 1;
                }
            }
        }
    }
}

}  // extern "C"
