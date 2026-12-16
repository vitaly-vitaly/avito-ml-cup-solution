// Ultra-fast OpenMP C++ kernel for 128-D Vector-Valued Residual Empirical Bayes (VecEB-128)
// Accumulates 246.7M train clicks/expected-probs AND 583.6M train histories into compact val+test item tables!
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

extern "C" {

// Pre-normalize int8 [N, 128] embeddings to unit float32 [N, 128] + ok mask
void normalize_i8_128(
    int64_t n,
    const int8_t* src,
    float* dst,
    uint8_t* ok_out,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const int8_t* s = src + i * 128;
        float* d = dst + i * 128;
        float n2 = 0.0f;
        for (int k = 0; k < 128; ++k) {
            float v = static_cast<float>(s[k]);
            n2 += v * v;
        }
        if (n2 > 1e-6f) {
            float inv = 1.0f / std::sqrt(n2);
            for (int k = 0; k < 128; ++k) d[k] = static_cast<float>(s[k]) * inv;
            ok_out[i] = 1;
        } else {
            std::memset(d, 0, 128 * sizeof(float));
            ok_out[i] = 0;
        }
    }
}

// Accumulate one chunk of train candidate rows into (U_y, U_p, U_exp, S_y, S_p, S_n).
// Parallelized cleanly by partitioning target compact item index across threads (ZERO atomics, ZERO contention!).
void accum_click_veceb_chunk(
    int64_t n_rows,
    const int32_t* compact_idx,   // [n_rows]: -1 if not in val/test, else [0..n_u-1]
    const int32_t* row_feed,      // [n_rows]: local feed index in u_unit
    const int8_t* y,              // [n_rows]
    const float* prob,            // [n_rows]
    const float* u_unit,          // [n_feeds_chunk, 128]
    const uint8_t* u_ok,          // [n_feeds_chunk]
    int64_t n_u,
    float* U_y,                   // [n_u, 128]
    float* U_p,                   // [n_u, 128]
    float* U_exp,                 // [n_u, 128]
    float* S_y,                   // [n_u]
    float* S_p,                   // [n_u]
    float* S_n,                   // [n_u]
    int n_threads
) {
    if (n_threads <= 0) n_threads = 4;
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const int64_t lo = (n_u * tid) / nt;
        const int64_t hi = (n_u * (tid + 1)) / nt;
        for (int64_t r = 0; r < n_rows; ++r) {
            const int32_t ci = compact_idx[r];
            if (ci < lo || ci >= hi) continue;
            const int32_t lf = row_feed[r];
            if (!u_ok[lf]) continue;
            const float* uv = u_unit + static_cast<int64_t>(lf) * 128;
            const float yf = static_cast<float>(y[r]);
            const float pf = prob[r];
            const int64_t off = static_cast<int64_t>(ci) * 128;
            float* dy = U_y + off;
            float* dp = U_p + off;
            float* de = U_exp + off;
            if (yf > 0.5f) {
                for (int k = 0; k < 128; ++k) {
                    const float uk = uv[k];
                    dy[k] += uk;
                    dp[k] += pf * uk;
                    de[k] += uk;
                }
            } else {
                for (int k = 0; k < 128; ++k) {
                    const float uk = uv[k];
                    dp[k] += pf * uk;
                    de[k] += uk;
                }
            }
            S_y[ci] += yf;
            S_p[ci] += pf;
            S_n[ci] += 1.0f;
        }
    }
}

// Accumulate one chunk of train history events into (U_hall, U_hhi, C_hall, C_hhi).
void accum_hist_veceb_chunk(
    int64_t n_ev,
    const int32_t* compact_idx,   // [n_ev]: -1 if not in val/test
    const int32_t* ev_feed,       // [n_ev]: local feed index
    const int8_t* ev_et,          // [n_ev]
    const float* u_unit,          // [n_feeds_chunk, 128]
    const uint8_t* u_ok,          // [n_feeds_chunk]
    int64_t n_u,
    float* U_hall,                // [n_u, 128]
    float* U_hhi,                 // [n_u, 128]
    float* C_hall,                // [n_u]
    float* C_hhi,                 // [n_u]
    int n_threads
) {
    if (n_threads <= 0) n_threads = 4;
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const int64_t lo = (n_u * tid) / nt;
        const int64_t hi = (n_u * (tid + 1)) / nt;
        for (int64_t r = 0; r < n_ev; ++r) {
            const int32_t ci = compact_idx[r];
            if (ci < lo || ci >= hi) continue;
            const int32_t lf = ev_feed[r];
            if (!u_ok[lf]) continue;
            const float* uv = u_unit + static_cast<int64_t>(lf) * 128;
            const int64_t off = static_cast<int64_t>(ci) * 128;
            float* da = U_hall + off;
            for (int k = 0; k < 128; ++k) da[k] += uv[k];
            C_hall[ci] += 1.0f;
            if (ev_et[r] >= 2) {
                float* dh = U_hhi + off;
                for (int k = 0; k < 128; ++k) dh[k] += uv[k];
                C_hhi[ci] += 1.0f;
            }
        }
    }
}

// Query 8 click-based VecEB features for a split (val/test):
//  0: veceb_resid_dot     = dot(u, (U_y - U_p) / sqrt(S_p + 2))
//  1: veceb_resid_perp    = dot(u, r_perp / sqrt(S_p + 2))  (100% orthogonal to U_exp -> pure user-segment shift!)
//  2: veceb_resid_cos     = cos(u, U_y - U_p) * sqrt(S_y / (S_y + 2))
//  3: veceb_click_cos     = cos(u, U_y) * sqrt(S_y / (S_y + 1))
//  4: veceb_exp_cos       = cos(u, U_exp) * sqrt(S_n / (S_n + 2))
//  5: veceb_click_m_exp   = (cos(u, U_y) - cos(u, U_exp)) * sqrt(S_y / (S_y + 1))
//  6: veceb_resid_h85_dot = dot(h85, r_perp / sqrt(S_p + 2))  (user live history centroid dot residual vector!)
//  7: veceb_click_h85_cos = cos(h85, U_y) * sqrt(S_y / (S_y + 1))
void query_click_veceb(
    int64_t n_rows,
    const int32_t* compact_idx,
    const int32_t* row_feed,
    const float* u_unit,
    const uint8_t* u_ok,
    const float* h85_unit,
    const uint8_t* h85_ok,
    const float* U_y,
    const float* U_p,
    const float* U_exp,
    const float* S_y,
    const float* S_p,
    const float* S_n,
    float* out8,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n_rows; ++r) {
        float* dst = out8 + r * 8;
        for (int j = 0; j < 8; ++j) dst[j] = 0.0f;
        const int32_t ci = compact_idx[r];
        if (ci < 0) continue;
        const float sn = S_n[ci];
        if (sn < 0.5f) continue;
        const int32_t f = row_feed[r];
        const bool uok = (u_ok[f] != 0);
        const bool hok = (h85_ok[f] != 0);
        if (!uok && !hok) continue;

        const int64_t off = static_cast<int64_t>(ci) * 128;
        const float* uy = U_y + off;
        const float* up = U_p + off;
        const float* ue = U_exp + off;
        const float sy = S_y[ci];
        const float sp = S_p[ci];
        const float inv_sp = 1.0f / std::sqrt(sp + 2.0f);
        const float shr_y1 = std::sqrt(sy / (sy + 1.0f));
        const float shr_y2 = std::sqrt(sy / (sy + 2.0f));
        const float shr_n2 = std::sqrt(sn / (sn + 2.0f));

        // Compute norms & projection of r_vec = uy - up onto ue
        float ne2 = 0.0f, ny2 = 0.0f, nr2 = 0.0f, re_dot = 0.0f;
        for (int k = 0; k < 128; ++k) {
            const float ek = ue[k];
            const float yk = uy[k];
            const float rk = yk - up[k];
            ne2 += ek * ek;
            ny2 += yk * yk;
            nr2 += rk * rk;
            re_dot += rk * ek;
        }
        const float proj_coef = (ne2 > 1e-8f) ? (re_dot / ne2) : 0.0f;
        const float inv_ne = (ne2 > 1e-8f) ? (1.0f / std::sqrt(ne2)) : 0.0f;
        const float inv_ny = (ny2 > 1e-8f) ? (1.0f / std::sqrt(ny2)) : 0.0f;
        const float inv_nr = (nr2 > 1e-8f) ? (1.0f / std::sqrt(nr2)) : 0.0f;

        if (uok) {
            const float* uv = u_unit + static_cast<int64_t>(f) * 128;
            float ur = 0.0f, u_rp = 0.0f, uy_d = 0.0f, ue_d = 0.0f;
            for (int k = 0; k < 128; ++k) {
                const float uk = uv[k];
                const float rk = uy[k] - up[k];
                ur += uk * rk;
                u_rp += uk * (rk - proj_coef * ue[k]);
                uy_d += uk * uy[k];
                ue_d += uk * ue[k];
            }
            const float c_y = uy_d * inv_ny;
            const float c_e = ue_d * inv_ne;
            dst[0] = ur * inv_sp;
            dst[1] = u_rp * inv_sp;
            dst[2] = (ur * inv_nr) * shr_y2;
            dst[3] = c_y * shr_y1;
            dst[4] = c_e * shr_n2;
            dst[5] = (sy >= 1.0f && ne2 > 1e-8f) ? ((c_y - c_e) * shr_y1) : 0.0f;
        }
        if (hok) {
            const float* hv = h85_unit + static_cast<int64_t>(f) * 128;
            float h_rp = 0.0f, hy_d = 0.0f;
            for (int k = 0; k < 128; ++k) {
                const float hk = hv[k];
                const float rk = uy[k] - up[k];
                h_rp += hk * (rk - proj_coef * ue[k]);
                hy_d += hk * uy[k];
            }
            dst[6] = h_rp * inv_sp;
            dst[7] = (hy_d * inv_ny) * shr_y1;
        }
    }
}

// Query 6 history-based VecEB features for a split (val/test):
//  0: veceb_hall_cos     = cos(u, U_hall) * sqrt(C_hall / (C_hall + 1))
//  1: veceb_hhi_cos      = cos(u, U_hhi)  * sqrt(C_hhi  / (C_hhi  + 1))
//  2: veceb_hhi_m_hall   = (cos(u, U_hhi) - cos(u, U_hall)) * sqrt(C_hhi / (C_hhi + 1))
//  3: veceb_h_perp       = dot(u, (U_hhi - proj_{U_hall}(U_hhi)) / sqrt(C_hhi + 2))
//  4: veceb_h85_hall_cos = cos(h85, U_hall) * sqrt(C_hall / (C_hall + 1))
//  5: veceb_h85_hhi_cos  = cos(h85, U_hhi)  * sqrt(C_hhi  / (C_hhi  + 1))
void query_hist_veceb(
    int64_t n_rows,
    const int32_t* compact_idx,
    const int32_t* row_feed,
    const float* u_unit,
    const uint8_t* u_ok,
    const float* h85_unit,
    const uint8_t* h85_ok,
    const float* U_hall,
    const float* U_hhi,
    const float* C_hall,
    const float* C_hhi,
    float* out6,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n_rows; ++r) {
        float* dst = out6 + r * 6;
        for (int j = 0; j < 6; ++j) dst[j] = 0.0f;
        const int32_t ci = compact_idx[r];
        if (ci < 0) continue;
        const float ca = C_hall[ci];
        if (ca < 0.5f) continue;
        const int32_t f = row_feed[r];
        const bool uok = (u_ok[f] != 0);
        const bool hok = (h85_ok[f] != 0);
        if (!uok && !hok) continue;

        const int64_t off = static_cast<int64_t>(ci) * 128;
        const float* ua = U_hall + off;
        const float* uh = U_hhi + off;
        const float ch = C_hhi[ci];
        const float shr_a = std::sqrt(ca / (ca + 1.0f));
        const float shr_h = std::sqrt(ch / (ch + 1.0f));
        const float inv_ch = 1.0f / std::sqrt(ch + 2.0f);

        float na2 = 0.0f, nh2 = 0.0f, ha_dot = 0.0f;
        for (int k = 0; k < 128; ++k) {
            na2 += ua[k] * ua[k];
            nh2 += uh[k] * uh[k];
            ha_dot += uh[k] * ua[k];
        }
        const float inv_na = (na2 > 1e-8f) ? (1.0f / std::sqrt(na2)) : 0.0f;
        const float inv_nh = (nh2 > 1e-8f) ? (1.0f / std::sqrt(nh2)) : 0.0f;
        const float proj_ha = (na2 > 1e-8f) ? (ha_dot / na2) : 0.0f;

        if (uok) {
            const float* uv = u_unit + static_cast<int64_t>(f) * 128;
            float da = 0.0f, dh = 0.0f, dperp = 0.0f;
            for (int k = 0; k < 128; ++k) {
                const float uk = uv[k];
                da += uk * ua[k];
                dh += uk * uh[k];
                dperp += uk * (uh[k] - proj_ha * ua[k]);
            }
            const float c_a = da * inv_na;
            const float c_h = dh * inv_nh;
            dst[0] = c_a * shr_a;
            dst[1] = c_h * shr_h;
            dst[2] = (ch >= 1.0f && na2 > 1e-8f) ? ((c_h - c_a) * shr_h) : 0.0f;
            dst[3] = (ch >= 1.0f && na2 > 1e-8f) ? (dperp * inv_ch) : 0.0f;
        }
        if (hok) {
            const float* hv = h85_unit + static_cast<int64_t>(f) * 128;
            float da = 0.0f, dh = 0.0f;
            for (int k = 0; k < 128; ++k) {
                da += hv[k] * ua[k];
                dh += hv[k] * uh[k];
            }
            dst[4] = (da * inv_na) * shr_a;
            dst[5] = (dh * inv_nh) * shr_h;
        }
    }
}

}  // extern "C"
