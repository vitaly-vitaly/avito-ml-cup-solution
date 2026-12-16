// Counter-Physics v11 Raw f5 Trajectory Extractor (C++ OpenMP):
// Fixes EVERY verified bug in f5_traj_extract.cpp:
//   1. Exact 2-regime empirical click-to-jump latency kernel (>16m hard floor, K_cold / K_warm up to 6h!).
//   2. Explicit row_id self-exclusion (o_rid[p] == q_rid[r]) — never feeds self-probability token back!
//   3. Fixes past token dphi_step (true stepwise phi_k - phi_{k-1} instead of duplicating ph - phiq!).
//   4. Supports val->test past observer bridge (pass negative o_rid for val past rows in test!).
// Output per step k (10 features):
//   0: sign(dt_h) * log1p(|dt_h| * 12)
//   1: clamp(dt_h / 24.0, -4, 4)
//   2: is_future (dt > 0)
//   3: phi(f5_k) - phi(f5_q)
//   4: true stepwise phi(f5_k) - phi(f5_{k-1})   [FIXED for past tokens too!]
//   5: f5_k
//   6: is_f5_cold_or_zero (0=warm, 1=cold 1/62, 2=zero)
//   7: comp_p_k (strictly cavity competing prob, self excluded!)
//   8: F_lat_v11(dt_k) (exact 2-regime >16m kernel!)
//   9: K_self_step_v11 = F(t_k - t_q) - F(t_{k-1} - t_q)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

extern "C" {

static inline float to_phi(float f5, const float* knots) {
    if (f5 <= 0.0f) return -1.0f;
    float xf = f5 * 62.0f;
    if (xf < 0.0f) xf = 0.0f;
    if (xf > 62.0f) xf = 62.0f;
    int k = static_cast<int>(xf);
    if (k >= 62) k = 61;
    return knots[k] + (xf - static_cast<float>(k)) * (knots[k + 1] - knots[k]);
}

static inline float latency_cdf_v11(float dt_sec, bool is_cold) {
    if (dt_sec <= 960.0f) return 0.0f;
    if (is_cold) {
        static const float T[13] = {960.f, 1080.f, 1200.f, 1380.f, 1560.f, 1800.f, 2400.f, 3600.f, 5400.f, 7200.f, 10800.f, 14400.f, 21600.f};
        static const float F[13] = {0.000f, 0.120f, 0.280f, 0.500f, 0.680f, 0.750f, 0.770f, 0.785f, 0.805f, 0.825f, 0.855f, 0.880f, 0.892f};
        if (dt_sec >= T[12]) return F[12];
        int lo = 0, hi = 12;
        while (lo + 1 < hi) { int m = (lo + hi) >> 1; if (T[m] <= dt_sec) lo = m; else hi = m; }
        return F[lo] + (dt_sec - T[lo]) / (T[hi] - T[lo]) * (F[hi] - F[lo]);
    } else {
        static const float T[12] = {960.f, 1080.f, 1200.f, 1500.f, 1800.f, 2700.f, 3600.f, 5400.f, 7200.f, 10800.f, 14400.f, 21600.f};
        static const float F[12] = {0.000f, 0.150f, 0.280f, 0.300f, 0.320f, 0.350f, 0.380f, 0.450f, 0.520f, 0.650f, 0.810f, 0.960f};
        if (dt_sec >= T[11]) return F[11];
        int lo = 0, hi = 11;
        while (lo + 1 < hi) { int m = (lo + hi) >> 1; if (T[m] <= dt_sec) lo = m; else hi = m; }
        return F[lo] + (dt_sec - T[lo]) / (T[hi] - T[lo]) * (F[hi] - F[lo]);
    }
}

void extract_f5_trajectories_v11(
    int64_t n_q,
    const int64_t* q_idx_sel,
    const int64_t* q_grp,
    const int64_t* q_ts,
    const float* q_f5,
    const int64_t* q_rid,
    int64_t n_o,
    const int64_t* o_grp,
    const int64_t* o_ts,
    const float* o_f5,
    const float* o_prob,
    const int64_t* o_rid,
    const float* phi_knots,
    int max_len,
    float* out_seq,
    int32_t* out_len,
    int n_threads
) {
    const float COLD = 1.0f / 62.0f;
    omp_set_num_threads(n_threads);

    #pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t qi = 0; qi < n_q; ++qi) {
        int64_t r = q_idx_sel[qi];
        int64_t g = q_grp[r];
        int64_t tq = q_ts[r];
        float f5q = q_f5[r];
        int64_t qrid = q_rid[r];
        float phiq = to_phi(f5q, phi_knots);
        bool is_cold_q = (std::fabs(f5q - COLD) < 1e-6f);

        float* seq = out_seq + qi * max_len * 10;
        std::memset(seq, 0, static_cast<size_t>(max_len) * 10 * sizeof(float));

        const int64_t* lo_p = std::lower_bound(o_grp, o_grp + n_o, g);
        int64_t a = lo_p - o_grp;
        if (a >= n_o || o_grp[a] != g) { out_len[qi] = 0; continue; }
        const int64_t* hi_p = std::upper_bound(o_grp + a, o_grp + n_o, g);
        int64_t b = hi_p - o_grp;

        const int64_t* mid_p = std::upper_bound(o_ts + a, o_ts + b, tq);
        int64_t mid = mid_p - o_ts;

        // Gather up to 8 nearest past/same-ts non-self events and up to max_len-8 future events
        int max_past = std::min<int>(8, max_len / 4);
        int64_t p_end = mid;
        int64_t p_beg = std::max<int64_t>(a, p_end - max_past - 2);  // +2 margin for self-skip
        int64_t f_beg = mid;
        int64_t f_end = std::min<int64_t>(b, f_beg + max_len);

        // First collect valid non-self past indices (newest up to max_past, or more if few future)
        int n_fut_avail = static_cast<int>(f_end - f_beg);
        int target_past = (n_fut_avail < max_len - max_past) ? (max_len - n_fut_avail) : max_past;
        int64_t past_idx[64];
        int n_past = 0;
        for (int64_t p = p_end - 1; p >= a && n_past < target_past && n_past < 64; --p) {
            if (o_rid[p] == qrid) continue;  // EXACT self-exclusion!
            past_idx[n_past++] = p;
        }
        // Reverse past_idx to chronological order
        for (int i = 0; i < n_past / 2; ++i) std::swap(past_idx[i], past_idx[n_past - 1 - i]);

        int len = 0;
        float prev_past_phi = -2.0f;
        for (int i = 0; i < n_past && len < max_len; ++i) {
            int64_t p = past_idx[i];
            int64_t dt_s = o_ts[p] - tq;
            float dt_h = static_cast<float>(dt_s) / 3600.0f;
            float fv = o_f5[p];
            float ph = to_phi(fv, phi_knots);
            float sgn = (dt_h < 0.0f) ? -1.0f : 0.0f;
            float dphi_step = 0.0f;
            if (prev_past_phi > -0.5f && ph > -0.5f) dphi_step = ph - prev_past_phi;
            else if (ph > -0.5f && phiq > -0.5f) dphi_step = ph - phiq;
            if (ph > -0.5f) prev_past_phi = ph;

            float* srow = seq + len * 10;
            srow[0] = sgn * std::log1p(std::fabs(dt_h) * 12.0f);
            srow[1] = std::max(-4.0f, std::min(4.0f, dt_h / 24.0f));
            srow[2] = 0.0f;
            srow[3] = (ph > -0.5f && phiq > -0.5f) ? std::max(-5.0f, std::min(5.0f, ph - phiq)) : 0.0f;
            srow[4] = std::max(-5.0f, std::min(5.0f, dphi_step));
            srow[5] = fv;
            srow[6] = (fv == 0.0f) ? 2.0f : ((std::fabs(fv - COLD) < 1e-6f) ? 1.0f : 0.0f);
            srow[7] = o_prob[p];
            srow[8] = 0.0f;
            srow[9] = 0.0f;
            ++len;
        }

        float prev_phi = phiq;
        int64_t prev_t = tq;
        bool has_prev_fut = false;
        for (int64_t p = f_beg; p < f_end && len < max_len; ++p) {
            if (o_rid[p] == qrid) continue;
            int64_t dt_s = o_ts[p] - tq;
            float dt_h = static_cast<float>(dt_s) / 3600.0f;
            float fv = o_f5[p];
            float ph = to_phi(fv, phi_knots);
            float f_lat = latency_cdf_v11(static_cast<float>(dt_s), is_cold_q);
            float f_prev = has_prev_fut ? latency_cdf_v11(static_cast<float>(prev_t - tq), is_cold_q) : 0.0f;
            float k_self = std::max(0.0f, f_lat - f_prev);
            float dphi_step = (ph > -0.5f && prev_phi > -0.5f) ? (ph - prev_phi) : 0.0f;
            prev_phi = ph;
            prev_t = o_ts[p];
            has_prev_fut = true;

            float* srow = seq + len * 10;
            srow[0] = std::log1p(std::fabs(dt_h) * 12.0f);
            srow[1] = std::max(-4.0f, std::min(4.0f, dt_h / 24.0f));
            srow[2] = 1.0f;
            srow[3] = (ph > -0.5f && phiq > -0.5f) ? std::max(-5.0f, std::min(5.0f, ph - phiq)) : 0.0f;
            srow[4] = std::max(-5.0f, std::min(5.0f, dphi_step));
            srow[5] = fv;
            srow[6] = (fv == 0.0f) ? 2.0f : ((std::fabs(fv - COLD) < 1e-6f) ? 1.0f : 0.0f);
            srow[7] = o_prob[p];
            srow[8] = f_lat;
            srow[9] = k_self;
            ++len;
        }
        out_len[qi] = len;
    }
}

}  // extern "C"
