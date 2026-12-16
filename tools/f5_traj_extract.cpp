// Blazing-fast C++ OpenMP Raw f5 Trajectory Extractor for Neural f5 Trajectory Transformer!
// For EVERY query row with >=1 future observer in the same (win, item), extracts up to L=32
// chronologically nearest past+future observer events around t_q:
//   Per step k (10 features):
//     0: sign(dt_h) * log1p(|dt_h| * 12)   (multi-scale signed time offset in 5-min log units)
//     1: dt_h / 24.0                        (linear time offset in days)
//     2: is_future (dt > 0)
//     3: phi(f5_k) - phi(f5_q)              (log-CTR jump relative to query)
//     4: phi(f5_k) - phi(f5_{k-1})          (stepwise log-CTR jump!)
//     5: f5_k                               (raw f5 at observer k)
//     6: is_f5_cold_or_zero (0=warm, 1=cold 1/62, 2=zero)
//     7: comp_p_k                           (competing feed's prior click prob p_k!)
//     8: F_lat(dt_k)                        (empirical click-to-jump latency CDF at dt_k)
//     9: K_self_step = F(t_k - t_q) - F(t_{k-1} - t_q) (query click attribution weight for this interval!)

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

static inline float latency_cdf(float dt_sec) {
    if (dt_sec <= 120.0f) return 0.0f;
    static const float t_kn[13] = {120.f, 240.f, 360.f, 480.f, 600.f, 750.f, 900.f, 1200.f, 1500.f, 1800.f, 2400.f, 3600.f, 5400.f};
    static const float f_kn[13] = {0.000f, 0.014f, 0.074f, 0.144f, 0.240f, 0.343f, 0.471f, 0.679f, 0.834f, 0.888f, 0.908f, 0.912f, 0.913f};
    if (dt_sec >= t_kn[12]) return f_kn[12];
    int lo = 0, hi = 12;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (t_kn[mid] <= dt_sec) lo = mid;
        else hi = mid;
    }
    return f_kn[lo] + (dt_sec - t_kn[lo]) / (t_kn[hi] - t_kn[lo]) * (f_kn[hi] - f_kn[lo]);
}

void extract_f5_trajectories(
    int64_t n_q,
    const int64_t* q_idx_sel,  // indices into full query arrays (only has_obs rows!)
    const int64_t* q_grp,
    const int64_t* q_ts,
    const float* q_f5,
    int64_t n_o,
    const int64_t* o_grp,      // sorted by (o_grp, o_ts)
    const int64_t* o_ts,
    const float* o_f5,
    const float* o_prob,
    const float* phi_knots,
    int max_len,               // e.g. 32
    float* out_seq,            // [n_q, max_len, 10]
    int32_t* out_len,          // [n_q]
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
        float phiq = to_phi(f5q, phi_knots);
        float* seq = out_seq + qi * max_len * 10;
        std::memset(seq, 0, static_cast<size_t>(max_len) * 10 * sizeof(float));

        const int64_t* lo_p = std::lower_bound(o_grp, o_grp + n_o, g);
        int64_t a = lo_p - o_grp;
        if (a >= n_o || o_grp[a] != g) { out_len[qi] = 0; continue; }
        const int64_t* hi_p = std::upper_bound(o_grp + a, o_grp + n_o, g);
        int64_t b = hi_p - o_grp;

        // Find split point where o_ts > tq (future starts at mid)
        const int64_t* mid_p = std::upper_bound(o_ts + a, o_ts + b, tq);
        int64_t mid = mid_p - o_ts;

        // Take up to 8 nearest past/same-ts events (ending right before mid) and up to max_len-8 nearest future events!
        int max_past = std::min<int>(8, max_len / 4);
        int64_t p_end = mid;
        int64_t p_beg = std::max<int64_t>(a, p_end - max_past);
        int n_past = static_cast<int>(p_end - p_beg);
        int max_fut = max_len - n_past;
        int64_t f_beg = mid;
        int64_t f_end = std::min<int64_t>(b, f_beg + max_fut);
        // If fewer future events, allow more past events up to max_len
        int n_fut = static_cast<int>(f_end - f_beg);
        if (n_fut < max_fut && p_beg > a) {
            p_beg = std::max<int64_t>(a, p_end - (max_len - n_fut));
        }

        int len = 0;
        float prev_phi = phiq;
        int64_t prev_t = tq;
        bool has_prev_fut = false;

        for (int64_t p = p_beg; p < f_end && len < max_len; ++p) {
            // Skip exact self-identical event at tq if same f5 and only one copy? Keep all competing/same-ts obs!
            int64_t dt_s = o_ts[p] - tq;
            float dt_h = static_cast<float>(dt_s) / 3600.0f;
            float fv = o_f5[p];
            float ph = to_phi(fv, phi_knots);
            float sgn = (dt_h > 0.0f) ? 1.0f : ((dt_h < 0.0f) ? -1.0f : 0.0f);
            float f_lat = (dt_s > 0) ? latency_cdf(static_cast<float>(dt_s)) : 0.0f;
            float k_self = 0.0f;
            float dphi_step = 0.0f;
            if (dt_s > 0) {
                float f_prev = has_prev_fut ? latency_cdf(static_cast<float>(prev_t - tq)) : 0.0f;
                k_self = std::max(0.0f, f_lat - f_prev);
                dphi_step = (ph > -0.5f && prev_phi > -0.5f) ? (ph - prev_phi) : 0.0f;
                prev_phi = ph;
                prev_t = o_ts[p];
                has_prev_fut = true;
            } else {
                dphi_step = (ph > -0.5f && phiq > -0.5f) ? (ph - phiq) : 0.0f;
            }

            float* srow = seq + len * 10;
            srow[0] = sgn * std::log1p(std::fabs(dt_h) * 12.0f);
            srow[1] = std::max(-4.0f, std::min(4.0f, dt_h / 24.0f));
            srow[2] = (dt_s > 0) ? 1.0f : 0.0f;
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
