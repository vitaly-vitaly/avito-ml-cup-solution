// Counter-Physics v6 C++ OpenMP library:
// Exact Log-CTR Linearization phi(f5) + Exact Empirical Click-to-Jump Latency Kernel F(dt)
// + Item-Specific Decay Rate / Effective Denominator N_eff + Multi-Feed Competing Attribution
// + Analytic Cold-Item Poisson LLR.
// Outputs NF = 64 orthogonal physics features (combined with v3 66 + old 57).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>

extern "C" {

static inline float to_phi(float f5, const float* phi_knots) {
    if (f5 <= 0.0f) return -1.0f;
    float xf = f5 * 62.0f;
    if (xf < 0.0f) xf = 0.0f;
    if (xf > 62.0f) xf = 62.0f;
    int k = static_cast<int>(xf);
    if (k >= 62) k = 61;
    float frac = xf - static_cast<float>(k);
    return phi_knots[k] + frac * (phi_knots[k + 1] - phi_knots[k]);
}

// Exact empirical click-to-jump latency CDF F(dt_sec) fitted from COLD(1/62) items in train.
// Smoothly monotone piecewise-linear interpolation, asymptote = 0.913.
static inline double latency_cdf(double dt_sec) {
    if (dt_sec <= 120.0) return 0.0;
    static const int N = 14;
    static const double T[N] = {
        120.0, 240.0, 360.0, 480.0, 600.0, 750.0, 900.0,
        1200.0, 1500.0, 1800.0, 2400.0, 3600.0, 5400.0, 7200.0
    };
    static const double F[N] = {
        0.000, 0.022, 0.074, 0.130, 0.165, 0.343, 0.471,
        0.679, 0.815, 0.835, 0.855, 0.880, 0.910, 0.913
    };
    if (dt_sec >= T[N - 1]) return F[N - 1];
    int lo = 0, hi = N - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (T[mid] <= dt_sec) lo = mid;
        else hi = mid;
    }
    double alpha = (dt_sec - T[lo]) / (T[hi] - T[lo]);
    return F[lo] + alpha * (F[hi] - F[lo]);
}

// Probability that a click at t_click shows up in f5 during (t_prev, t_cur]
static inline double kernel_interval(int64_t t_click, int64_t t_prev, int64_t t_cur) {
    if (t_click >= t_cur) return 0.0;
    double dt1 = static_cast<double>(t_cur - t_click);
    double dt0 = (t_prev > t_click) ? static_cast<double>(t_prev - t_click) : 0.0;
    double v = latency_cdf(dt1) - latency_cdf(dt0);
    return (v > 0.0) ? v : 0.0;
}

void compute_counter_physics_v6(
    int64_t nq,
    const int64_t* q_grp,
    const int64_t* q_ts,
    const float* q_val,
    const float* q_prob,
    int64_t no,
    const int64_t* o_grp,
    const int64_t* o_ts,
    const float* o_val,
    const float* o_prob,
    const float* phi_knots,  // length 63
    float* out,
    int n_threads
) {
    const int NF = 64;
    const float NANF = std::numeric_limits<float>::quiet_NaN();
    const float COLD = 1.0f / 62.0f;

    omp_set_num_threads(n_threads);

    #pragma omp parallel for schedule(static, 4096)
    for (int64_t i = 0; i < nq; ++i) {
        float* row = out + i * NF;
        for (int f = 0; f < NF; ++f) row[f] = NANF;

        int64_t g = q_grp[i];
        int64_t qt = q_ts[i];
        float qv = q_val[i];
        float qp = q_prob[i];
        float qphi = to_phi(qv, phi_knots);
        bool is_zero = (qv == 0.0f);
        bool is_cold = (std::fabs(qv - COLD) < 1e-6f);

        row[0] = qphi;

        const int64_t* it_beg = std::lower_bound(o_grp, o_grp + no, g);
        int64_t beg = it_beg - o_grp;
        if (beg >= no || o_grp[beg] != g) {
            row[17] = 0.0f; // item_obs_rate_h
            row[20] = 0.0f; // kern_cov_total
            row[21] = 0.0f; // kern_ev_up_raw
            row[22] = 0.0f; // kern_ev_dn_raw
            row[23] = 0.0f; // kern_ev_eq_raw
            row[24] = 0.0f; // kern_ev_up_attr
            row[25] = 0.0f; // kern_ev_up_dphi_attr
            row[26] = 0.0f; // kern_ev_dphi_net
            continue;
        }
        const int64_t* it_end = std::upper_bound(it_beg, o_grp + no, g);
        int64_t end = it_end - o_grp;

        const int64_t* it_ge = std::lower_bound(o_ts + beg, o_ts + end, qt);
        const int64_t* it_gt = std::upper_bound(it_ge, o_ts + end, qt);
        int64_t idx_ge = it_ge - o_ts;
        int64_t idx_gt = it_gt - o_ts;
        int64_t n_past = idx_ge - beg;
        int64_t n_tot = end - beg;

        // 1. Past phi deltas & item-specific decay rate / step scale (N_eff proxy)
        double past_neg_dphi = 0.0, past_neg_dt = 0.0;
        double all_neg_dphi = 0.0, all_neg_dt = 0.0;
        double abs_step_sum = 0.0;
        int abs_step_cnt = 0;

        if (n_past > 0) {
            float p1_phi = to_phi(o_val[idx_ge - 1], phi_knots);
            row[11] = qphi - p1_phi;  // past1_dphi
            if (n_past >= 2) {
                float p2_phi = to_phi(o_val[idx_ge - 2], phi_knots);
                row[12] = qphi - p2_phi;  // past2_dphi
            }
            for (int64_t k = beg + 1; k < idx_ge; ++k) {
                float p_prev = to_phi(o_val[k - 1], phi_knots);
                float p_cur  = to_phi(o_val[k], phi_knots);
                double dt_h = static_cast<double>(o_ts[k] - o_ts[k - 1]) / 3600.0;
                if (o_val[k - 1] > 0.0f && o_val[k] > 0.0f && dt_h > 0.01) {
                    float dp = p_cur - p_prev;
                    if (dp < 0.0f) {
                        past_neg_dphi += -dp;
                        past_neg_dt += dt_h;
                        all_neg_dphi += -dp;
                        all_neg_dt += dt_h;
                    }
                    if (std::fabs(dp) > 1e-6f) {
                        abs_step_sum += std::fabs(dp);
                        ++abs_step_cnt;
                    }
                }
            }
        }
        // Also measure decay rate from late future steps (t > qt + 2h) to avoid self-click bias
        for (int64_t k = idx_gt + 1; k < end; ++k) {
            if (o_ts[k - 1] < qt + 7200) continue;
            float p_prev = to_phi(o_val[k - 1], phi_knots);
            float p_cur  = to_phi(o_val[k], phi_knots);
            double dt_h = static_cast<double>(o_ts[k] - o_ts[k - 1]) / 3600.0;
            if (o_val[k - 1] > 0.0f && o_val[k] > 0.0f && dt_h > 0.01) {
                float dp = p_cur - p_prev;
                if (dp < 0.0f) {
                    all_neg_dphi += -dp;
                    all_neg_dt += dt_h;
                }
                if (std::fabs(dp) > 1e-6f) {
                    abs_step_sum += std::fabs(dp);
                    ++abs_step_cnt;
                }
            }
        }

        double span_h = (n_tot >= 2) ? static_cast<double>(o_ts[end - 1] - o_ts[beg]) / 3600.0 : 0.0;
        float neg_rate_past = (past_neg_dt > 0.05) ? static_cast<float>(past_neg_dphi / past_neg_dt) : NANF;
        float neg_rate_all  = (all_neg_dt > 0.05) ? static_cast<float>(all_neg_dphi / all_neg_dt) : NANF;
        float step_scale    = (abs_step_cnt > 0) ? static_cast<float>(abs_step_sum / abs_step_cnt) : NANF;
        float eff_rate      = std::isnan(neg_rate_all) ? 0.096f : neg_rate_all; // 0.096 = global median |dphi|/h!

        row[14] = neg_rate_past;
        row[15] = neg_rate_all;
        row[16] = step_scale;
        row[17] = static_cast<float>(n_tot / (span_h + 1.0));

        if (idx_gt >= end) {
            row[20] = 0.0f;
            row[21] = row[22] = row[23] = row[24] = row[25] = row[26] = 0.0f;
            continue;
        }

        // 2. Scan strictly-later observations: phi trajectories + exact latency-kernel attribution!
        // Find window of potential competing feeds: [qt - 2h, end)
        int64_t comp_beg = std::lower_bound(o_ts + beg, o_ts + end, qt - 7200) - o_ts;

        // First later obs
        int64_t t_first = o_ts[idx_gt];
        float v_first = o_val[idx_gt];
        float phi_first = to_phi(v_first, phi_knots);
        row[1] = phi_first - qphi; // a0_dphi
        row[18] = static_cast<float>(latency_cdf(static_cast<double>(t_first - qt))); // kern_first_obs_F
        row[20] = static_cast<float>(latency_cdf(static_cast<double>(o_ts[end - 1] - qt))); // kern_cov_total
        row[7] = to_phi(o_val[end - 1], phi_knots) - qphi; // last_dphi

        // Zero-transition features
        if (is_zero) {
            row[54] = (std::fabs(v_first - COLD) < 1e-6f) ? 1.0f : 0.0f;
            row[55] = (v_first > COLD + 1e-6f) ? 1.0f : 0.0f;
            row[56] = (v_first == 0.0f) ? 1.0f : 0.0f;
            row[57] = static_cast<float>(t_first - qt) / 3600.0f;
            row[58] = phi_first;
        }

        bool has_025 = false, has_05 = false, has_1 = false, has_2 = false, has_6 = false;
        bool found_fpos = false, found_chg = false;
        float max_dphi_015_2 = NANF, max_dphi_025_4 = NANF, max_dphi_all = NANF;
        float min_dphi_015_2 = NANF, min_dphi_025_4 = NANF;
        int64_t last_same_ts = qt;
        int n_same_before_chg = 0;

        double ev_up_raw = 0.0, ev_dn_raw = 0.0, ev_eq_raw = 0.0;
        double ev_up_attr = 0.0, ev_up_dphi_attr = 0.0, ev_dphi_net = 0.0;
        double ev_up_excess_attr = 0.0;
        double best_score = -1e9;
        float best_kself = NANF, best_kcomp = NANF, best_kshare = NANF, best_dphi = NANF, best_dt = NANF;
        int n_comp_same_before_jump = 0;

        float prev_v = qv;
        float prev_phi = qphi;
        int64_t prev_t = qt;
        bool any_up_step = false;
        int same_ts_skip = 0;

        for (int64_t k = idx_gt; k < end; ++k) {
            int64_t ot = o_ts[k];
            float ov = o_val[k];
            float ophi = to_phi(ov, phi_knots);
            double dt_s = static_cast<double>(ot - qt);
            float dt_h = static_cast<float>(dt_s / 3600.0);
            float dphi = ophi - qphi;
            float step_v = ov - prev_v;
            float step_phi = ophi - prev_phi;
            float step_dt_h = static_cast<float>(ot - prev_t) / 3600.0f;

            // Lag phi deltas
            if (!has_025 && dt_h > 0.25f) { has_025 = true; row[2] = dphi; row[44] = dphi + eff_rate * dt_h; }
            if (!has_05  && dt_h > 0.50f) { has_05  = true; row[3] = dphi; row[45] = dphi + eff_rate * dt_h; }
            if (!has_1   && dt_h > 1.00f) { has_1   = true; row[4] = dphi; row[46] = dphi + eff_rate * dt_h; }
            if (!has_2   && dt_h > 2.00f) { has_2   = true; row[5] = dphi; row[47] = dphi + eff_rate * dt_h; }
            if (!has_6   && dt_h > 6.00f) { has_6   = true; row[6] = dphi; }

            if (std::isnan(max_dphi_all) || dphi > max_dphi_all) max_dphi_all = dphi;
            if (dt_h > 0.15f && dt_h <= 2.0f) {
                if (std::isnan(max_dphi_015_2) || step_phi > max_dphi_015_2) max_dphi_015_2 = step_phi;
                if (std::isnan(min_dphi_015_2) || step_phi < min_dphi_015_2) min_dphi_015_2 = step_phi;
            }
            if (dt_h > 0.25f && dt_h <= 4.0f) {
                if (std::isnan(max_dphi_025_4) || step_phi > max_dphi_025_4) max_dphi_025_4 = step_phi;
                if (std::isnan(min_dphi_025_4) || step_phi < min_dphi_025_4) min_dphi_025_4 = step_phi;
            }

            if (!found_chg) {
                if (ov == qv) {
                    last_same_ts = ot;
                    ++n_same_before_chg;
                } else {
                    found_chg = true;
                    row[59] = static_cast<float>(latency_cdf(static_cast<double>(ot - qt)) - latency_cdf(static_cast<double>(last_same_ts - qt)));
                    row[60] = step_phi;
                }
            }

            // Latency-kernel attribution for interval (prev_t, ot] while dt <= 4h (where F(dt) still grows!)
            if (ot > prev_t && prev_t - qt < 10800) {
                double k_self = kernel_interval(qt, prev_t, ot);
                if (k_self > 1e-5) {
                    // Sum competing feeds' exact kernel weights for this SAME interval (prev_t, ot]!
                    double k_comp = 0.0;
                    double k_comp_max = 0.0;
                    // Competing feeds c in [comp_beg, k) whose timestamp < ot (excluding exact query timestamp self once)
                    bool skipped_self = false;
                    for (int64_t c = comp_beg; c < k; ++c) {
                        int64_t ct = o_ts[c];
                        if (ct >= ot) break;
                        if (!skipped_self && ct == qt && std::fabs(o_prob[c] - qp) < 1e-6f && o_val[c] == qv) {
                            skipped_self = true;
                            continue;
                        }
                        if (ot - ct > 10800) continue; // >3h ago: F already flat!
                        double kc = kernel_interval(ct, prev_t, ot) * static_cast<double>(o_prob[c]);
                        k_comp += kc;
                        if (kc > k_comp_max) k_comp_max = kc;
                    }
                    double share = (qp * k_self) / (qp * k_self + k_comp + 1e-4);
                    float step_excess = step_phi + eff_rate * step_dt_h;

                    if (step_v > 0.0f) {
                        ev_up_raw += k_self;
                        ev_up_attr += k_self * share;
                        ev_up_dphi_attr += k_self * static_cast<double>(step_phi) * share;
                        ev_up_excess_attr += k_self * static_cast<double>(step_excess) * share;
                        double sc = k_self * static_cast<double>(step_phi);
                        if (sc > best_score) {
                            best_score = sc;
                            best_kself = static_cast<float>(k_self);
                            best_kcomp = static_cast<float>(k_comp);
                            best_kshare = static_cast<float>(share);
                            best_dphi = step_phi;
                            best_dt = dt_h;
                        }
                    } else if (step_v < 0.0f) {
                        ev_dn_raw += k_self;
                    } else {
                        ev_eq_raw += k_self;
                    }
                    ev_dphi_net += k_self * static_cast<double>(step_excess) / (1.0 + k_comp / (qp + 0.01));

                    // First positive jump (ov > qv) exact kernel attribution
                    if (!found_fpos && ov > qv) {
                        found_fpos = true;
                        row[13] = dphi;         // fpos_dphi
                        row[27] = step_phi;     // fpos_step_dphi
                        row[28] = static_cast<float>(k_self);
                        row[29] = static_cast<float>(k_comp);
                        row[30] = static_cast<float>(share);
                        row[31] = static_cast<float>(k_self / (k_comp + 0.01));
                        row[32] = static_cast<float>(k_comp_max);
                        row[33] = step_phi / (std::isnan(step_scale) ? 0.15f : (step_scale + 0.03f)); // fpos_step_z
                        row[34] = step_excess;
                        row[35] = static_cast<float>(n_comp_same_before_jump);
                        // Analytic cold-item jump LLR (vs background jump rate ~0.12/h)
                        double bg = 0.10 * std::max(static_cast<double>(step_dt_h), 0.05) + k_comp;
                        row[48] = static_cast<float>(std::log((k_self + bg + 1e-4) / (bg + 1e-4)));
                    }
                }
            }
            if (!found_fpos && ov > qv) {
                // Jump happened after 3h (k_self ~ 0)
                found_fpos = true;
                row[13] = dphi;
                row[27] = step_phi;
                row[28] = 0.0f;
                row[33] = step_phi / (std::isnan(step_scale) ? 0.15f : (step_scale + 0.03f));
                row[35] = static_cast<float>(n_comp_same_before_jump);
            }
            if (!found_fpos && ov == qv) {
                ++n_comp_same_before_jump;
            }
            if (step_v > 0.0f && !any_up_step && dt_h <= 4.0f) {
                any_up_step = true;
                row[49] = dt_h;
                row[50] = step_phi;
            }

            if (ot > prev_t) {
                prev_v = ov;
                prev_phi = ophi;
                prev_t = ot;
            }
        }

        // Exact kernel-weighted competing mass at fixed lags (0.25h, 0.5h, 1.0h, 2.0h)
        // = sum_{c != q} p_c * F(t_obs - t_c) for first obs past each lag
        auto comp_at_lag = [&](float lag_h) -> float {
            int64_t target_t = qt + static_cast<int64_t>(lag_h * 3600.0f);
            const int64_t* it_l = std::lower_bound(o_ts + idx_gt, o_ts + end, target_t);
            if (it_l >= o_ts + end) return NANF;
            int64_t k_l = it_l - o_ts;
            int64_t tl = o_ts[k_l];
            double s = 0.0;
            bool sk = false;
            for (int64_t c = comp_beg; c < k_l; ++c) {
                int64_t ct = o_ts[c];
                if (ct >= tl) break;
                if (!sk && ct == qt && std::fabs(o_prob[c] - qp) < 1e-6f && o_val[c] == qv) { sk = true; continue; }
                // Exclude clicks that would already have landed before qt!
                s += kernel_interval(ct, qt, tl) * static_cast<double>(o_prob[c]);
            }
            return static_cast<float>(s);
        };
        row[40] = comp_at_lag(0.0f);
        row[41] = comp_at_lag(0.25f);
        row[42] = comp_at_lag(0.50f);
        row[43] = comp_at_lag(1.00f);

        double last_same_F = latency_cdf(static_cast<double>(last_same_ts - qt));
        row[8]  = max_dphi_015_2;
        row[9]  = max_dphi_025_4;
        row[10] = max_dphi_all;
        row[61] = min_dphi_015_2;
        row[62] = min_dphi_025_4;
        row[19] = static_cast<float>(last_same_F); // kern_last_same_F!
        row[21] = static_cast<float>(ev_up_raw);
        row[22] = static_cast<float>(ev_dn_raw);
        row[23] = static_cast<float>(ev_eq_raw);
        row[24] = static_cast<float>(ev_up_attr);
        row[25] = static_cast<float>(ev_up_dphi_attr);
        row[26] = static_cast<float>(ev_dphi_net);
        row[63] = static_cast<float>(ev_up_excess_attr);

        row[36] = best_kself;
        row[37] = best_kcomp;
        row[38] = best_kshare;
        row[39] = best_dphi;
        row[51] = best_dt;

        // Cold-specific exact analytic Bayes features
        if (is_cold) {
            row[52] = static_cast<float>(std::log(std::max(1.0 - last_same_F, 0.05))); // analytic cold miss LLR!
            row[53] = found_fpos ? row[30] : 0.0f;
        }
    }
}

}  // extern "C"
