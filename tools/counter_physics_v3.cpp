// Counter-Physics v3 C++ OpenMP library:
// Extends v2 (56 features) with 10 exact Bayesian competing-feed explaining-away features
// using calibrated prior click probabilities of query & observer rows (NF = 66).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>

extern "C" {

static inline float logit_clip(double v) {
    if (v < 1e-5) v = 1e-5;
    if (v > 1.0 - 1e-5) v = 1.0 - 1e-5;
    return static_cast<float>(std::log(v / (1.0 - v)));
}

// Output columns (N_FEATS = 66):
//  0..55: exact v2 features
// 56: comp_p_past1h     (sum of o_prob in [qt - 1h, qt))
// 57: comp_p_past2h     (sum of o_prob in [qt - 2h, qt))
// 58: comp_p_to_a0      (sum of o_prob in [qt - 1h, t_a0) excluding self)
// 59: comp_p_to_a025    (sum of o_prob in [qt - 1h, t_a025) excluding self)
// 60: comp_p_to_fpos    (sum of o_prob in [qt - 1h, t_fpos) excluding self)
// 61: comp_p_0_2h       (sum of o_prob in (qt, qt + 2h])
// 62: comp_max_p_1h     (max single o_prob in [qt - 1h, qt + 1h] excluding self)
// 63: attr_share_a0     (q_prob / (q_prob + comp_p_to_a0 + 1e-4))
// 64: attr_share_a025   (q_prob / (q_prob + comp_p_to_a025 + 1e-4))
// 65: attr_share_fpos   (q_prob / (q_prob + comp_p_to_fpos + 1e-4))

void compute_counter_physics_v3(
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
    float* out,
    int n_threads
) {
    const int NF = 66;
    const float NANF = std::numeric_limits<float>::quiet_NaN();
    const float COLD = 1.0f / 62.0f;
    const float CAP = 61.0f / 62.0f;

    omp_set_num_threads(n_threads);

    #pragma omp parallel for schedule(static, 4096)
    for (int64_t i = 0; i < nq; ++i) {
        float* row = out + i * NF;
        for (int f = 0; f < NF; ++f) row[f] = NANF;

        int64_t g = q_grp[i];
        int64_t qt = q_ts[i];
        int64_t q_hr = qt / 3600;
        float qv = q_val[i];
        float qp = q_prob[i];
        float ql = logit_clip(qv);

        bool is_zero = (qv == 0.0f);
        bool is_cold = (std::fabs(qv - COLD) < 1e-6f);
        bool is_cap  = (std::fabs(qv - CAP) < 1e-6f);
        row[33] = is_zero ? 1.0f : 0.0f;
        row[34] = is_cold ? 1.0f : 0.0f;
        row[35] = is_cap  ? 1.0f : 0.0f;

        const int64_t* it_beg = std::lower_bound(o_grp, o_grp + no, g);
        int64_t beg = it_beg - o_grp;
        if (beg >= no || o_grp[beg] != g) {
            row[17] = row[18] = row[19] = row[20] = row[21] = row[22] = 0.0f;
            row[23] = row[24] = row[25] = row[26] = row[27] = 0.0f;
            row[39] = row[40] = row[54] = row[55] = 0.0f;
            row[56] = row[57] = row[61] = row[62] = 0.0f;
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
        row[21] = static_cast<float>(n_past);
        row[22] = static_cast<float>(n_tot);

        int n_pos_past = 0, n_neg_past = 0;
        double cp_past1h = 0.0, cp_past2h = 0.0;
        float cp_max1h = 0.0f;
        if (n_past > 0) {
            int64_t p1 = idx_ge - 1;
            row[28] = qv - o_val[p1];
            row[29] = static_cast<float>(qt - o_ts[p1]) / 3600.0f;
            row[32] = static_cast<float>(qt - o_ts[beg]) / 3600.0f;
            if (n_past >= 2) {
                int64_t p2 = idx_ge - 2;
                row[30] = qv - o_val[p2];
                row[31] = static_cast<float>(qt - o_ts[p2]) / 3600.0f;
            }
            for (int64_t k = beg; k < idx_ge; ++k) {
                if (k > beg) {
                    if (o_val[k] > o_val[k - 1]) ++n_pos_past;
                    else if (o_val[k] < o_val[k - 1]) ++n_neg_past;
                }
                int64_t dt_back = qt - o_ts[k];
                if (dt_back <= 7200) {
                    cp_past2h += static_cast<double>(o_prob[k]);
                    if (dt_back <= 3600) {
                        cp_past1h += static_cast<double>(o_prob[k]);
                        if (o_prob[k] > cp_max1h) cp_max1h = o_prob[k];
                    }
                }
            }
        }
        row[26] = static_cast<float>(n_pos_past);
        row[27] = static_cast<float>(n_neg_past);
        row[56] = static_cast<float>(cp_past1h);
        row[57] = static_cast<float>(cp_past2h);

        int c_0_05 = 0, c_05_2 = 0, c_2_6 = 0, c_6_24 = 0;
        int n_pos_lat = 0, n_neg_lat = 0, n_eq_lat = 0;
        bool found_chg = false, found_pos = false, found_neg = false;
        int n_same_before = 0;
        float last_same = (idx_gt < end) ? 0.0f : NANF;

        float max_up_03_3 = NANF, max_up_03_3_dt = NANF;
        float max_up_05_6 = NANF, max_up_05_6_dt = NANF;
        float max_up_015_1 = NANF, max_up_015_2 = NANF;
        float min_st_03_3 = NANF;
        float max_lo_3h = NANF;
        bool has_a025 = false, has_a05 = false, has_a2 = false, has_a3 = false, has_a6 = false;
        float v_a025 = NANF, dt_a025 = NANF, v_a05 = NANF, v_a2 = NANF, v_a3 = NANF, v_a6 = NANF;
        int64_t hr_a025 = 0;
        float v_le_05 = qv;
        bool cold_warm_3h = false, cold_warm_1h = false;
        bool has_05_4h = false, has_033_15h = false;
        float max_v_05_4h = -1.0f, max_v_033_15h = -1.0f;

        double running_fut_p = 0.0;
        double cp_0_2h = 0.0;

        if (idx_gt < end) {
            float d0 = o_val[idx_gt] - qv;
            row[36] = (d0 > 0.0f) ? 1.0f : ((d0 < 0.0f) ? -1.0f : 0.0f);
            row[49] = ((o_ts[idx_gt] / 3600) > q_hr) ? 1.0f : 0.0f;
            double cp_a0 = cp_past1h;
            row[58] = static_cast<float>(cp_a0);
            row[63] = static_cast<float>(qp / (qp + cp_a0 + 1e-4));
        }

        float prev_v = qv;
        int64_t prev_t = qt;
        for (int64_t k = idx_gt; k < end; ++k) {
            int64_t ot = o_ts[k];
            float ov = o_val[k];
            float op = o_prob[k];
            float dt = static_cast<float>(ot - qt) / 3600.0f;
            float d = ov - qv;
            float step = ov - prev_v;
            float step_dt = static_cast<float>(ot - prev_t) / 3600.0f;

            if (dt <= 2.0f) {
                cp_0_2h += static_cast<double>(op);
                if (dt <= 1.0f && op > cp_max1h) cp_max1h = op;
            }

            if (dt <= 0.5f) { ++c_0_05; v_le_05 = ov; }
            else if (dt <= 2.0f) ++c_05_2;
            else if (dt <= 6.0f) ++c_2_6;
            else if (dt <= 24.0f) ++c_6_24;

            if (step > 0.0f) ++n_pos_lat;
            else if (step < 0.0f) ++n_neg_lat;
            else ++n_eq_lat;

            if (!has_a025 && dt > 0.25f) {
                has_a025 = true; v_a025 = ov; dt_a025 = dt; hr_a025 = ot / 3600;
                double cp_a025 = cp_past1h + running_fut_p;
                row[59] = static_cast<float>(cp_a025);
                row[64] = static_cast<float>(qp / (qp + cp_a025 + 1e-4));
            }
            if (!has_a05 && dt > 0.5f) { has_a05 = true; v_a05 = ov; }
            if (!has_a2  && dt > 2.0f) { has_a2  = true; v_a2  = ov; }
            if (!has_a3  && dt > 3.0f) { has_a3  = true; v_a3  = ov; }
            if (!has_a6  && dt > 6.0f) { has_a6  = true; v_a6  = ov; }

            if (!found_chg) {
                if (d == 0.0f) {
                    ++n_same_before;
                    last_same = dt;
                } else {
                    found_chg = true;
                    row[0] = dt;
                    row[1] = d;
                }
            }
            if (!found_pos && d > 0.0f) {
                found_pos = true;
                row[2] = dt;
                row[3] = d;
                row[4] = step;
                row[5] = step_dt;
                row[51] = ((ot / 3600) > q_hr) ? 1.0f : 0.0f;
                double cp_fpos = cp_past1h + running_fut_p;
                row[60] = static_cast<float>(cp_fpos);
                row[65] = static_cast<float>(qp / (qp + cp_fpos + 1e-4));
            }
            if (!found_neg && d < 0.0f) {
                found_neg = true;
                row[6] = dt;
                row[7] = d;
            }

            if (dt > 0.1667f && dt <= 1.0f) {
                if (std::isnan(max_up_015_1) || step > max_up_015_1) max_up_015_1 = step;
            }
            if (dt > 0.1667f && dt <= 2.0f) {
                if (std::isnan(max_up_015_2) || step > max_up_015_2) max_up_015_2 = step;
            }
            if (dt > 0.1667f && dt <= 1.25f) {
                if (is_cold && ov > COLD + 1e-6f) cold_warm_1h = true;
            }
            if (dt > 0.3333f && dt <= 1.5f) {
                has_033_15h = true;
                if (ov > max_v_033_15h) max_v_033_15h = ov;
            }
            if (dt > 0.3f && dt <= 3.0f) {
                if (std::isnan(max_up_03_3) || step > max_up_03_3) {
                    max_up_03_3 = step;
                    max_up_03_3_dt = dt;
                }
                if (std::isnan(min_st_03_3) || step < min_st_03_3) min_st_03_3 = step;
                float lo = logit_clip(ov) - ql;
                if (std::isnan(max_lo_3h) || lo > max_lo_3h) max_lo_3h = lo;
                if (is_cold && ov > COLD + 1e-6f) cold_warm_3h = true;
            }
            if (dt > 0.5f && dt <= 6.0f) {
                if (std::isnan(max_up_05_6) || step > max_up_05_6) {
                    max_up_05_6 = step;
                    max_up_05_6_dt = dt;
                }
            }
            if (dt > 0.5f && dt <= 4.0f) {
                has_05_4h = true;
                if (ov > max_v_05_4h) max_v_05_4h = ov;
            }

            running_fut_p += static_cast<double>(op);
            prev_v = ov;
            prev_t = ot;
        }

        row[8] = last_same;
        row[9] = (idx_gt < end) ? static_cast<float>(n_same_before) : NANF;
        row[10] = max_up_03_3;
        row[11] = max_up_03_3_dt;
        row[12] = max_up_05_6;
        row[13] = max_up_05_6_dt;
        row[14] = min_st_03_3;
        if (has_a3) row[15] = v_a3 - v_le_05;
        if (has_a6) row[16] = v_a6 - v_le_05;
        row[17] = static_cast<float>(c_0_05);
        row[18] = static_cast<float>(c_05_2);
        row[19] = static_cast<float>(c_2_6);
        row[20] = static_cast<float>(c_6_24);
        row[23] = static_cast<float>(n_pos_lat);
        row[24] = static_cast<float>(n_neg_lat);
        row[25] = static_cast<float>(n_eq_lat);
        if (has_a05) {
            float d05 = v_a05 - qv;
            row[37] = (d05 > 0.0f) ? 1.0f : ((d05 < 0.0f) ? -1.0f : 0.0f);
            row[41] = logit_clip(v_a05) - ql;
        }
        if (has_a2) {
            float d2 = v_a2 - qv;
            row[38] = (d2 > 0.0f) ? 1.0f : ((d2 < 0.0f) ? -1.0f : 0.0f);
            row[42] = logit_clip(v_a2) - ql;
        }
        row[39] = cold_warm_3h ? 1.0f : 0.0f;
        row[40] = (is_cold && has_05_4h && max_v_05_4h <= COLD + 1e-6f) ? 1.0f : 0.0f;
        row[43] = max_lo_3h;

        if (has_a025) {
            float d025 = v_a025 - qv;
            row[44] = d025;
            row[45] = v_a025;
            row[46] = dt_a025;
            row[47] = (d025 > 0.0f) ? 1.0f : ((d025 < 0.0f) ? -1.0f : 0.0f);
            row[48] = logit_clip(v_a025) - ql;
            row[50] = (hr_a025 > q_hr) ? 1.0f : 0.0f;
        }
        row[52] = max_up_015_1;
        row[53] = max_up_015_2;
        row[54] = cold_warm_1h ? 1.0f : 0.0f;
        row[55] = (is_cold && has_033_15h && max_v_033_15h <= COLD + 1e-6f) ? 1.0f : 0.0f;
        row[61] = static_cast<float>(cp_0_2h);
        row[62] = cp_max1h;
    }
}

}  // extern "C"
