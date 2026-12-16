// Fast OpenMP C++ extractor for exact f5 counter-trajectory physics features.
// Given query rows (q_grp, q_ts, q_val) and sorted observer rows (o_grp, o_ts, o_val),
// computes exact timing, first-change, attribution-window step jumps, boundary transitions,
// and local observation density features in <1 second for 13M+ rows.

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

static inline float qslope_val(double v) {
    // 1/62 and 61/62 are exact boundaries; interior is uniform 60-quantile
    return static_cast<float>(v);
}

// Output columns (N_FEATS = 44):
//  0: first_chg_dt       (hours to first strictly later obs with ov != qv)
//  1: first_chg_d        (ov - qv at first change)
//  2: first_pos_dt       (hours to first strictly later obs with ov > qv)
//  3: first_pos_d        (ov - qv at first positive change)
//  4: first_pos_step     (ov[k] - prev_val at first positive change)
//  5: first_pos_step_dt  (hours between prev_obs and first positive obs)
//  6: first_neg_dt       (hours to first strictly later obs with ov < qv)
//  7: first_neg_d        (ov - qv at first negative change)
//  8: last_same_dt       (hours of latest strictly later obs before any change where ov == qv; 0 if immediate change; NaN if no later obs)
//  9: n_same_before_chg  (count of strictly later obs with ov == qv before first change)
// 10: max_step_up_03_3h  (max single-step positive jump ov[k] - prev_v for ot[k] in (qt+0.3h, qt+3h])
// 11: max_step_up_03_3h_dt (hours ot[k]-qt of that jump)
// 12: max_step_up_05_6h  (max single-step positive jump for ot[k] in (qt+0.5h, qt+6h])
// 13: max_step_up_05_6h_dt
// 14: min_step_03_3h     (min single-step delta for ot[k] in (qt+0.3h, qt+3h])
// 15: net_d_05_to_3h     (first obs >= qt+3h minus last obs <= qt+0.5h [or qv])
// 16: net_d_05_to_6h     (first obs >= qt+6h minus last obs <= qt+0.5h [or qv])
// 17: n_obs_0_05h        (count of strictly later obs in (0, 0.5h])
// 18: n_obs_05_2h        (count in (0.5h, 2h])
// 19: n_obs_2_6h         (count in (2h, 6h])
// 20: n_obs_6_24h        (count in (6h, 24h])
// 21: n_obs_past         (count of strictly earlier obs in same window)
// 22: n_obs_total        (total obs of item in same window)
// 23: n_pos_steps_later  (count of upward consecutive steps after qt)
// 24: n_neg_steps_later  (count of downward consecutive steps after qt)
// 25: n_eq_steps_later   (count of zero consecutive steps after qt)
// 26: n_pos_steps_past   (count of upward consecutive steps before qt)
// 27: n_neg_steps_past   (count of downward consecutive steps before qt)
// 28: past1_d            (qv - ov[prev1])
// 29: past1_dt           ((qt - ot[prev1]) / 3600)
// 30: past2_d            (qv - ov[prev2])
// 31: past2_dt           ((qt - ot[prev2]) / 3600)
// 32: past_span_h        ((qt - ot[begin]) / 3600)
// 33: is_f5_zero         (qv == 0)
// 34: is_f5_cold         (|qv - 1/62| < 1e-6)
// 35: is_f5_cap          (|qv - 61/62| < 1e-6)
// 36: a0_sign            (-1, 0, +1, NaN)
// 37: a05_sign           (-1, 0, +1, NaN)
// 38: a2_sign            (-1, 0, +1, NaN)
// 39: cold_to_warm_3h    (is_f5_cold & any obs in (0.3h, 3h] > 1/62+1e-6)
// 40: cold_still_cold_3h (is_f5_cold & max obs in (0.5h, 4h] <= 1/62+1e-6)
// 41: a05_logodds        (logit(ov_05) - logit(qv))
// 42: a2_logodds         (logit(ov_2) - logit(qv))
// 43: max_logodds_3h     (max(logit(ov) - logit(qv)) in (0.3h, 3h])

void compute_counter_physics(
    int64_t nq,
    const int64_t* q_grp,
    const int64_t* q_ts,
    const float* q_val,
    int64_t no,
    const int64_t* o_grp,
    const int64_t* o_ts,
    const float* o_val,
    float* out,
    int n_threads
) {
    const int NF = 44;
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
        float qv = q_val[i];
        float ql = logit_clip(qv);

        bool is_zero = (qv == 0.0f);
        bool is_cold = (std::fabs(qv - COLD) < 1e-6f);
        bool is_cap  = (std::fabs(qv - CAP) < 1e-6f);
        row[33] = is_zero ? 1.0f : 0.0f;
        row[34] = is_cold ? 1.0f : 0.0f;
        row[35] = is_cap  ? 1.0f : 0.0f;

        // Binary search group range [beg, end) in o_grp
        const int64_t* it_beg = std::lower_bound(o_grp, o_grp + no, g);
        int64_t beg = it_beg - o_grp;
        if (beg >= no || o_grp[beg] != g) {
            row[17] = row[18] = row[19] = row[20] = row[21] = row[22] = 0.0f;
            row[23] = row[24] = row[25] = row[26] = row[27] = 0.0f;
            row[39] = row[40] = 0.0f;
            continue;
        }
        const int64_t* it_end = std::upper_bound(it_beg, o_grp + no, g);
        int64_t end = it_end - o_grp;

        // Find first strictly later (ot > qt) and first >= qt
        const int64_t* it_ge = std::lower_bound(o_ts + beg, o_ts + end, qt);
        const int64_t* it_gt = std::upper_bound(it_ge, o_ts + end, qt);
        int64_t idx_ge = it_ge - o_ts;
        int64_t idx_gt = it_gt - o_ts;

        int64_t n_past = idx_ge - beg;
        int64_t n_tot = end - beg;
        row[21] = static_cast<float>(n_past);
        row[22] = static_cast<float>(n_tot);

        // Past observations
        int n_pos_past = 0, n_neg_past = 0;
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
            for (int64_t k = beg + 1; k < idx_ge; ++k) {
                if (o_val[k] > o_val[k - 1]) ++n_pos_past;
                else if (o_val[k] < o_val[k - 1]) ++n_neg_past;
            }
        }
        row[26] = static_cast<float>(n_pos_past);
        row[27] = static_cast<float>(n_neg_past);

        // Future observations
        int c_0_05 = 0, c_05_2 = 0, c_2_6 = 0, c_6_24 = 0;
        int n_pos_lat = 0, n_neg_lat = 0, n_eq_lat = 0;
        bool found_chg = false, found_pos = false, found_neg = false;
        int n_same_before = 0;
        float last_same = (idx_gt < end) ? 0.0f : NANF;

        float max_up_03_3 = NANF, max_up_03_3_dt = NANF;
        float max_up_05_6 = NANF, max_up_05_6_dt = NANF;
        float min_st_03_3 = NANF;
        float max_lo_3h = NANF;
        bool has_a05 = false, has_a2 = false, has_a3 = false, has_a6 = false;
        float v_a05 = NANF, v_a2 = NANF, v_a3 = NANF, v_a6 = NANF;
        float v_le_05 = qv;
        bool cold_warm_3h = false;
        bool has_05_4h = false;
        float max_v_05_4h = -1.0f;

        if (idx_gt < end) {
            float d0 = o_val[idx_gt] - qv;
            row[36] = (d0 > 0.0f) ? 1.0f : ((d0 < 0.0f) ? -1.0f : 0.0f);
        }

        float prev_v = qv;
        int64_t prev_t = qt;
        for (int64_t k = idx_gt; k < end; ++k) {
            int64_t ot = o_ts[k];
            float ov = o_val[k];
            float dt = static_cast<float>(ot - qt) / 3600.0f;
            float d = ov - qv;
            float step = ov - prev_v;
            float step_dt = static_cast<float>(ot - prev_t) / 3600.0f;

            if (dt <= 0.5f) { ++c_0_05; v_le_05 = ov; }
            else if (dt <= 2.0f) ++c_05_2;
            else if (dt <= 6.0f) ++c_2_6;
            else if (dt <= 24.0f) ++c_6_24;

            if (step > 0.0f) ++n_pos_lat;
            else if (step < 0.0f) ++n_neg_lat;
            else ++n_eq_lat;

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
            }
            if (!found_neg && d < 0.0f) {
                found_neg = true;
                row[6] = dt;
                row[7] = d;
            }

            if (dt > 0.3f && dt <= 3.0f) {
                if (std::isnan(max_up_03_3) || step > max_up_03_3) {
                    max_up_03_3 = step;
                    max_up_03_3_dt = dt;
                }
                if (std::isnan(min_st_03_3) || step < min_st_03_3) {
                    min_st_03_3 = step;
                }
                float lo = logit_clip(ov) - ql;
                if (std::isnan(max_lo_3h) || lo > max_lo_3h) {
                    max_lo_3h = lo;
                }
                if (is_cold && ov > COLD + 1e-6f) {
                    cold_warm_3h = true;
                }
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
    }
}

}  // extern "C"
