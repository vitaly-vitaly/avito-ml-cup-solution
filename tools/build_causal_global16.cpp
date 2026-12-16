// Strictly Causal 3-Stage Global 16-Signal Engine (C++ OpenMP, zero-lock sharding!).
// Exact STAT_CUTOFFS stages matching st_*:
//   Stage 1: past = Sep 5..10 (ts < C0) -> score feeds on Sep 11..15 (C0 <= ts < C1)
//   Stage 2: past = Sep 5..15 (ts < C1) -> score feeds on Sep 16..19 (ts >= C1)
//   Stage 3: past = ALL train            -> score val & test
//
// Outputs 16 scale-invariant, zero-drift features per candidate row (stored as float16!):
//   0: ic_cos_hist      (cos(u, i_uhist_past))
//   1: ic_cos_imp       (cos(u, i_uimp_past))
//   2: ic_hist_m_imp_sh ((cos_hist - cos_imp) * conf_hi)
//   3: ic_within_cat_sh ((cos_hist - cos_cat) * conf_h)
//   4: ic_cos_htx       (cos(u, i_uhtx_past))
//   5: ic_co_hist       (cos(h_dec32, i_co_hist_past))
//   6: ic_co_diff_sh    ((cos_co_hist - cos_co_imp) * conf_hi)
//   7: ic_co_ce         (cos(ce, i_co_hist_past))
//   8: it_mf1           (past item mean f1)
//   9: it_f1_resid_sh   ((f1 - it_mf1) * conf_i)
//  10: it_f2_z          ((f2 - it_mf2) / (it_sdf2 + 0.05))
//  11: it_f5_resid      (f5 - it_mf5)
//  12: it_f5_mom_last   (f5 - it_last_f5)
//  13: it_rand_ctr30    ((rand_ip + 0.48) / (rand_ic + 30))
//  14: up_oldh_max1     (max cos to user's older past train history beyond current 256!)
//  15: up_oldh_exc      (max(up_oldh_max1 - cur_h_max1, 0))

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

static inline float dot128_f(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
}

// Unit-vector a dotted with UNNORMALIZED raw sum vector b (exact linear accumulation across stages!)
static inline float cos128_unit_raw(const float* unit_a, const float* raw_b) {
    float dot = 0.0f, ss = 0.0f;
    for (int d = 0; d < 128; ++d) {
        float bv = raw_b[d];
        dot += unit_a[d] * bv;
        ss += bv * bv;
    }
    return (ss > 1e-12f) ? (dot / std::sqrt(ss)) : 0.0f;
}

static inline void norm128_f_inplace(float* v) {
    float ss = 0.0f;
    for (int d = 0; d < 128; ++d) ss += v[d] * v[d];
    if (ss > 1e-12f) {
        float inv = 1.0f / std::sqrt(ss);
        for (int d = 0; d < 128; ++d) v[d] *= inv;
    } else {
        std::memset(v, 0, 128 * sizeof(float));
    }
}

// Accumulate past train impressions & histories for a subset of target items [0..nc-1] mapped by c_map!
void accum_past_stage(
    int64_t n_past_feeds,
    const int64_t* past_feeds,
    const int64_t* co_arr,
    const int64_t* ho_arr,
    const int64_t* ts_arr,
    const uint8_t* is_rand_f,
    const int8_t* user_emb,
    const int8_t* feed_hdec,
    const int32_t* iid_arr,
    const int8_t* y_arr,
    const float* f1_arr,
    const float* f2_arr,
    const float* f5_arr,
    const int32_t* hiid_arr,
    const int8_t* htype_arr,
    const int8_t* hcat_arr,
    int64_t max_i,
    const int32_t* c_map,
    int64_t nc,
    // Outputs (zero-initialized by caller; ts_last zero-init):
    float* u_imp,         // [nc, 128]
    float* u_hist,        // [nc, 128]
    float* u_htx,         // [nc, 128]
    float* co_imp,        // [nc, 128]
    float* co_hist,       // [nc, 128]
    float* cat_uhist,     // [64, 128]
    int32_t* c_imp,       // [nc]
    int32_t* c_hist,      // [nc]
    int32_t* c_htx,       // [nc]
    int32_t* c_co_imp,    // [nc]
    int32_t* c_co_hist,   // [nc]
    double* scal,         // [nc, 7]: sf1, sf2, sqf2, sf5, rand_ic, rand_ip, cnt_f5
    float* last_f5,       // [nc]
    int64_t* last_ts,     // [nc]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        float u_vec[128], h_vec[128];
        float loc_cat[64][128];
        std::memset(loc_cat, 0, sizeof(loc_cat));

        for (int64_t fi = 0; fi < n_past_feeds; ++fi) {
            int64_t f = past_feeds[fi];
            int64_t ca = co_arr[f], cb = co_arr[f + 1];
            int64_t ha = ho_arr[f], hb = ho_arr[f + 1];

            bool hit_c = false, hit_h = false;
            for (int64_t r = ca; r < cb; ++r) {
                int32_t ii = iid_arr[r];
                if (ii > 0 && ii < max_i) {
                    int32_t cl = c_map[ii];
                    if (cl >= 0 && (cl % nth) == tid) { hit_c = true; break; }
                }
            }
            for (int64_t r = ha; r < hb; ++r) {
                int32_t ii = hiid_arr[r];
                if (ii > 0 && ii < max_i) {
                    int32_t cl = c_map[ii];
                    if (cl >= 0 && (cl % nth) == tid) { hit_h = true; break; }
                }
            }
            bool do_cat = ((fi % nth) == tid) && ((fi & 7) == 0);
            if (!hit_c && !hit_h && !do_cat) continue;

            bool has_u = (norm128_i8(user_emb + f * 128, u_vec) > 1e-6f);
            bool has_h = (norm128_i8(feed_hdec + f * 128, h_vec) > 1e-6f);
            bool rf = (is_rand_f[f] != 0);
            int64_t tsf = ts_arr[f];

            if (hit_c) {
                for (int64_t r = ca; r < cb; ++r) {
                    int32_t ii = iid_arr[r];
                    if (ii <= 0 || ii >= max_i) continue;
                    int32_t cl = c_map[ii];
                    if (cl < 0 || (cl % nth) != tid) continue;
                    c_imp[cl] += 1;
                    if (has_u) {
                        float* p = u_imp + static_cast<int64_t>(cl) * 128;
                        for (int d = 0; d < 128; ++d) p[d] += u_vec[d];
                    }
                    if (has_h) {
                        float* p = co_imp + static_cast<int64_t>(cl) * 128;
                        for (int d = 0; d < 128; ++d) p[d] += h_vec[d];
                        c_co_imp[cl] += 1;
                    }
                    double* sc = scal + static_cast<int64_t>(cl) * 7;
                    float v1 = f1_arr[r], v2 = f2_arr[r], v5 = f5_arr[r];
                    sc[0] += v1;
                    sc[1] += v2;
                    sc[2] += static_cast<double>(v2) * v2;
                    if (v5 > 0.0f) {
                        sc[3] += v5;
                        sc[6] += 1.0;
                        if (tsf >= last_ts[cl]) {
                            last_ts[cl] = tsf;
                            last_f5[cl] = v5;
                        }
                    }
                    if (rf) {
                        sc[4] += 1.0;
                        if (y_arr[r] > 0) sc[5] += 1.0;
                    }
                }
            }

            if (hit_h || do_cat) {
                for (int64_t r = ha; r < hb; ++r) {
                    if (do_cat && has_u) {
                        int c = static_cast<int>(hcat_arr[r]);
                        if (c > 0 && c < 64) {
                            for (int d = 0; d < 128; ++d) loc_cat[c][d] += u_vec[d];
                        }
                    }
                    if (!hit_h) continue;
                    int32_t ii = hiid_arr[r];
                    if (ii <= 0 || ii >= max_i) continue;
                    int32_t cl = c_map[ii];
                    if (cl < 0 || (cl % nth) != tid) continue;
                    c_hist[cl] += 1;
                    int ht = static_cast<int>(htype_arr[r]);
                    if (has_u) {
                        float* p = u_hist + static_cast<int64_t>(cl) * 128;
                        for (int d = 0; d < 128; ++d) p[d] += u_vec[d];
                        if (ht > 1) {
                            float* pt = u_htx + static_cast<int64_t>(cl) * 128;
                            for (int d = 0; d < 128; ++d) pt[d] += u_vec[d];
                            c_htx[cl] += 1;
                        }
                    }
                    if (has_h) {
                        float w = (ht > 1) ? 2.0f : 1.0f;
                        float* p = co_hist + static_cast<int64_t>(cl) * 128;
                        for (int d = 0; d < 128; ++d) p[d] += w * h_vec[d];
                        c_co_hist[cl] += 1;
                    }
                }
            }
        }

        #pragma omp critical
        {
            for (int c = 0; c < 64; ++c) {
                for (int d = 0; d < 128; ++d) cat_uhist[c * 128 + d] += loc_cat[c][d];
            }
        }
    }

    // NOTE: Do NOT normalize centroids in-place here! Keep raw linear sums so multi-stage
    // accum_past_stage(train) + accum_past_stage(val_ft) + accum_past_stage(val_late) is exact!
}

// Score target feeds into out_g16 [total_rows, 16] (fills cols 0..13; cols 14..15 older-hist filled separately!)
void score_stage_g14(
    int64_t n_tgt_feeds,
    const int64_t* tgt_feeds,
    const int64_t* co_arr,
    const int8_t* user_emb,
    const int8_t* feed_hdec,
    const int32_t* iid_arr,
    const int8_t* cat_arr,
    const int32_t* eidx_arr,
    const float* f1_arr,
    const float* f2_arr,
    const float* f5_arr,
    const int8_t* emb_tbl,
    int64_t max_i,
    const int32_t* c_map,
    const float* u_imp,
    const float* u_hist,
    const float* u_htx,
    const float* co_imp,
    const float* co_hist,
    const float* cat_uhist,
    const int32_t* c_imp,
    const int32_t* c_hist,
    const int32_t* c_htx,
    const int32_t* c_co_imp,
    const int32_t* c_co_hist,
    const double* scal,
    const float* last_f5,
    float* out_g16,   // [total_split_rows, 16] float32 (we convert to float16 or write chunked!)
    int n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        float u_vec[128], h_vec[128], c_vec[128];

        #pragma omp for schedule(dynamic, 256)
        for (int64_t fi = 0; fi < n_tgt_feeds; ++fi) {
            int64_t f = tgt_feeds[fi];
            int64_t ca = co_arr[f], cb = co_arr[f + 1];
            bool has_u = (norm128_i8(user_emb + f * 128, u_vec) > 1e-6f);
            bool has_h = (norm128_i8(feed_hdec + f * 128, h_vec) > 1e-6f);

            // Precompute exact cos(u, cat_uhist[c]) on-the-fly from raw linear sums!
            float cat_dot[64];
            for (int c = 0; c < 64; ++c) cat_dot[c] = has_u ? cos128_unit_raw(u_vec, cat_uhist + c * 128) : 0.0f;

            for (int64_t r = ca; r < cb; ++r) {
                float* row = out_g16 + r * 16;
                int32_t ii = iid_arr[r];
                if (ii <= 0 || ii >= max_i) continue;
                int32_t cl = c_map[ii];
                if (cl < 0) continue;

                int32_t ci = c_imp[cl], ch = c_hist[cl], ctx = c_htx[cl];
                int32_t cci = c_co_imp[cl], cch = c_co_hist[cl];
                float conf_i = static_cast<float>(ci) / (static_cast<float>(ci) + 5.0f);
                float conf_h = static_cast<float>(ch) / (static_cast<float>(ch) + 5.0f);
                float conf_hi = std::min(conf_i, conf_h);
                float conf_co = std::min(
                    static_cast<float>(cci) / (static_cast<float>(cci) + 5.0f),
                    static_cast<float>(cch) / (static_cast<float>(cch) + 5.0f)
                );

                float cos_h = (ch > 0 && has_u) ? cos128_unit_raw(u_vec, u_hist + static_cast<int64_t>(cl) * 128) : 0.0f;
                float cos_i = (ci > 0 && has_u) ? cos128_unit_raw(u_vec, u_imp  + static_cast<int64_t>(cl) * 128) : 0.0f;
                float cos_tx = (ctx > 0 && has_u) ? cos128_unit_raw(u_vec, u_htx + static_cast<int64_t>(cl) * 128) : 0.0f;
                int cat_v = static_cast<int>(cat_arr[r]);
                float cos_cat = (cat_v > 0 && cat_v < 64) ? cat_dot[cat_v] : 0.0f;

                float co_h = (cch > 0 && has_h) ? cos128_unit_raw(h_vec, co_hist + static_cast<int64_t>(cl) * 128) : 0.0f;
                float co_i = (cci > 0 && has_h) ? cos128_unit_raw(h_vec, co_imp  + static_cast<int64_t>(cl) * 128) : 0.0f;
                float co_ce = 0.0f;
                int32_t ei = eidx_arr[r];
                if (cch > 0 && ei >= 0) {
                    norm128_i8(emb_tbl + static_cast<int64_t>(ei) * 128, c_vec);
                    co_ce = cos128_unit_raw(c_vec, co_hist + static_cast<int64_t>(cl) * 128);
                }

                const double* sc = scal + static_cast<int64_t>(cl) * 7;
                float mf1 = (ci > 0) ? static_cast<float>(sc[0] / ci) : 0.0f;
                float mf2 = (ci > 0) ? static_cast<float>(sc[1] / ci) : 0.0f;
                float sdf2 = (ci >= 2) ? static_cast<float>(std::sqrt(std::max(sc[2] / ci - (sc[1] / ci) * (sc[1] / ci), 1e-4))) : 0.1f;
                float mf5 = (sc[6] > 0.0) ? static_cast<float>(sc[3] / sc[6]) : 0.0f;
                float lf5 = last_f5[cl];
                float rctr = (sc[4] > 0.0) ? static_cast<float>((sc[5] + 0.48) / (sc[4] + 30.0)) : 0.0f;

                row[0]  = cos_h;
                row[1]  = cos_i;
                row[2]  = (ch > 0 && ci > 0 && has_u) ? (cos_h - cos_i) * conf_hi : 0.0f;
                row[3]  = (ch > 0 && has_u && cat_v > 0) ? (cos_h - cos_cat) * conf_h : 0.0f;
                row[4]  = cos_tx;
                row[5]  = co_h;
                row[6]  = (cch > 0 && cci > 0 && has_h) ? (co_h - co_i) * conf_co : 0.0f;
                row[7]  = co_ce;
                row[8]  = mf1;
                row[9]  = (ci > 0) ? (f1_arr[r] - mf1) * conf_i : 0.0f;
                row[10] = (ci >= 2) ? std::max(-6.0f, std::min(6.0f, (f2_arr[r] - mf2) / (sdf2 + 0.05f))) : 0.0f;
                row[11] = (sc[6] > 0.0 && f5_arr[r] > 0.0f) ? (f5_arr[r] - mf5) : 0.0f;
                row[12] = (lf5 > 0.0f && f5_arr[r] > 0.0f) ? (f5_arr[r] - lf5) : 0.0f;
                row[13] = rctr;
            }
        }
    }
}

// Fast C++ OpenMP computation of cols 14..15 (up_oldh_max1, up_oldh_exc = max(oldh_max1 - cur_h_max1, 0))!
// Given per-user sorted list of past older history embedding indices (CSR: u_ptr[u]..u_ptr[u+1], u_hiid, u_heidx)!
void score_stage_oldh(
    int64_t n_tgt_feeds,
    const int64_t* tgt_feeds,
    const int64_t* co_arr,
    const int64_t* ho_arr,
    const int32_t* uid_arr,
    const int32_t* eidx_arr,
    const int32_t* hiid_arr,
    const int32_t* heidx_arr,
    const int8_t* emb_tbl_tgt,
    const int8_t* emb_tbl_past,
    int64_t max_u,
    const int32_t* u_map,
    const int64_t* u_ptr,
    const int32_t* u_hiid,
    const int32_t* u_heidx,
    float* out_g16,
    int n_threads
) {
    omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        std::vector<float> cur_h, old_h, c_vec(128);
        std::vector<int32_t> cur_ids;

        #pragma omp for schedule(dynamic, 64)
        for (int64_t fi = 0; fi < n_tgt_feeds; ++fi) {
            int64_t f = tgt_feeds[fi];
            int32_t u = uid_arr[f];
            if (u <= 0 || u >= max_u) continue;
            int32_t ul = u_map[u];
            if (ul < 0) continue;
            int64_t oa = u_ptr[ul], ob = u_ptr[ul + 1];
            if (oa >= ob) continue;

            int64_t ha = ho_arr[f], hb = ho_arr[f + 1];
            int H = std::min<int>(static_cast<int>(hb - ha), 256);
            cur_ids.resize(H);
            for (int j = 0; j < H; ++j) cur_ids[j] = hiid_arr[ha + j];
            std::sort(cur_ids.begin(), cur_ids.end());

            // Gather older history embeddings absent from cur_ids (capped at 512 most recent!)
            old_h.clear();
            int n_old = 0;
            for (int64_t p = oa; p < ob && n_old < 512; ++p) {
                int32_t it = u_hiid[p];
                if (std::binary_search(cur_ids.begin(), cur_ids.end(), it)) continue;
                int32_t ei = u_heidx[p];
                if (ei < 0) continue;
                size_t off = old_h.size();
                old_h.resize(off + 128);
                norm128_i8(emb_tbl_past + static_cast<int64_t>(ei) * 128, old_h.data() + off);
                ++n_old;
            }
            if (n_old == 0) continue;

            // Also load current H embeddings for cur_h_max1!
            cur_h.clear();
            int n_cur = 0;
            for (int j = 0; j < H; ++j) {
                int32_t ei = heidx_arr[ha + j];
                if (ei < 0) continue;
                size_t off = cur_h.size();
                cur_h.resize(off + 128);
                norm128_i8(emb_tbl_tgt + static_cast<int64_t>(ei) * 128, cur_h.data() + off);
                ++n_cur;
            }

            int64_t ca = co_arr[f], cb = co_arr[f + 1];
            for (int64_t r = ca; r < cb; ++r) {
                int32_t ei = eidx_arr[r];
                if (ei < 0) continue;
                norm128_i8(emb_tbl_tgt + static_cast<int64_t>(ei) * 128, c_vec.data());
                float max_old = -1.0f;
                for (int k = 0; k < n_old; ++k) {
                    float s = dot128_f(c_vec.data(), old_h.data() + static_cast<size_t>(k) * 128);
                    if (s > max_old) max_old = s;
                }
                float max_cur = -1.0f;
                for (int k = 0; k < n_cur; ++k) {
                    float s = dot128_f(c_vec.data(), cur_h.data() + static_cast<size_t>(k) * 128);
                    if (s > max_cur) max_cur = s;
                }
                float* row = out_g16 + r * 16;
                row[14] = max_old;
                row[15] = (n_cur > 0) ? std::max(0.0f, max_old - max_cur) : std::max(0.0f, max_old);
            }
        }
    }
}

}  // extern "C"
