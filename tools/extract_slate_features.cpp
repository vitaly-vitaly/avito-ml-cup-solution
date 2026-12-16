// Blazing-fast C++ OpenMP 170-feature Slate Feature Extractor for Standalone 220k-Feed GBDT & DeepSlateNet.
// Zero leakage, 100% drift-free (exact sdays & pq_win rate normalization), identical on train, val, and test!
// Also outputs [n_feeds, 3, 128] int8 pooled user history vectors (h_dec90, h_dec97, h_tx) for DeepSlateNet!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <omp.h>

extern "C" {

static inline float to_phi(float f5, const float* phi_knots) {
    if (f5 <= 0.0f) return -1.0f;
    float xf = f5 * 62.0f;
    if (xf < 0.0f) xf = 0.0f;
    if (xf > 62.0f) xf = 62.0f;
    int k = static_cast<int>(xf);
    if (k >= 62) k = 61;
    return phi_knots[k] + (xf - static_cast<float>(k)) * (phi_knots[k + 1] - phi_knots[k]);
}

static inline float dot128(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
}

static inline float normalize128(const int8_t* src, float* dst) {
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

static inline void quantize128(const float* src, int8_t* dst) {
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

void extract_slate_features(
    int64_t n_feeds,
    const int64_t* feeds,        // feed indices into split arrays
    const int32_t* m_arr,        // length total_feeds
    const int32_t* h_arr,        // length total_feeds
    const int64_t* co_arr,       // length total_feeds+1
    const int64_t* ho_arr,       // length total_feeds+1
    const int64_t* out_co,       // length n_feeds+1 (output row offset per selected feed)
    const int8_t* user_emb,      // [total_feeds, 128]
    const float* sdays_arr,      // [total_feeds]
    const float* pq_win_arr,     // [total_feeds]
    const float* f1_arr,
    const float* f2_arr,
    const float* f3_arr,
    const float* f4_arr,
    const float* f5_arr,
    const int8_t* cat_arr,
    const int32_t* eidx_arr,
    const float* st_ic_arr,
    const float* st_ip_arr,
    const float* st_ucc_arr,
    const float* st_ucp_arr,
    const float* pq_u_arr,
    const float* pq_t1_arr,
    const float* pq_tx_arr,
    const int32_t* heidx_arr,
    const int8_t* hcat_arr,
    const int8_t* htype_arr,
    const int8_t* hsrc_arr,
    const int8_t* emb_tbl,       // [N_emb, 128]
    const float* phi_knots,      // [63]
    float* out,                  // [total_out_rows, 170]
    int8_t* out_hvecs,           // [n_feeds, 3, 128] or nullptr
    int n_threads
) {
    const int NF = 170;
    const float COLD = 1.0f / 62.0f;
    const float CAP  = 61.0f / 62.0f;

    omp_set_num_threads(n_threads);

    #pragma omp parallel
    {
        std::vector<float> ce_buf, he_buf, ce_norm, sim_ch, sim_cc;
        std::vector<float> f1, f2, f3, f4, f5, ucos, hmax1, hatt_lse, httx_v, pqu_raw, pqu_r;
        std::vector<int> cat;
        std::vector<uint8_t> cmiss, hmiss;
        std::vector<float> h_mean_all(128), h_mean_r8(128), h_mean_r32(128), h_dec90(128), h_dec97(128);
        std::vector<float> h_tx(128), h_src1(128), u_vec(128), u_orth(128), cat_hcent(128);
        std::vector<float> att_w;

        #pragma omp for schedule(dynamic, 32)
        for (int64_t fi = 0; fi < n_feeds; ++fi) {
            int64_t f = feeds[fi];
            int M = m_arr[f];
            int H = std::min<int>(h_arr[f], 256);
            int64_t ca = co_arr[f];
            int64_t ha = ho_arr[f];
            int64_t oa = out_co[fi];
            float days = std::max(sdays_arr[f], 1.0f) / 5.0f;
            float qwin = std::max(pq_win_arr[f], 1.0f);

            ce_buf.resize(static_cast<size_t>(M) * 128);
            he_buf.resize(static_cast<size_t>(std::max(H, 1)) * 128);
            ce_norm.resize(M);
            cmiss.resize(M);
            hmiss.resize(std::max(H, 1));
            att_w.resize(std::max(H, 1));
            f1.resize(M); f2.resize(M); f3.resize(M); f4.resize(M); f5.resize(M);
            ucos.resize(M); hmax1.resize(M); hatt_lse.resize(M); httx_v.resize(M);
            pqu_raw.resize(M); pqu_r.resize(M);
            cat.resize(M);

            normalize128(user_emb + f * 128, u_vec.data());

            // Load candidates
            float pqu_sum = 0.0f;
            for (int i = 0; i < M; ++i) {
                int64_t r = ca + i;
                f1[i] = f1_arr[r];
                f2[i] = f2_arr[r];
                f3[i] = f3_arr[r];
                f4[i] = f4_arr[r];
                f5[i] = f5_arr[r];
                cat[i] = static_cast<int>(cat_arr[r]);
                float pu = std::expm1(pq_u_arr[r]);
                pqu_raw[i] = pu;
                pqu_r[i] = std::log1p(pu / qwin);
                pqu_sum += pu;

                int32_t ei = eidx_arr[r];
                if (ei >= 0) {
                    cmiss[i] = 0;
                    ce_norm[i] = normalize128(emb_tbl + static_cast<int64_t>(ei) * 128, ce_buf.data() + static_cast<size_t>(i) * 128);
                    ucos[i] = dot128(ce_buf.data() + static_cast<size_t>(i) * 128, u_vec.data());
                } else {
                    cmiss[i] = 1;
                    ce_norm[i] = 0.0f;
                    std::memset(ce_buf.data() + static_cast<size_t>(i) * 128, 0, 128 * sizeof(float));
                    ucos[i] = 0.0f;
                }
            }

            // Load history & build pooled history centroids
            std::fill(h_mean_all.begin(), h_mean_all.end(), 0.0f);
            std::fill(h_mean_r8.begin(),  h_mean_r8.end(),  0.0f);
            std::fill(h_mean_r32.begin(), h_mean_r32.end(), 0.0f);
            std::fill(h_dec90.begin(),    h_dec90.end(),    0.0f);
            std::fill(h_dec97.begin(),    h_dec97.end(),    0.0f);
            std::fill(h_tx.begin(),       h_tx.end(),       0.0f);
            std::fill(h_src1.begin(),     h_src1.end(),     0.0f);
            float w90 = 1.0f, w97 = 1.0f;
            for (int j = 0; j < H; ++j) {
                int32_t ei = heidx_arr[ha + j];
                int ht = static_cast<int>(htype_arr[ha + j]);
                int hs = static_cast<int>(hsrc_arr[ha + j]);
                float* hp = he_buf.data() + static_cast<size_t>(j) * 128;
                if (ei >= 0) {
                    hmiss[j] = 0;
                    normalize128(emb_tbl + static_cast<int64_t>(ei) * 128, hp);
                    for (int d = 0; d < 128; ++d) {
                        float v = hp[d];
                        h_mean_all[d] += v;
                        if (j < 8)  h_mean_r8[d]  += v;
                        if (j < 32) h_mean_r32[d] += v;
                        h_dec90[d] += w90 * v;
                        h_dec97[d] += w97 * v;
                        if (ht > 1)  h_tx[d]   += w97 * v;
                        if (hs == 1) h_src1[d] += w97 * v;
                    }
                } else {
                    hmiss[j] = 1;
                    std::memset(hp, 0, 128 * sizeof(float));
                }
                w90 *= 0.90f;
                w97 *= 0.97f;
            }
            auto norm_vec = [](std::vector<float>& v) {
                float ss = 0.0f;
                for (int d = 0; d < 128; ++d) ss += v[d] * v[d];
                float inv = (ss > 1e-12f) ? (1.0f / std::sqrt(ss)) : 0.0f;
                for (int d = 0; d < 128; ++d) v[d] *= inv;
            };
            norm_vec(h_mean_all);
            norm_vec(h_mean_r8);
            norm_vec(h_mean_r32);
            norm_vec(h_dec90);
            norm_vec(h_dec97);
            norm_vec(h_tx);
            norm_vec(h_src1);
            float cuh = dot128(u_vec.data(), h_dec97.data());
            for (int d = 0; d < 128; ++d) u_orth[d] = u_vec[d] - cuh * h_dec97[d];
            norm_vec(u_orth);

            if (out_hvecs != nullptr) {
                int8_t* hv = out_hvecs + fi * 3 * 128;
                quantize128(h_dec90.data(), hv);
                quantize128(h_dec97.data(), hv + 128);
                quantize128(h_tx.data(),    hv + 256);
            }

            // Compute sim_ch [M, H]
            sim_ch.resize(static_cast<size_t>(M) * std::max(H, 1));
            for (int i = 0; i < M; ++i) {
                const float* ci = ce_buf.data() + static_cast<size_t>(i) * 128;
                float* row_s = sim_ch.data() + static_cast<size_t>(i) * std::max(H, 1);
                if (cmiss[i] || H == 0) {
                    for (int j = 0; j < H; ++j) row_s[j] = -2.0f;
                    continue;
                }
                for (int j = 0; j < H; ++j) {
                    row_s[j] = hmiss[j] ? -2.0f : dot128(ci, he_buf.data() + static_cast<size_t>(j) * 128);
                }
            }

            // Compute sim_cc [M, M]
            sim_cc.resize(static_cast<size_t>(M) * M);
            for (int i = 0; i < M; ++i) {
                sim_cc[static_cast<size_t>(i) * M + i] = -2.0f;
                for (int j = i + 1; j < M; ++j) {
                    float s = (cmiss[i] || cmiss[j]) ? -2.0f : dot128(ce_buf.data() + static_cast<size_t>(i) * 128, ce_buf.data() + static_cast<size_t>(j) * 128);
                    sim_cc[static_cast<size_t>(i) * M + j] = s;
                    sim_cc[static_cast<size_t>(j) * M + i] = s;
                }
            }

            float log_m = std::log(static_cast<float>(std::max(M, 1)));
            float log_h = std::log1p(static_cast<float>(H));
            float inv_H = 1.0f / static_cast<float>(std::max(H, 1));

            for (int i = 0; i < M; ++i) {
                float* row = out + (oa + i) * NF;
                int64_t r = ca + i;
                const float* ci = ce_buf.data() + static_cast<size_t>(i) * 128;
                const float* rs = sim_ch.data() + static_cast<size_t>(i) * std::max(H, 1);
                int ci_cat = cat[i];

                // Same-category history centroid dot
                float cos_hcat = 0.0f;
                if (!cmiss[i] && ci_cat > 0 && H > 0) {
                    std::fill(cat_hcent.begin(), cat_hcent.end(), 0.0f);
                    float cw = 1.0f;
                    bool any_c = false;
                    for (int j = 0; j < H; ++j) {
                        if (!hmiss[j] && static_cast<int>(hcat_arr[ha + j]) == ci_cat) {
                            any_c = true;
                            const float* hp = he_buf.data() + static_cast<size_t>(j) * 128;
                            for (int d = 0; d < 128; ++d) cat_hcent[d] += cw * hp[d];
                        }
                        cw *= 0.95f;
                    }
                    if (any_c) {
                        norm_vec(cat_hcent);
                        cos_hcat = dot128(ci, cat_hcent.data());
                    }
                }

                // Group A (0..13)
                int idx = 0;
                row[idx++] = f1[i];
                row[idx++] = f2[i];
                row[idx++] = f3[i];
                row[idx++] = f4[i];
                row[idx++] = f5[i];
                row[idx++] = to_phi(f5[i], phi_knots);
                row[idx++] = (f5[i] == 0.0f) ? 1.0f : 0.0f;
                row[idx++] = (std::fabs(f5[i] - COLD) < 1e-6f) ? 1.0f : 0.0f;
                row[idx++] = (std::fabs(f5[i] - CAP)  < 1e-6f) ? 1.0f : 0.0f;
                row[idx++] = (f2[i] == 0.0f) ? 1.0f : 0.0f;
                row[idx++] = log_m;
                row[idx++] = log_h;
                row[idx++] = static_cast<float>(cmiss[i]);
                row[idx++] = ce_norm[i] / 256.0f;

                // Group B (14..26)
                row[idx++] = ucos[i];
                row[idx++] = ucos[i] * f1[i];
                row[idx++] = ucos[i] * f3[i];
                row[idx++] = ucos[i] * f5[i];
                row[idx++] = cmiss[i] ? 0.0f : dot128(ci, h_mean_all.data());
                row[idx++] = cmiss[i] ? 0.0f : dot128(ci, h_mean_r8.data());
                row[idx++] = cmiss[i] ? 0.0f : dot128(ci, h_mean_r32.data());
                row[idx++] = cmiss[i] ? 0.0f : dot128(ci, h_dec90.data());
                row[idx++] = cmiss[i] ? 0.0f : dot128(ci, h_dec97.data());
                row[idx++] = cmiss[i] ? 0.0f : dot128(ci, u_orth.data());
                row[idx++] = cmiss[i] ? 0.0f : dot128(ci, h_tx.data());
                row[idx++] = cmiss[i] ? 0.0f : dot128(ci, h_src1.data());
                row[idx++] = cos_hcat;
                // idx == 27

                // Group C (27..84): 58 history interaction + Softmax-Attention Readout features!
                float top10[10];
                for (int t = 0; t < 10; ++t) top10[t] = -1.0f;
                float sum_s = 0.0f, sum_s2 = 0.0f;
                int cnt_s = 0;
                float m4 = -1.0f, m8 = -1.0f, m16 = -1.0f, m32 = -1.0f, m64 = -1.0f, m128 = -1.0f;
                float s4 = 0.0f, s16 = 0.0f, s64 = 0.0f;
                int c4 = 0, c16 = 0, c64 = 0;
                int best_pos = H;
                float best_sim = -1.5f;
                int f06 = H, f075 = H;
                int cnt05 = 0, cnt07 = 0, cnt085 = 0;
                float wsum06 = 0.0f;
                float ht_max[11];
                for (int t = 0; t < 11; ++t) ht_max[t] = -1.0f;
                float ht_tx_max = -1.0f;
                int ht_tx_cnt06 = 0;

                int hc_cnt = 0, hc_first = H, hc_tx = 0, hc_src1 = 0, hc_last3 = 0;
                float hc_rec90 = 0.0f, hc_rec97 = 0.0f;
                float hc_top3[3] = {-1.0f, -1.0f, -1.0f};
                float d90 = 1.0f, d95 = 1.0f, d97 = 1.0f;

                for (int j = 0; j < H; ++j) {
                    float s = rs[j];
                    int hc = static_cast<int>(hcat_arr[ha + j]);
                    int ht = static_cast<int>(htype_arr[ha + j]);
                    int hs = static_cast<int>(hsrc_arr[ha + j]);
                    bool sc = (ci_cat > 0 && hc == ci_cat);

                    if (sc) {
                        ++hc_cnt;
                        if (hc_first == H) hc_first = j;
                        hc_rec90 += d90;
                        hc_rec97 += d97;
                        if (ht > 1) ++hc_tx;
                        if (hs == 1) ++hc_src1;
                        if (j < 3) ++hc_last3;
                    }

                    if (s > -1.5f) {
                        sum_s += s;
                        sum_s2 += s * s;
                        ++cnt_s;
                        if (s > best_sim) { best_sim = s; best_pos = j; }
                        if (s > top10[9]) {
                            int p = 9;
                            while (p > 0 && s > top10[p - 1]) { top10[p] = top10[p - 1]; --p; }
                            top10[p] = s;
                        }
                        if (j < 4)   { if (s > m4) m4 = s; s4 += s; ++c4; }
                        if (j < 8)   { if (s > m8) m8 = s; }
                        if (j < 16)  { if (s > m16) m16 = s; s16 += s; ++c16; }
                        if (j < 32)  { if (s > m32) m32 = s; }
                        if (j < 64)  { if (s > m64) m64 = s; s64 += s; ++c64; }
                        if (j < 128) { if (s > m128) m128 = s; }
                        if (s > 0.50f) ++cnt05;
                        if (s > 0.60f) { if (f06 == H) f06 = j; wsum06 += d95; }
                        if (s > 0.70f) ++cnt07;
                        if (s > 0.75f && f075 == H) f075 = j;
                        if (s > 0.85f) ++cnt085;
                        if (ht >= 0 && ht < 11 && s > ht_max[ht]) ht_max[ht] = s;
                        if (ht > 1) {
                            if (s > ht_tx_max) ht_tx_max = s;
                            if (s > 0.60f) ++ht_tx_cnt06;
                        }
                        if (sc && s > hc_top3[2]) {
                            int p = 2;
                            while (p > 0 && s > hc_top3[p - 1]) { hc_top3[p] = hc_top3[p - 1]; --p; }
                            hc_top3[p] = s;
                        }
                    }
                    d90 *= 0.90f;
                    d95 *= 0.95f;
                    d97 *= 0.97f;
                }

                // Exact Softmax-Attention over H=256 history (beta=8.0)
                float h_att_lse = -1.0f, h_att_logpos = std::log1p(static_cast<float>(H));
                float h_att_tx = 0.0f, h_att_t1 = 0.0f, h_att_sc = 0.0f, h_att_ent = 0.0f;
                if (cnt_s > 0 && best_sim > -1.5f) {
                    float zsum = 0.0f;
                    for (int j = 0; j < H; ++j) {
                        if (rs[j] > -1.5f) {
                            float w = std::exp(8.0f * (rs[j] - best_sim));
                            att_w[j] = w;
                            zsum += w;
                        } else {
                            att_w[j] = 0.0f;
                        }
                    }
                    float inv_z = 1.0f / std::max(zsum, 1e-12f);
                    h_att_lse = best_sim + std::log(std::max(zsum, 1e-12f)) * 0.125f;
                    float lp = 0.0f, tx_p = 0.0f, t1_p = 0.0f, sc_p = 0.0f, ent = 0.0f;
                    for (int j = 0; j < H; ++j) {
                        float p = att_w[j] * inv_z;
                        if (p > 1e-7f) {
                            lp += p * std::log1p(static_cast<float>(j));
                            int ht = static_cast<int>(htype_arr[ha + j]);
                            if (ht > 1) tx_p += p;
                            else if (ht == 1) t1_p += p;
                            if (ci_cat > 0 && static_cast<int>(hcat_arr[ha + j]) == ci_cat) sc_p += p;
                            ent -= p * std::log(p);
                        }
                    }
                    h_att_logpos = lp;
                    h_att_tx = tx_p;
                    h_att_t1 = t1_p;
                    h_att_sc = sc_p;
                    h_att_ent = ent;
                }

                float h_mean = (cnt_s > 0) ? (sum_s / cnt_s) : -1.0f;
                float h_std  = (cnt_s > 1) ? std::sqrt(std::max(0.0f, sum_s2 / cnt_s - h_mean * h_mean)) : 0.0f;
                hmax1[i] = top10[0];
                hatt_lse[i] = h_att_lse;
                httx_v[i] = ht_tx_max;

                row[idx++] = top10[0];
                row[idx++] = top10[1];
                row[idx++] = top10[2];
                row[idx++] = (top10[0]+top10[1]+top10[2]+top10[3]+top10[4]) * 0.2f;
                row[idx++] = (top10[0]+top10[1]+top10[2]+top10[3]+top10[4]+top10[5]+top10[6]+top10[7]+top10[8]+top10[9]) * 0.1f;
                row[idx++] = h_mean;
                row[idx++] = h_std;
                row[idx++] = m4;
                row[idx++] = m8;
                row[idx++] = m16;
                row[idx++] = m32;
                row[idx++] = m64;
                row[idx++] = m128;
                row[idx++] = (c4  > 0) ? (s4  / c4)  : -1.0f;
                row[idx++] = (c16 > 0) ? (s16 / c16) : -1.0f;
                row[idx++] = (c64 > 0) ? (s64 / c64) : -1.0f;
                row[idx++] = (H > 0 && rs[0] > -1.5f) ? rs[0] : -1.0f;
                row[idx++] = (H > 1 && rs[1] > -1.5f) ? rs[1] : -1.0f;
                row[idx++] = (H > 2 && rs[2] > -1.5f) ? rs[2] : -1.0f;
                row[idx++] = m4 - h_mean;
                row[idx++] = m16 - h_mean;
                row[idx++] = static_cast<float>(best_pos) * inv_H;
                row[idx++] = std::log1p(static_cast<float>(best_pos));
                row[idx++] = std::log1p(static_cast<float>(f06));
                row[idx++] = std::log1p(static_cast<float>(f075));
                row[idx++] = std::log1p(static_cast<float>(cnt05));
                row[idx++] = std::log1p(static_cast<float>(cnt07));
                row[idx++] = std::log1p(static_cast<float>(cnt085));
                row[idx++] = wsum06;
                for (int t = 1; t <= 10; ++t) row[idx++] = ht_max[t];
                row[idx++] = ht_tx_max;
                row[idx++] = std::log1p(static_cast<float>(ht_tx_cnt06));
                row[idx++] = std::log1p(static_cast<float>(hc_cnt));
                row[idx++] = static_cast<float>(hc_cnt) * inv_H;
                row[idx++] = std::log1p(static_cast<float>(hc_first));
                row[idx++] = hc_rec90;
                row[idx++] = hc_rec97;
                row[idx++] = hc_top3[0];
                row[idx++] = (hc_top3[0] + hc_top3[1] + hc_top3[2]) / 3.0f;
                row[idx++] = std::log1p(static_cast<float>(hc_tx));
                row[idx++] = std::log1p(static_cast<float>(hc_src1));
                row[idx++] = static_cast<float>(hc_last3);
                row[idx++] = (H > 0 && ci_cat > 0 && static_cast<int>(hcat_arr[ha]) == ci_cat) ? 1.0f : 0.0f;
                row[idx++] = h_att_lse;
                row[idx++] = h_att_logpos;
                row[idx++] = h_att_tx;
                row[idx++] = h_att_t1;
                row[idx++] = h_att_sc;
                row[idx++] = h_att_ent;
                // idx == 85

                // Group D (85..100): 16 scale-invariant stats & pop features (rate per day!)
                float ic = std::expm1(st_ic_arr[r]);
                float ip = std::expm1(st_ip_arr[r]);
                float uc = std::expm1(st_ucc_arr[r]);
                float up = std::expm1(st_ucp_arr[r]);
                float pu = pqu_raw[i];
                float p1 = std::expm1(pq_t1_arr[r]);
                float px = std::expm1(pq_tx_arr[r]);
                row[idx++] = std::log1p(ic / days);
                row[idx++] = std::log1p(ip / days);
                row[idx++] = std::log1p(uc / days);
                row[idx++] = std::log1p(up / days);
                row[idx++] = (ip + 0.1f) / (ic + 5.0f);
                row[idx++] = (ip + 1.0f) / (ic + 50.0f);
                row[idx++] = (up + 0.1f) / (uc + 5.0f);
                row[idx++] = (up + 1.0f) / (uc + 50.0f);
                row[idx++] = (ic > 0.0f) ? 1.0f : 0.0f;
                row[idx++] = (uc > 0.0f) ? 1.0f : 0.0f;
                row[idx++] = pqu_r[i];
                row[idx++] = std::log1p(p1 / qwin);
                row[idx++] = std::log1p(px / qwin);
                row[idx++] = p1 / (pu + 5.0f);
                row[idx++] = px / (pu + 5.0f);
                row[idx++] = pu / (pqu_sum + 1.0f);
                // idx == 101
            }

            // Group E (101..117): Candidate-Candidate Embedding Graph & Softmax Feature Diffusion (17 cols)
            for (int i = 0; i < M; ++i) {
                float* row = out + (oa + i) * NF;
                const float* sc_row = sim_cc.data() + static_cast<size_t>(i) * M;
                float t3[3] = {-1.0f, -1.0f, -1.0f};
                float s_sum = 0.0f;
                int s_cnt = 0, c05 = 0, c07 = 0, c085 = 0;
                float sc_max = -1.0f, sc_sum = 0.0f, dc_max = -1.0f;
                int sc_cnt = 0;
                float max_s = -2.0f;
                for (int j = 0; j < M; ++j) {
                    if (j == i) continue;
                    float s = sc_row[j];
                    if (s > -1.5f) {
                        if (s > max_s) max_s = s;
                        s_sum += s; ++s_cnt;
                        if (s > 0.50f) ++c05;
                        if (s > 0.70f) ++c07;
                        if (s > 0.85f) ++c085;
                        if (s > t3[2]) {
                            int p = 2;
                            while (p > 0 && s > t3[p - 1]) { t3[p] = t3[p - 1]; --p; }
                            t3[p] = s;
                        }
                        if (cat[i] > 0 && cat[i] == cat[j]) {
                            if (s > sc_max) sc_max = s;
                            sc_sum += s; ++sc_cnt;
                        } else {
                            if (s > dc_max) dc_max = s;
                        }
                    }
                }
                float w_sum = 0.0f, df1 = 0.0f, df3 = 0.0f, df5 = 0.0f, ducos = 0.0f, dhmax = 0.0f, dpqu = 0.0f, dhatt = 0.0f;
                if (max_s > -1.5f) {
                    for (int j = 0; j < M; ++j) {
                        if (j == i) continue;
                        float s = sc_row[j];
                        if (s > -1.5f) {
                            float w = std::exp(8.0f * (s - max_s));
                            w_sum += w;
                            df1   += w * f1[j];
                            df3   += w * f3[j];
                            df5   += w * f5[j];
                            ducos += w * ucos[j];
                            dhmax += w * hmax1[j];
                            dpqu  += w * pqu_r[j];
                            dhatt += w * hatt_lse[j];
                        }
                    }
                }
                float inv_w = (w_sum > 1e-9f) ? (1.0f / w_sum) : 0.0f;
                int idx = 101;
                row[idx++] = t3[0];
                row[idx++] = t3[1];
                row[idx++] = t3[2];
                row[idx++] = (s_cnt > 0) ? (s_sum / s_cnt) : -1.0f;
                row[idx++] = std::log1p(static_cast<float>(c05));
                row[idx++] = std::log1p(static_cast<float>(c07));
                row[idx++] = std::log1p(static_cast<float>(c085));
                row[idx++] = sc_max;
                row[idx++] = (sc_cnt > 0) ? (sc_sum / sc_cnt) : -1.0f;
                row[idx++] = dc_max;
                row[idx++] = (w_sum > 0.0f) ? (f1[i] - df1 * inv_w) : 0.0f;
                row[idx++] = (w_sum > 0.0f) ? (f3[i] - df3 * inv_w) : 0.0f;
                row[idx++] = (w_sum > 0.0f) ? (f5[i] - df5 * inv_w) : 0.0f;
                row[idx++] = (w_sum > 0.0f) ? (ucos[i] - ducos * inv_w) : 0.0f;
                row[idx++] = (w_sum > 0.0f) ? (hmax1[i] - dhmax * inv_w) : 0.0f;
                row[idx++] = (w_sum > 0.0f) ? (pqu_r[i] - dpqu * inv_w) : 0.0f;
                row[idx++] = (w_sum > 0.0f) ? (hatt_lse[i] - dhatt * inv_w) : 0.0f;
                // idx == 118
            }

            // Group F (118..169): Within-feed, Category-Aggregated Slate Quality, within-cat/f2g geometry (52 cols)
            float inv_M = 1.0f / static_cast<float>(std::max(M, 1));
            float inv_Mm1 = 1.0f / static_cast<float>(std::max(M - 1, 1));
            const float* core8[8] = {f1.data(), f3.data(), f4.data(), f5.data(), ucos.data(), hmax1.data(), hatt_lse.data(), pqu_r.data()};
            float mean8[8], max8[8];
            for (int k = 0; k < 8; ++k) {
                float s = 0.0f, mx = -1e9f;
                for (int i = 0; i < M; ++i) { s += core8[k][i]; if (core8[k][i] > mx) mx = core8[k][i]; }
                mean8[k] = s * inv_M;
                max8[k] = mx;
            }
            uint64_t cat_bits = 0;
            for (int i = 0; i < M; ++i) if (cat[i] >= 0 && cat[i] < 64) cat_bits |= (1ULL << cat[i]);
            float n_cats_f = static_cast<float>(__builtin_popcountll(cat_bits));

            for (int i = 0; i < M; ++i) {
                float* row = out + (oa + i) * NF;
                int cat_cnt = 0, f2_cnt = 0, f1_cnt = 0;
                float c_sf1 = 0.0f, c_sf5 = 0.0f, c_sucos = 0.0f, c_sh1 = 0.0f, c_shatt = 0.0f;
                float c_xf1 = -1e9f, c_xf4 = -1e9f, c_xf5 = -1e9f, c_xucos = -1e9f, c_xh1 = -1e9f, c_xhatt = -1e9f, c_xhttx = -1e9f;
                float f2_mf1 = -1e9f, f2_mh1 = -1e9f;
                int rank_below[8] = {0, 0, 0, 0, 0, 0, 0, 0};

                for (int j = 0; j < M; ++j) {
                    for (int k = 0; k < 8; ++k) {
                        if (core8[k][j] < core8[k][i]) ++rank_below[k];
                    }
                    if (cat[j] == cat[i]) {
                        ++cat_cnt;
                        c_sf1   += f1[j];
                        c_sf5   += f5[j];
                        c_sucos += ucos[j];
                        c_sh1   += hmax1[j];
                        c_shatt += hatt_lse[j];
                        if (f1[j] > c_xf1)         c_xf1   = f1[j];
                        if (f4[j] > c_xf4)         c_xf4   = f4[j];
                        if (f5[j] > c_xf5)         c_xf5   = f5[j];
                        if (ucos[j] > c_xucos)     c_xucos = ucos[j];
                        if (hmax1[j] > c_xh1)      c_xh1   = hmax1[j];
                        if (hatt_lse[j] > c_xhatt) c_xhatt = hatt_lse[j];
                        if (httx_v[j] > c_xhttx)   c_xhttx = httx_v[j];
                    }
                    if (f2[j] == f2[i]) {
                        ++f2_cnt;
                        if (f1[j] > f2_mf1) f2_mf1 = f1[j];
                        if (hmax1[j] > f2_mh1) f2_mh1 = hmax1[j];
                    }
                    if (f1[j] == f1[i]) ++f1_cnt;
                }
                float inv_cc = 1.0f / static_cast<float>(std::max(cat_cnt, 1));
                float cat_mf1 = c_sf1 * inv_cc;
                float cat_mf5 = c_sf5 * inv_cc;
                float cat_mucos = c_sucos * inv_cc;
                float cat_mh1 = c_sh1 * inv_cc;
                float cat_mhatt = c_shatt * inv_cc;

                int idx = 118;
                row[idx++] = std::log1p(static_cast<float>(cat_cnt));
                row[idx++] = static_cast<float>(cat_cnt) * inv_M;
                row[idx++] = std::log1p(static_cast<float>(f2_cnt));
                row[idx++] = static_cast<float>(f2_cnt) * inv_M;
                row[idx++] = std::log1p(static_cast<float>(f1_cnt));
                row[idx++] = n_cats_f;
                for (int k = 0; k < 8; ++k) {
                    row[idx++] = core8[k][i] - mean8[k];
                    row[idx++] = core8[k][i] - max8[k];
                    row[idx++] = static_cast<float>(rank_below[k]) * inv_Mm1;
                }
                // Category-Aggregated Slate Quality (12 cols: 148..159)
                row[idx++] = cat_mf1;
                row[idx++] = c_xf1;
                row[idx++] = cat_mf5;
                row[idx++] = cat_mucos;
                row[idx++] = c_xucos;
                row[idx++] = cat_mh1;
                row[idx++] = c_xh1;
                row[idx++] = cat_mhatt;
                row[idx++] = c_xhatt;
                row[idx++] = c_xhttx;
                row[idx++] = c_xh1 - max8[5];       // cat max hmax1 vs feed max hmax1
                row[idx++] = cat_mucos - mean8[4];  // cat mean ucos vs feed mean ucos
                // Within-cat & within-f2g relative quality (9 cols: 160..168)
                row[idx++] = f1[i] - c_xf1;
                row[idx++] = f4[i] - c_xf4;
                row[idx++] = f5[i] - c_xf5;
                row[idx++] = ucos[i] - c_xucos;
                row[idx++] = hmax1[i] - c_xh1;
                row[idx++] = f1[i] - cat_mf1;
                row[idx++] = hmax1[i] - cat_mh1;
                row[idx++] = f1[i] - f2_mf1;
                row[idx++] = hmax1[i] - f2_mh1;
                // col 169: category_id!
                row[idx++] = static_cast<float>(cat[i]);
            }
        }
    }
}

}  // extern "C"
