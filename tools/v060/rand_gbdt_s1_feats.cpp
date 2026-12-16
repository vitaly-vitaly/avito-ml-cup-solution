// Ultra-fast OpenMP 32-core C++ Stage-1 Feature Extractor for Zero-Position-Bias Random Train Feeds (20M+ rows).
// Computes 42 pure-stationary within-feed, history-embedding, duplicate-cannibalization & category-competition features
// IDENTICALLY across train, val, and test (zero val labels, zero future leak!).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#include <omp.h>

extern "C" void extract_s1_gbdt_block(
    int64_t n_feeds,
    const int64_t* sel_fids,     // [n_feeds] feed indices into split arrays
    const int64_t* cand_off,     // [total_feeds+1]
    const int64_t* hist_off,     // [total_feeds+1]
    const int64_t* out_off,      // [n_feeds+1] row offsets in output buffer
    const int8_t*  cand_cat,
    const int32_t* cand_eidx,
    const int8_t*  hist_cat,
    const int32_t* hist_eidx,
    const int8_t*  hist_et,
    const int8_t*  hist_es,
    const int8_t*  user_emb,     // [total_feeds * 128]
    const int8_t*  item_emb,     // [n_emb * 128]
    const float*   f1,
    const float*   f2,
    const float*   f3,
    const float*   f4,
    const float*   f5,
    float*         out_feats,    // [total_out_rows * 42]
    int n_threads
) {
    constexpr int D = 128;
    constexpr int FOUT = 42;
    constexpr int MAX_H = 64;   // Most recent 64 history events (index 0 = NEWEST!)
    omp_set_num_threads(n_threads);

    #pragma omp parallel
    {
        std::vector<float> U(D);
        std::vector<float> Hvec(MAX_H * D);
        std::vector<uint8_t> Hok(MAX_H);
        std::vector<int32_t> Hcat(MAX_H);
        std::vector<int8_t> Het(MAX_H);
        std::vector<int8_t> Hes(MAX_H);
        std::vector<float> Cvec;
        std::vector<uint8_t> Cok;
        std::vector<float> cos_u;
        std::vector<float> fvals;
        std::vector<int> ord;

        #pragma omp for schedule(dynamic, 64)
        for (int64_t fi = 0; fi < n_feeds; ++fi) {
            int64_t f = sel_fids[fi];
            int64_t cs = cand_off[f], ce = cand_off[f + 1];
            int64_t hs = hist_off[f], he = hist_off[f + 1];
            int64_t os = out_off[fi];
            int M = (int)(ce - cs);
            int H_raw = (int)(he - hs);
            int H = std::min(H_raw, MAX_H);
            if (M <= 0) continue;

            // 1. User embedding unit vector
            const int8_t* u_ptr = user_emb + f * D;
            float un2 = 0.0f;
            for (int d = 0; d < D; ++d) { float v = (float)u_ptr[d]; U[d] = v; un2 += v * v; }
            float has_u = (un2 > 1e-4f) ? 1.0f : 0.0f;
            if (has_u > 0.5f) {
                float inv = 1.0f / std::sqrt(un2);
                for (int d = 0; d < D; ++d) U[d] *= inv;
            }

            // 2. History unit vectors & centroids (index 0 = NEWEST!)
            float h_rec5[D] = {0}, h_all[D] = {0}, h_et2[D] = {0};
            float w_r5 = 0.0f, w_all = 0.0f, w_et2 = 0.0f;
            int cat_h_cnt[64] = {0}, cat_h_et2[64] = {0}, cat_h_minpos[64];
            for (int c = 0; c < 64; ++c) cat_h_minpos[c] = 9999;

            int H_valid = 0;
            for (int k = 0; k < H; ++k) {
                int64_t p = hs + k;
                int32_t hc = hist_cat[p];
                int8_t et = hist_et[p];
                int8_t es = hist_es[p];
                Hcat[k] = hc; Het[k] = et; Hes[k] = es;
                if (hc >= 0 && hc < 64) {
                    cat_h_cnt[hc]++;
                    if (et >= 2) cat_h_et2[hc]++;
                    if (k < cat_h_minpos[hc]) cat_h_minpos[hc] = k;
                }
                int32_t ei = hist_eidx[p];
                if (ei >= 0) {
                    const int8_t* ep = item_emb + (int64_t)ei * D;
                    float n2 = 0.0f;
                    float* dst = &Hvec[k * D];
                    for (int d = 0; d < D; ++d) { float v = (float)ep[d]; dst[d] = v; n2 += v * v; }
                    if (n2 > 1e-4f) {
                        float inv = 1.0f / std::sqrt(n2);
                        for (int d = 0; d < D; ++d) dst[d] *= inv;
                        Hok[k] = 1;
                        H_valid++;
                        float wd = std::exp(-(float)k / 8.0f);
                        for (int d = 0; d < D; ++d) h_all[d] += wd * dst[d];
                        w_all += wd;
                        if (k < 5) {
                            for (int d = 0; d < D; ++d) h_rec5[d] += dst[d];
                            w_r5 += 1.0f;
                        }
                        if (et >= 2) {
                            for (int d = 0; d < D; ++d) h_et2[d] += wd * dst[d];
                            w_et2 += wd;
                        }
                    } else {
                        Hok[k] = 0;
                    }
                } else {
                    Hok[k] = 0;
                }
            }
            auto norm_vec = [&](float* v) {
                float n2 = 0.0f;
                for (int d = 0; d < D; ++d) n2 += v[d] * v[d];
                if (n2 > 1e-6f) { float inv = 1.0f / std::sqrt(n2); for (int d = 0; d < D; ++d) v[d] *= inv; }
            };
            norm_vec(h_rec5); norm_vec(h_all); norm_vec(h_et2);

            // 3. Load candidate unit vectors + category counts in feed
            Cvec.resize((size_t)M * D);
            Cok.assign(M, 0);
            cos_u.assign(M, 0.0f);
            int cat_f_cnt[64] = {0};
            float f_sum[5] = {0}, f_sq[5] = {0}, f_max[5] = {-1e9f,-1e9f,-1e9f,-1e9f,-1e9f};
            const float* fp_arr[5] = {f1, f2, f3, f4, f5};

            for (int i = 0; i < M; ++i) {
                int64_t p = cs + i;
                int32_t cc = cand_cat[p];
                if (cc >= 0 && cc < 64) cat_f_cnt[cc]++;
                for (int k = 0; k < 5; ++k) {
                    float fv = fp_arr[k][p];
                    if (!std::isfinite(fv)) fv = 0.0f;
                    f_sum[k] += fv; f_sq[k] += fv * fv;
                    if (fv > f_max[k]) f_max[k] = fv;
                }
                int32_t ei = cand_eidx[p];
                if (ei >= 0) {
                    const int8_t* ep = item_emb + (int64_t)ei * D;
                    float n2 = 0.0f;
                    float* dst = &Cvec[(size_t)i * D];
                    for (int d = 0; d < D; ++d) { float v = (float)ep[d]; dst[d] = v; n2 += v * v; }
                    if (n2 > 1e-4f) {
                        float inv = 1.0f / std::sqrt(n2);
                        float cu = 0.0f;
                        for (int d = 0; d < D; ++d) { dst[d] *= inv; cu += dst[d] * U[d]; }
                        Cok[i] = 1;
                        cos_u[i] = has_u * cu;
                    }
                }
            }
            float f_mean[5], f_invstd[5];
            for (int k = 0; k < 5; ++k) {
                f_mean[k] = f_sum[k] / (float)M;
                float var = std::max(0.0f, f_sq[k] / (float)M - f_mean[k] * f_mean[k]);
                f_invstd[k] = 1.0f / std::max(std::sqrt(var), 1e-4f);
            }

            // cos_u feed mean/std/max
            float cu_sum = 0.0f, cu_sq = 0.0f, cu_max = -2.0f;
            for (int i = 0; i < M; ++i) { cu_sum += cos_u[i]; cu_sq += cos_u[i] * cos_u[i]; if (cos_u[i] > cu_max) cu_max = cos_u[i]; }
            float cu_m = cu_sum / (float)M;
            float cu_invs = 1.0f / std::max(std::sqrt(std::max(0.0f, cu_sq / (float)M - cu_m * cu_m)), 1e-4f);

            // Feed embedding centroid (for centrality)
            float f_cent[D] = {0}; int n_cok = 0;
            for (int i = 0; i < M; ++i) if (Cok[i]) {
                const float* cv = &Cvec[(size_t)i * D];
                for (int d = 0; d < D; ++d) f_cent[d] += cv[d];
                n_cok++;
            }
            norm_vec(f_cent);

            // Within-feed percentile ranks for f1, f4, f5
            ord.resize(M);
            std::vector<float> rk_f1(M), rk_f4(M), rk_f5(M);
            auto fill_rank = [&](const float* arr, std::vector<float>& rk_out) {
                for (int i = 0; i < M; ++i) ord[i] = i;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return arr[cs + a] > arr[cs + b]; });
                float invm = 1.0f / (float)std::max(1, M - 1);
                for (int r = 0; r < M; ++r) rk_out[ord[r]] = (float)r * invm;
            };
            fill_rank(f1, rk_f1); fill_rank(f4, rk_f4); fill_rank(f5, rk_f5);

            // Limit peer duplicate scan to top-64 by f1 if M > 128 for speed!
            std::vector<int> peer_idx;
            if (M <= 128) {
                peer_idx.resize(M);
                for (int i = 0; i < M; ++i) peer_idx[i] = i;
            } else {
                peer_idx.assign(ord.begin(), ord.begin() + 64); // ord currently has f5 top-64; combine with f1!
                for (int i = 0; i < M; ++i) ord[i] = i;
                std::partial_sort(ord.begin(), ord.begin() + 64, ord.end(), [&](int a, int b) { return f1[cs + a] > f1[cs + b]; });
                peer_idx.assign(ord.begin(), ord.begin() + 64);
            }

            float logM = std::log1p((float)M);
            float logH = std::log1p((float)H_raw);

            // 4. Per-candidate features (42 cols!)
            for (int i = 0; i < M; ++i) {
                int64_t p = cs + i;
                float* row = out_feats + (os + i) * FOUT;
                int32_t cc = cand_cat[p];

                // 0..14: f1..f5 z-score, gap-to-max, and ranks for f1/f4/f5 + raw f1..f5
                for (int k = 0; k < 5; ++k) {
                    float fv = fp_arr[k][p];
                    if (!std::isfinite(fv)) fv = 0.0f;
                    row[k]      = fv;
                    row[5 + k]  = std::max(-5.0f, std::min(5.0f, (fv - f_mean[k]) * f_invstd[k]));
                    row[10 + k] = fv - f_max[k];
                }
                row[15] = rk_f1[i];
                row[16] = rk_f4[i];
                row[17] = rk_f5[i];

                // 18..20: user_emb cosine (raw, z, gap-to-max)
                row[18] = cos_u[i];
                row[19] = std::max(-5.0f, std::min(5.0f, (cos_u[i] - cu_m) * cu_invs));
                row[20] = cos_u[i] - cu_max;

                // 21..33: History embedding geometry (rec1, rec5, all, et2p, max, top3, exp-max, et2p-max, es4p-max, samecat-max, samecat-mean, centrality)
                float c_rec1 = 0.0f, c_r5 = 0.0f, c_all = 0.0f, c_et2c = 0.0f, c_cent = 0.0f;
                float m1 = -1.0f, m2 = -1.0f, m3 = -1.0f, m_exp = -1.0f, m_et2 = -1.0f, m_es4 = -1.0f;
                float sc_max = -1.0f, sc_sum = 0.0f; int sc_cnt = 0;
                if (Cok[i]) {
                    const float* cv = &Cvec[(size_t)i * D];
                    for (int d = 0; d < D; ++d) {
                        c_r5   += cv[d] * h_rec5[d];
                        c_all  += cv[d] * h_all[d];
                        c_et2c += cv[d] * h_et2[d];
                        c_cent += cv[d] * f_cent[d];
                    }
                    for (int k = 0; k < H; ++k) {
                        if (!Hok[k]) continue;
                        const float* hv = &Hvec[k * D];
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot += cv[d] * hv[d];
                        if (k == 0) c_rec1 = dot;
                        if (dot > m1) { m3 = m2; m2 = m1; m1 = dot; }
                        else if (dot > m2) { m3 = m2; m2 = dot; }
                        else if (dot > m3) { m3 = dot; }
                        float dm = dot * std::exp(-(float)k / 16.0f);
                        if (dm > m_exp) m_exp = dm;
                        if (Het[k] >= 2 && dot > m_et2) m_et2 = dot;
                        if (Hes[k] >= 4 && dot > m_es4) m_es4 = dot;
                        if (Hcat[k] == cc) {
                            if (dot > sc_max) sc_max = dot;
                            sc_sum += dot; sc_cnt++;
                        }
                    }
                }
                row[21] = c_rec1;
                row[22] = (w_r5 > 0.0f) ? c_r5 : 0.0f;
                row[23] = (w_all > 0.0f) ? c_all : 0.0f;
                row[24] = (w_et2 > 0.0f) ? c_et2c : 0.0f;
                row[25] = (m1 > -0.99f) ? m1 : 0.0f;
                row[26] = (m3 > -0.99f) ? (m1 + m2 + m3) / 3.0f : ((m1 > -0.99f) ? m1 : 0.0f);
                row[27] = (m_exp > -0.99f) ? m_exp : 0.0f;
                row[28] = (m_et2 > -0.99f) ? m_et2 : 0.0f;
                row[29] = (m_es4 > -0.99f) ? m_es4 : 0.0f;
                row[30] = (sc_max > -0.99f) ? sc_max : 0.0f;
                row[31] = (sc_cnt > 0) ? (sc_sum / (float)sc_cnt) : 0.0f;
                row[32] = c_cent;
                row[33] = (float)Cok[i];

                // 34..36: Peer duplicate cannibalization in slate
                float max_pcos = 0.0f, max_sc_pcos = 0.0f;
                int dup85 = 0;
                if (Cok[i]) {
                    const float* cv = &Cvec[(size_t)i * D];
                    for (int j : peer_idx) {
                        if (j == i || !Cok[j]) continue;
                        const float* pv = &Cvec[(size_t)j * D];
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot += cv[d] * pv[d];
                        if (dot > max_pcos) max_pcos = dot;
                        if (dot > 0.85f) dup85++;
                        if (cand_cat[cs + j] == cc && dot > max_sc_pcos) max_sc_pcos = dot;
                    }
                }
                row[34] = max_pcos;
                row[35] = std::log1p((float)dup85);
                row[36] = max_sc_pcos;

                // 37..41: Slate & history category competition + lengths
                int c_ok = (cc >= 0 && cc < 64) ? cc : -1;
                row[37] = (c_ok >= 0) ? ((float)cat_f_cnt[c_ok] / (float)M) : 0.0f;
                row[38] = (c_ok >= 0 && H > 0) ? ((float)cat_h_cnt[c_ok] / (float)H) : 0.0f;
                row[39] = (c_ok >= 0 && cat_h_minpos[c_ok] < 9999) ? (1.0f / (1.0f + (float)cat_h_minpos[c_ok])) : 0.0f;
                row[40] = (c_ok >= 0) ? std::log1p((float)cat_h_et2[c_ok]) : 0.0f;
                row[41] = logM - 0.1f * logH;
            }
        }
    }
}
