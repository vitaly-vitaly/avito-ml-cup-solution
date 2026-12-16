// Exact Sparse Graph KNN v4: RP3beta Popularity-Damped (beta=0.75, 0.90) + Time-Recency Exponential Decay
// + Search-Source (s2) Co-History + TX-to-TX Co-Intent + RP3beta Click-vs-Imp Contrast!
// Compile: g++ -O3 -march=native -fopenmp -shared -fPIC tools/item_knn_rp3_rec.cpp -o tools/lib_item_knn_rp3_rec.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <unordered_map>
#include <vector>

extern "C" void compute_graph_knn_v4(
    int64_t n_feeds,
    int64_t n_train_feeds,
    // Query history (CSR per feed)
    const int64_t* q_ho,
    const int32_t* q_hid,       // mapped to H_vocab, -1 if absent
    const int8_t*  q_hcat,
    const int8_t*  q_htype,
    const int8_t*  q_hsrc,
    // Query candidates (CSR per feed)
    const int64_t* q_co,
    const int32_t* q_cid,       // mapped to C_vocab, -1 if absent
    const int8_t*  q_ccat,
    // Train feed time-recency weight [n_train_feeds]: exp(-0.20 * days_before_Sep20)
    const float*   tf_rec_w,
    // 1. Full train history A^T (H_vocab -> train_feed) + idf*len_norm weight
    const int64_t* at_ptr, const int32_t* at_tf, const float* at_tw,
    // 2. Full train history B_h^T (C_vocab -> train_feed) + df_c
    const int64_t* bh_ptr, const int32_t* bh_tf,
    // 3. Search-source (s2) A_s2^T & B_s2^T
    const int64_t* as2_ptr, const int32_t* as2_tf, const float* as2_tw,
    const int64_t* bs2_ptr, const int32_t* bs2_tf,
    // 4. TX-only (htype != 1) A_tx^T & B_tx^T
    const int64_t* atx_ptr, const int32_t* atx_tf, const float* atx_tw,
    const int64_t* btx_ptr, const int32_t* btx_tf,
    // 5. Train clicks (target==1) B_clk^T & impressions B_imp^T
    const int64_t* bclk_ptr, const int32_t* bclk_tf,
    const int64_t* bimp_ptr, const int32_t* bimp_tf,
    float* out, // [total_cands, 16]
    int n_threads
) {
    constexpr int NF = 16;
    if (n_threads > 0) omp_set_num_threads(n_threads);

    #pragma omp parallel
    {
        std::vector<float> acc_all(n_train_feeds, 0.0f);
        std::vector<float> acc_rec(n_train_feeds, 0.0f);
        std::vector<float> acc_s2(n_train_feeds, 0.0f);
        std::vector<float> acc_tx(n_train_feeds, 0.0f);
        std::vector<int32_t> touched_all, touched_s2, touched_tx;
        touched_all.reserve(65536);
        touched_s2.reserve(32768);
        touched_tx.reserve(32768);

        std::vector<float> acc_cat(n_train_feeds, 0.0f);
        std::vector<int32_t> touched_cat;
        touched_cat.reserve(32768);

        #pragma omp for schedule(dynamic, 64)
        for (int64_t f = 0; f < n_feeds; ++f) {
            int64_t hs = q_ho[f], he = q_ho[f + 1];
            int64_t cs = q_co[f], ce = q_co[f + 1];
            for (int64_t r = cs; r < ce; ++r) {
                float* row = out + r * NF;
                for (int j = 0; j < NF; ++j) row[j] = 0.0f;
            }
            if (hs == he || cs == ce) continue;

            // 1. Accumulate user neighbor weights across train feeds (full + recency + s2 + tx)
            float qnorm_all = 0.0f, qnorm_rec = 0.0f, qnorm_s2 = 0.0f, qnorm_tx = 0.0f;
            int64_t hlen = he - hs;
            for (int64_t j = 0; j < hlen; ++j) {
                int32_t h = q_hid[hs + j];
                if (h < 0) continue;
                int8_t ht = q_htype[hs + j];
                int8_t src = q_hsrc[hs + j];
                bool is_tx = (ht != 1);
                if (j >= 96 && !is_tx) continue;
                float qw = std::pow(0.95f, (float)std::min<int64_t>(j, 120)) * (is_tx ? 2.0f : 1.0f);

                // Full + Recency-decayed A^T
                int64_t p0 = at_ptr[h], p1 = at_ptr[h + 1];
                if (p1 > p0) {
                    qnorm_all += qw * qw;
                    for (int64_t p = p0; p < p1; ++p) {
                        int32_t tf = at_tf[p];
                        float w = qw * at_tw[p];
                        if (acc_all[tf] == 0.0f) touched_all.push_back(tf);
                        acc_all[tf] += w;
                        acc_rec[tf] += w * tf_rec_w[tf];
                    }
                }
                // Search-source s2 A_s2^T (when query event was search s2 OR recent!)
                if (src == 2 || j < 32) {
                    float qws2 = (src == 2 ? 1.5f : 0.7f) * std::pow(0.94f, (float)std::min<int64_t>(j, 96));
                    int64_t s0 = as2_ptr[h], s1 = as2_ptr[h + 1];
                    if (s1 > s0) {
                        qnorm_s2 += qws2 * qws2;
                        for (int64_t p = s0; p < s1; ++p) {
                            int32_t tf = as2_tf[p];
                            float w = qws2 * as2_tw[p];
                            if (acc_s2[tf] == 0.0f) touched_s2.push_back(tf);
                            acc_s2[tf] += w;
                        }
                    }
                }
                // TX-only A_tx^T
                if (is_tx) {
                    float qwtx = std::pow(0.96f, (float)std::min<int64_t>(j, 120));
                    int64_t x0 = atx_ptr[h], x1 = atx_ptr[h + 1];
                    if (x1 > x0) {
                        qnorm_tx += qwtx * qwtx;
                        for (int64_t p = x0; p < x1; ++p) {
                            int32_t tf = atx_tf[p];
                            float w = qwtx * atx_tw[p];
                            if (acc_tx[tf] == 0.0f) touched_tx.push_back(tf);
                            acc_tx[tf] += w;
                        }
                    }
                }
            }
            float inv_q_all = (qnorm_all > 0.0f) ? (1.0f / std::sqrt(qnorm_all + 1.0f)) : 0.0f;
            float inv_q_s2  = (qnorm_s2  > 0.0f) ? (1.0f / std::sqrt(qnorm_s2  + 1.0f)) : 0.0f;
            float inv_q_tx  = (qnorm_tx  > 0.0f) ? (1.0f / std::sqrt(qnorm_tx  + 1.0f)) : 0.0f;

            // Gather unique candidate categories for Same-Category RP3beta (beta=0.75)!
            std::unordered_map<int8_t, std::vector<int64_t>> cat_cands;
            for (int64_t r = cs; r < ce; ++r) {
                int32_t c = q_cid[r];
                if (c < 0) continue;
                float* row = out + r * NF;

                // --- 1. Full History B_h: RP3beta(0.75), RP3beta(0.90), Recency-Decayed RP3(0.75), Recency logcos, Recency maxsim ---
                int64_t b0 = bh_ptr[c], b1 = bh_ptr[c + 1];
                int64_t df_h = b1 - b0;
                if (df_h > 0 && !touched_all.empty()) {
                    float s_lin = 0.0f, s_pow = 0.0f, r_lin = 0.0f, r_pow = 0.0f, r_max = 0.0f;
                    for (int64_t p = b0; p < b1; ++p) {
                        int32_t tf = bh_tf[p];
                        float wa = acc_all[tf];
                        if (wa > 0.0f) {
                            s_lin += wa;
                            s_pow += std::pow(wa, 1.35f);
                            float wr = acc_rec[tf];
                            r_lin += wr;
                            r_pow += std::pow(wr, 1.35f);
                            if (wr > r_max) r_max = wr;
                        }
                    }
                    if (s_lin > 0.0f) {
                        float d75 = std::pow((float)df_h + 4.0f, 0.75f);
                        float d90 = std::pow((float)df_h + 4.0f, 0.90f);
                        float d50 = std::sqrt((float)df_h + 4.0f);
                        row[0] = std::log1p(500.0f * (s_lin * inv_q_all / d75));  // g4_rp3_b75_log
                        row[1] = std::log1p(1200.0f * (s_lin * inv_q_all / d90)); // g4_rp3_b90_log
                        row[2] = std::log1p(500.0f * (s_pow * inv_q_all / d75));  // g4_rp3_pow135_b75
                        row[3] = std::log1p(500.0f * (r_lin * inv_q_all / d50));  // g4_rec_logcos
                        row[4] = std::log1p(800.0f * (r_lin * inv_q_all / d75));  // g4_rec_rp3_b75
                        row[5] = std::log1p(800.0f * (r_pow * inv_q_all / d75));  // g4_rec_pow_b75
                        row[6] = r_max;                                            // g4_rec_maxsim
                    }
                }

                // --- 2. Search-Source (s2) Co-History ---
                int64_t s0 = bs2_ptr[c], s1 = bs2_ptr[c + 1];
                int64_t df_s2 = s1 - s0;
                if (df_s2 > 0 && !touched_s2.empty()) {
                    float s2_sum = 0.0f, s2_max = 0.0f;
                    for (int64_t p = s0; p < s1; ++p) {
                        float w = acc_s2[bs2_tf[p]];
                        if (w > 0.0f) {
                            s2_sum += w;
                            if (w > s2_max) s2_max = w;
                        }
                    }
                    if (s2_sum > 0.0f) {
                        row[7] = std::log1p(500.0f * (s2_sum * inv_q_s2 / std::pow((float)df_s2 + 3.0f, 0.70f))); // g4_s2_rp3_log
                        row[8] = s2_max;                                                                          // g4_s2_maxsim
                    }
                }

                // --- 3. TX-to-TX Co-Intent Graph ---
                int64_t x0 = btx_ptr[c], x1 = btx_ptr[c + 1];
                int64_t df_tx = x1 - x0;
                if (df_tx > 0 && !touched_tx.empty()) {
                    float tx_sum = 0.0f, tx_max = 0.0f;
                    for (int64_t p = x0; p < x1; ++p) {
                        float w = acc_tx[btx_tf[p]];
                        if (w > 0.0f) {
                            tx_sum += w;
                            if (w > tx_max) tx_max = w;
                        }
                    }
                    if (tx_sum > 0.0f) {
                        row[9]  = std::log1p(500.0f * (tx_sum * inv_q_tx / std::pow((float)df_tx + 3.0f, 0.70f))); // g4_tx2tx_rp3_log
                        row[10] = tx_max;                                                                          // g4_tx2tx_maxsim
                    }
                }

                // --- 4. RP3beta Click-vs-Impression Contrast (3.7M real clicks vs 246.7M impressions!) ---
                int64_t k0 = bclk_ptr[c], k1 = bclk_ptr[c + 1];
                float clk_rp3 = 0.0f, imp_rp3 = 0.0f;
                if (k1 > k0 && !touched_all.empty()) {
                    float c_sum = 0.0f, c_rec = 0.0f;
                    for (int64_t p = k0; p < k1; ++p) {
                        int32_t tf = bclk_tf[p];
                        float wa = acc_all[tf];
                        if (wa > 0.0f) {
                            c_sum += wa;
                            c_rec += acc_rec[tf];
                        }
                    }
                    if (c_sum > 0.0f) {
                        float dk = std::pow((float)(k1 - k0) + 3.0f, 0.75f);
                        clk_rp3 = std::log1p(500.0f * (c_sum * inv_q_all / dk));
                        row[11] = clk_rp3;                                        // g4_clk_rp3_b75
                        row[12] = std::log1p(800.0f * (c_rec * inv_q_all / dk));  // g4_clk_rec_rp3
                    }
                }
                int64_t m0 = bimp_ptr[c], m1 = bimp_ptr[c + 1];
                if (m1 > m0 && !touched_all.empty()) {
                    float i_sum = 0.0f;
                    for (int64_t p = m0; p < m1; ++p) {
                        float wa = acc_all[bimp_tf[p]];
                        if (wa > 0.0f) i_sum += wa;
                    }
                    if (i_sum > 0.0f) {
                        float dm = std::pow((float)(m1 - m0) + 5.0f, 0.75f);
                        imp_rp3 = std::log1p(500.0f * (i_sum * inv_q_all / dm));
                    }
                }
                row[13] = row[0] - imp_rp3; // g4_rp3_hist_m_imp_contrast
                row[14] = clk_rp3 - imp_rp3; // g4_rp3_clk_m_imp_contrast

                int8_t cc = q_ccat[r];
                if (cc > 0) cat_cands[cc].push_back(r);
            }

            // --- 5. Same-Category RP3beta(0.75) + Recency! ---
            for (auto& kv : cat_cands) {
                int8_t cc = kv.first;
                float qnorm_c = 0.0f;
                for (int64_t j = 0; j < hlen; ++j) {
                    if (q_hcat[hs + j] != cc) continue;
                    int32_t h = q_hid[hs + j];
                    if (h < 0) continue;
                    bool is_tx = (q_htype[hs + j] != 1);
                    if (j >= 96 && !is_tx) continue;
                    float qw = std::pow(0.94f, (float)std::min<int64_t>(j, 96)) * (is_tx ? 2.0f : 1.0f);
                    int64_t p0 = at_ptr[h], p1 = at_ptr[h + 1];
                    if (p1 > p0) {
                        qnorm_c += qw * qw;
                        for (int64_t p = p0; p < p1; ++p) {
                            int32_t tf = at_tf[p];
                            float w = qw * at_tw[p] * (0.5f + 0.5f * tf_rec_w[tf]);
                            if (acc_cat[tf] == 0.0f) touched_cat.push_back(tf);
                            acc_cat[tf] += w;
                        }
                    }
                }
                if (!touched_cat.empty()) {
                    float inv_qc = 1.0f / std::sqrt(qnorm_c + 1.0f);
                    for (int64_t r : kv.second) {
                        int32_t c = q_cid[r];
                        int64_t b0 = bh_ptr[c], b1 = bh_ptr[c + 1];
                        if (b1 <= b0) continue;
                        float s = 0.0f;
                        for (int64_t p = b0; p < b1; ++p) s += acc_cat[bh_tf[p]];
                        if (s > 0.0f) {
                            float d75 = std::pow((float)(b1 - b0) + 4.0f, 0.75f);
                            out[r * NF + 15] = std::log1p(600.0f * (s * inv_qc / d75)); // g4_samecat_rp3_rec
                        }
                    }
                    for (int32_t tf : touched_cat) acc_cat[tf] = 0.0f;
                    touched_cat.clear();
                }
            }

            for (int32_t tf : touched_all) { acc_all[tf] = 0.0f; acc_rec[tf] = 0.0f; }
            touched_all.clear();
            for (int32_t tf : touched_s2) acc_s2[tf] = 0.0f;
            touched_s2.clear();
            for (int32_t tf : touched_tx) acc_tx[tf] = 0.0f;
            touched_tx.clear();
        }
    }
}
