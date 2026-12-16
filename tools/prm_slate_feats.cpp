// Blazing-Fast OpenMP C++ Extractor for Post-Stage-1 Alibaba PRM / SetRank Slate Competition Features!
// Given Stage-1 scores s[N] (e.g. 8-MT MuonTabR) + 128-d int8 item embeddings + categories,
// computes 12 permutation-invariant probability-weighted cross-candidate competition features per row in ~2s!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <vector>

extern "C" {

void build_prm_slate_12(
    int64_t n_feeds,
    const int64_t* co,
    const int32_t* m_arr,
    const float* s_arr,
    const int32_t* eidx_arr,
    const int8_t* cat_arr,
    const int8_t* emb_table,
    float* out12,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    constexpr int D = 128;

    #pragma omp parallel
    {
        std::vector<float> E;
        std::vector<float> probs;
        std::vector<int> order;
        std::vector<uint8_t> has_e;

        #pragma omp for schedule(dynamic, 64)
        for (int64_t f = 0; f < n_feeds; ++f) {
            const int64_t a = co[f];
            const int m = m_arr[f];
            if (m <= 0) continue;

            // 1. Softmax probabilities p_i & top-k indices
            float smax = s_arr[a];
            float smean = 0.0f;
            for (int i = 0; i < m; ++i) {
                float v = s_arr[a + i];
                if (v > smax) smax = v;
                smean += v;
            }
            smean /= float(m);

            probs.resize(m);
            double psum = 0.0;
            for (int i = 0; i < m; ++i) {
                double e = std::exp(double(s_arr[a + i] - smax));
                probs[i] = float(e);
                psum += e;
            }
            const float inv_p = float(1.0 / std::max(psum, 1e-12));
            for (int i = 0; i < m; ++i) probs[i] *= inv_p;

            order.resize(m);
            for (int i = 0; i < m; ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](int i, int j) {
                return s_arr[a + i] > s_arr[a + j];
            });
            const int top1 = order[0];
            const int k3 = std::min(3, m);

            // 2. Load & L2-normalize candidate embeddings
            E.assign(size_t(m) * D, 0.0f);
            has_e.assign(m, 0);
            for (int i = 0; i < m; ++i) {
                int32_t ei = eidx_arr[a + i];
                if (ei >= 0) {
                    const int8_t* src = emb_table + int64_t(ei) * D;
                    float* dst = E.data() + size_t(i) * D;
                    float norm2 = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        float v = float(src[d]);
                        dst[d] = v;
                        norm2 += v * v;
                    }
                    if (norm2 > 1e-6f) {
                        float invn = 1.0f / std::sqrt(norm2);
                        for (int d = 0; d < D; ++d) dst[d] *= invn;
                        has_e[i] = 1;
                    }
                }
            }

            // 3. Within-category stats
            float cat_psum[64] = {0.0f};
            float cat_smax[64];
            float cat_ssum[64] = {0.0f};
            float cat_s2sum[64] = {0.0f};
            int cat_cnt[64] = {0};
            for (int c = 0; c < 64; ++c) cat_smax[c] = -1e9f;
            for (int i = 0; i < m; ++i) {
                int c = int(cat_arr[a + i]) & 63;
                float sv = s_arr[a + i];
                cat_psum[c] += probs[i];
                if (sv > cat_smax[c]) cat_smax[c] = sv;
                cat_ssum[c] += sv;
                cat_s2sum[c] += sv * sv;
                cat_cnt[c] += 1;
            }

            // 4. Rank-neighbor gaps (in sorted order)
            std::vector<float> gap_prev(m, 0.0f), gap_next(m, 0.0f);
            for (int r = 0; r < m; ++r) {
                int idx = order[r];
                gap_prev[idx] = (r > 0) ? (s_arr[a + order[r - 1]] - s_arr[a + idx]) : 0.0f;
                gap_next[idx] = (r + 1 < m) ? (s_arr[a + idx] - s_arr[a + order[r + 1]]) : 0.0f;
            }

            // 5. Pairwise embedding competition weighted by Stage-1 probabilities
            for (int i = 0; i < m; ++i) {
                float* o = out12 + (a + i) * 12;
                const float si = s_arr[a + i];
                const int ci = int(cat_arr[a + i]) & 63;

                float cos_top1 = 0.0f;
                float cos_top3 = 0.0f;
                float p_mass = 0.0f;
                float cos_above = 0.0f;
                float cos_below = 0.0f;
                float dup90 = 0.0f;
                float is_cluster_top = 1.0f;

                if (has_e[i]) {
                    const float* ei = E.data() + size_t(i) * D;
                    float w3_sum = 0.0f;
                    for (int r = 0; r < k3; ++r) {
                        int j = order[r];
                        if (j == i || !has_e[j]) continue;
                        const float* ej = E.data() + size_t(j) * D;
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot += ei[d] * ej[d];
                        if (j == top1) cos_top1 = dot;
                        cos_top3 += probs[j] * dot;
                        w3_sum += probs[j];
                    }
                    if (w3_sum > 1e-8f) cos_top3 /= w3_sum;

                    for (int j = 0; j < m; ++j) {
                        if (j == i || !has_e[j]) continue;
                        const float* ej = E.data() + size_t(j) * D;
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot += ei[d] * ej[d];
                        if (dot > 0.0f) p_mass += probs[j] * dot;
                        if (dot > 0.90f) dup90 += 1.0f;
                        if (s_arr[a + j] > si) {
                            if (dot > cos_above) cos_above = dot;
                            if (dot > 0.85f) is_cluster_top = 0.0f;
                        } else {
                            if (dot > cos_below) cos_below = dot;
                        }
                    }
                }

                const float c_mu = cat_ssum[ci] / float(std::max(1, cat_cnt[ci]));
                const float c_var = std::max(0.0f, cat_s2sum[ci] / float(std::max(1, cat_cnt[ci])) - c_mu * c_mu);
                const float c_z = (cat_cnt[ci] > 1) ? ((si - c_mu) / (std::sqrt(c_var) + 1e-4f)) : 0.0f;

                o[0]  = cos_top1;
                o[1]  = cos_top3;
                o[2]  = p_mass;
                o[3]  = cos_above;
                o[4]  = cos_below;
                o[5]  = std::log1p(dup90);
                o[6]  = is_cluster_top;
                o[7]  = probs[i] / std::max(cat_psum[ci], 1e-6f);  // p_cat_share
                o[8]  = cat_psum[ci];                               // cat_p_sum
                o[9]  = si - cat_smax[ci];                          // gap to cat top1
                o[10] = std::max(-4.0f, std::min(4.0f, c_z));       // s_z_within_cat
                o[11] = std::log1p(std::max(0.0f, gap_next[i])) - std::log1p(std::max(0.0f, gap_prev[i])); // local margin
            }
        }
    }
}

}  // extern "C"
