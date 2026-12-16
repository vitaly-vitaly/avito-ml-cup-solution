// Blazing-fast OpenMP C++ builder for leak-free hivaze-style ranking features:
//   1. Fused 21-col Feed-Local Context (10 ctx_nd_* + centrality + 6 ctx_hn_* + 4 ctx_hs_*)
//   2. 3-col History Matches for val/test fine-tune extras (seq_max_all, seq_top3, seq_argmax_hpos)
//   3. Causal Expanding-Day Clipped Exposure (xp_imp_c50)
//   4. Leave-User-Out History Counts across all splits (it_hist_all_luo, it_hist_et1..10_luo)
//   5. Strictly-Causal Day-Cutoff Co-Visitation (seq_cv_invd20, seq_cv_pop, seq_cv_norm)
//   6. Exact position gap_share per train feed for random-order detection
//
// Compile: g++ -O3 -fopenmp -march=native -shared -fPIC tools/hivaze_feats.cpp -o tools/lib_hivaze_feats.so

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <omp.h>
#include <vector>

namespace {

inline float dot128(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < 128; ++d) s += a[d] * b[d];
    return s;
}

inline bool load_unit_i8(const int8_t* row, float* dst) {
    float n2 = 0.0f;
    for (int d = 0; d < 128; ++d) {
        float v = static_cast<float>(row[d]);
        dst[d] = v;
        n2 += v * v;
    }
    if (n2 <= 0.0f) return false;
    float inv = 1.0f / (std::sqrt(n2) + 1e-6f);
    for (int d = 0; d < 128; ++d) dst[d] *= inv;
    return true;
}

inline float nanf_val() {
    return std::numeric_limits<float>::quiet_NaN();
}

}  // namespace

extern "C" {

// -----------------------------------------------------------------------------
// 1. Fused 21-col feed-local context:
//    out layout [n_cand_total, 21] float32:
//      0..9:  ctx_nd_max, top5u, top5h, knn_u, knn_h, knn_f1, ucent, hcent, knn_u_dev, knn_h_dev
//      10:    centrality
//      11..16: ctx_hn_top1w, rrw, bestrk, margin, soft05, e1_rrw
//      17..20: ctx_hs_t10, k128, e1, mutual
// -----------------------------------------------------------------------------
void build_feed_context_21(
    int64_t n_feeds,
    const int64_t* cand_off,
    const int32_t* n_cand,
    const int64_t* hist_off,
    const int32_t* n_hist,
    const int32_t* cand_emb,
    const int32_t* hist_emb,
    const int8_t* hist_et,
    const int8_t* user_emb,
    const int8_t* item_table,
    const float* cand_f1,
    float* out21,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);

    #pragma omp parallel
    {
        std::vector<float> V;
        std::vector<uint8_t> ok;
        std::vector<float> H128;      // up to 128 valid history unit vecs
        std::vector<int8_t> H128_et;
        std::vector<float> Scc;       // [m, m]
        std::vector<float> Sch;       // [m, nk]
        std::vector<float> cos_u, max_h32, cu, ch;
        std::vector<int> by_u, by_h, order;
        std::vector<int> rank_mat;
        std::vector<float> best_other;
        std::vector<double> top1w, rrw, s05, mass_t10, mut_t10, mass_k128, mass_e1;
        std::vector<int> near_h;

        V.reserve(300 * 128);
        H128.reserve(128 * 128);
        Scc.reserve(300 * 300);
        Sch.reserve(300 * 128);

        #pragma omp for schedule(dynamic, 256)
        for (int64_t f = 0; f < n_feeds; ++f) {
            const int64_t co = cand_off[f];
            const int m = n_cand[f];
            const int64_t ho = hist_off[f];
            const int hlen = n_hist[f];

            // User unit vector
            float u[128];
            bool uok = load_unit_i8(user_emb + f * 128, u);

            // Gather up to 128 valid history embeddings + mean of newest 10
            H128.resize(128 * 128);
            H128_et.resize(128);
            float h10[128];
            std::memset(h10, 0, sizeof(h10));
            int nk = 0;
            int nh10 = 0;
            for (int j = 0; j < hlen && nk < 128; ++j) {
                int32_t ei = hist_emb[ho + j];
                if (ei < 0) continue;
                float* dst = H128.data() + nk * 128;
                if (!load_unit_i8(item_table + static_cast<int64_t>(ei) * 128, dst)) continue;
                H128_et[nk] = hist_et[ho + j];
                if (nh10 < 10) {
                    for (int d = 0; d < 128; ++d) h10[d] += dst[d];
                    ++nh10;
                }
                ++nk;
            }
            float h10_norm = 0.0f;
            for (int d = 0; d < 128; ++d) h10_norm += h10[d] * h10[d];
            bool h10ok = h10_norm > 0.0f;
            if (h10ok) {
                float inv = 1.0f / std::sqrt(h10_norm);
                for (int d = 0; d < 128; ++d) h10[d] *= inv;
            }

            // Load candidates + feed mean
            V.assign(static_cast<size_t>(m) * 128, 0.0f);
            ok.assign(m, 0);
            cos_u.assign(m, nanf_val());
            max_h32.assign(m, nanf_val());
            float fm[128];
            std::memset(fm, 0, sizeof(fm));
            for (int i = 0; i < m; ++i) {
                int32_t ei = cand_emb[co + i];
                if (ei < 0) continue;
                float* vi = V.data() + static_cast<size_t>(i) * 128;
                if (!load_unit_i8(item_table + static_cast<int64_t>(ei) * 128, vi)) continue;
                ok[i] = 1;
                for (int d = 0; d < 128; ++d) fm[d] += vi[d];
                if (uok) cos_u[i] = dot128(vi, u);
            }
            float fm_norm = 0.0f;
            for (int d = 0; d < 128; ++d) fm_norm += fm[d] * fm[d];
            bool fmok = fm_norm > 0.0f;
            if (fmok) {
                float inv = 1.0f / std::sqrt(fm_norm);
                for (int d = 0; d < 128; ++d) fm[d] *= inv;
            }

            // Compute Sch [m, nk] (candidate vs valid history embeddings)
            const int nk32 = std::min(nk, 32);
            Sch.resize(static_cast<size_t>(m) * std::max(nk, 1));
            for (int i = 0; i < m; ++i) {
                if (!ok[i]) {
                    for (int j = 0; j < nk; ++j) Sch[static_cast<size_t>(i) * nk + j] = -9.0f;
                    continue;
                }
                const float* vi = V.data() + static_cast<size_t>(i) * 128;
                float mx32 = -2.0f;
                for (int j = 0; j < nk; ++j) {
                    float s = dot128(vi, H128.data() + static_cast<size_t>(j) * 128);
                    Sch[static_cast<size_t>(i) * nk + j] = s;
                    if (j < nk32 && s > mx32) mx32 = s;
                }
                if (nk32 > 0) max_h32[i] = mx32;
            }

            // Compute Scc [m, m] symmetric
            Scc.resize(static_cast<size_t>(m) * m);
            for (int i = 0; i < m; ++i) {
                Scc[static_cast<size_t>(i) * m + i] = ok[i] ? 1.0f : 0.0f;
                if (!ok[i]) {
                    for (int j = i + 1; j < m; ++j) {
                        Scc[static_cast<size_t>(i) * m + j] = 0.0f;
                        Scc[static_cast<size_t>(j) * m + i] = 0.0f;
                    }
                    continue;
                }
                const float* vi = V.data() + static_cast<size_t>(i) * 128;
                for (int j = i + 1; j < m; ++j) {
                    float s = ok[j] ? dot128(vi, V.data() + static_cast<size_t>(j) * 128) : 0.0f;
                    Scc[static_cast<size_t>(i) * m + j] = s;
                    Scc[static_cast<size_t>(j) * m + i] = s;
                }
            }

            // Order by cos_u and max_h32 for top5u / top5h
            cu.resize(m);
            ch.resize(m);
            by_u.resize(m);
            by_h.resize(m);
            for (int i = 0; i < m; ++i) {
                cu[i] = (ok[i] && uok && !std::isnan(cos_u[i])) ? cos_u[i] : -9.0f;
                ch[i] = (ok[i] && !std::isnan(max_h32[i])) ? max_h32[i] : -9.0f;
                by_u[i] = i;
                by_h[i] = i;
            }
            std::stable_sort(by_u.begin(), by_u.end(), [&](int a, int b) { return cu[a] > cu[b]; });
            std::stable_sort(by_h.begin(), by_h.end(), [&](int a, int b) { return ch[a] > ch[b]; });

            // Fill cols 0..10 (ctx_nd_* + centrality)
            for (int i = 0; i < m; ++i) {
                float* row_out = out21 + (co + i) * 21;
                if (!ok[i]) {
                    for (int c = 0; c < 21; ++c) row_out[c] = nanf_val();
                    continue;
                }
                float mx = -2.0f;
                int no = 0;
                double wsu = 0.0, wu = 0.0, wsh = 0.0, wh = 0.0, wsf = 0.0, wf = 0.0;
                const float* srow = Scc.data() + static_cast<size_t>(i) * m;
                for (int j = 0; j < m; ++j) {
                    if (j == i || !ok[j]) continue;
                    float s = srow[j];
                    ++no;
                    if (s > mx) mx = s;
                    double w = std::exp(20.0 * static_cast<double>(s - 1.0f));
                    if (uok && !std::isnan(cos_u[j])) { wsu += w * cos_u[j]; wu += w; }
                    if (!std::isnan(max_h32[j])) { wsh += w * max_h32[j]; wh += w; }
                    float f1j = cand_f1[co + j];
                    if (!std::isnan(f1j)) { wsf += w * f1j; wf += w; }
                }
                row_out[0] = (no > 0) ? mx : nanf_val();

                int t = 0; double st = 0.0;
                for (int r = 0; r < m && t < 5; ++r) {
                    int j = by_u[r];
                    if (j == i || cu[j] < -5.0f) continue;
                    st += srow[j]; ++t;
                }
                row_out[1] = (t > 0) ? static_cast<float>(st / t) : nanf_val();

                t = 0; st = 0.0;
                for (int r = 0; r < m && t < 5; ++r) {
                    int j = by_h[r];
                    if (j == i || ch[j] < -5.0f) continue;
                    st += srow[j]; ++t;
                }
                row_out[2] = (t > 0) ? static_cast<float>(st / t) : nanf_val();

                float knn_u = (wu > 0.0) ? static_cast<float>(wsu / wu) : nanf_val();
                float knn_h = (wh > 0.0) ? static_cast<float>(wsh / wh) : nanf_val();
                float knn_f1 = (wf > 0.0) ? static_cast<float>(wsf / wf) : nanf_val();
                row_out[3] = knn_u;
                row_out[4] = knn_h;
                row_out[5] = knn_f1;

                const float* vi = V.data() + static_cast<size_t>(i) * 128;
                float cfm = fmok ? dot128(vi, fm) : nanf_val();
                row_out[6] = (uok && fmok) ? (cos_u[i] - cfm) : nanf_val();
                row_out[7] = (h10ok && fmok) ? (dot128(vi, h10) - cfm) : nanf_val();
                row_out[8] = (!std::isnan(cos_u[i]) && !std::isnan(knn_u)) ? (cos_u[i] - knn_u) : nanf_val();
                row_out[9] = (!std::isnan(max_h32[i]) && !std::isnan(knn_h)) ? (max_h32[i] - knn_h) : nanf_val();
                row_out[10] = cfm;
            }

            // Hard & soft competition over history items
            if (nk == 0) {
                for (int i = 0; i < m; ++i) {
                    float* row_out = out21 + (co + i) * 21;
                    for (int c = 11; c < 21; ++c) row_out[c] = nanf_val();
                }
                continue;
            }

            // A) Hard competition on newest 32 (all events) -> cols 11..15
            order.resize(m);
            top1w.assign(m, 0.0);
            rrw.assign(m, 0.0);
            s05.assign(m, 0.0);
            rank_mat.resize(static_cast<size_t>(m) * nk32);
            best_other.resize(static_cast<size_t>(m) * nk32);
            double wsum = 0.0;
            double wpow = 1.0;
            for (int j = 0; j < nk32; ++j) {
                double w = wpow;
                wpow *= 0.85;
                wsum += w;
                std::iota(order.begin(), order.end(), 0);
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    return Sch[static_cast<size_t>(a) * nk + j] > Sch[static_cast<size_t>(b) * nk + j];
                });
                for (int r = 0; r < m; ++r) rank_mat[static_cast<size_t>(order[r]) * nk32 + j] = r;
                float b1 = Sch[static_cast<size_t>(order[0]) * nk + j];
                float b2 = (m > 1) ? Sch[static_cast<size_t>(order[1]) * nk + j] : -9.0f;
                for (int i = 0; i < m; ++i) {
                    best_other[static_cast<size_t>(i) * nk32 + j] = (i == order[0]) ? b2 : b1;
                }
                top1w[order[0]] += w;
                for (int i = 0; i < m; ++i) {
                    rrw[i] += w / (1.0 + rank_mat[static_cast<size_t>(i) * nk32 + j]);
                }
                double z05 = 0.0;
                for (int i = 0; i < m; ++i) {
                    if (ok[i]) z05 += std::exp(static_cast<double>(Sch[static_cast<size_t>(i) * nk + j] - b1) / 0.05);
                }
                if (z05 > 0.0) {
                    for (int i = 0; i < m; ++i) {
                        if (ok[i]) s05[i] += w * std::exp(static_cast<double>(Sch[static_cast<size_t>(i) * nk + j] - b1) / 0.05) / z05;
                    }
                }
            }
            for (int i = 0; i < m; ++i) {
                float* row_out = out21 + (co + i) * 21;
                if (!ok[i]) continue;
                int jb = 0;
                float best_s = Sch[static_cast<size_t>(i) * nk];
                for (int j = 1; j < nk32; ++j) {
                    float s = Sch[static_cast<size_t>(i) * nk + j];
                    if (s > best_s) { best_s = s; jb = j; }
                }
                row_out[11] = static_cast<float>(top1w[i] / wsum);
                row_out[12] = static_cast<float>(rrw[i] / wsum);
                row_out[13] = (m > 1) ? static_cast<float>(rank_mat[static_cast<size_t>(i) * nk32 + jb]) / static_cast<float>(m - 1) : 0.0f;
                row_out[14] = best_s - best_other[static_cast<size_t>(i) * nk32 + jb];
                row_out[15] = static_cast<float>(s05[i] / wsum * m);
            }

            // B) Soft competition t10 + mutual on newest 32 (all events) -> cols 17, 20
            near_h.resize(m);
            for (int i = 0; i < m; ++i) {
                int b = 0;
                float bs = Sch[static_cast<size_t>(i) * nk];
                for (int j = 1; j < nk32; ++j) {
                    float s = Sch[static_cast<size_t>(i) * nk + j];
                    if (s > bs) { bs = s; b = j; }
                }
                near_h[i] = b;
            }
            mass_t10.assign(m, 0.0);
            mut_t10.assign(m, 0.0);
            wsum = 0.0; wpow = 1.0;
            for (int j = 0; j < nk32; ++j) {
                double w = wpow; wpow *= 0.85; wsum += w;
                float b1 = -9.0f; int ib = -1;
                for (int i = 0; i < m; ++i) {
                    if (ok[i] && Sch[static_cast<size_t>(i) * nk + j] > b1) {
                        b1 = Sch[static_cast<size_t>(i) * nk + j]; ib = i;
                    }
                }
                if (ib < 0) continue;
                double z = 0.0;
                for (int i = 0; i < m; ++i) {
                    if (ok[i]) z += std::exp(static_cast<double>(Sch[static_cast<size_t>(i) * nk + j] - b1) / 0.10);
                }
                for (int i = 0; i < m; ++i) {
                    if (ok[i]) mass_t10[i] += w * std::exp(static_cast<double>(Sch[static_cast<size_t>(i) * nk + j] - b1) / 0.10) / z;
                }
                if (near_h[ib] == j) mut_t10[ib] += w;
            }
            for (int i = 0; i < m; ++i) {
                if (!ok[i]) continue;
                out21[(co + i) * 21 + 17] = static_cast<float>(mass_t10[i] / wsum * m);
                out21[(co + i) * 21 + 20] = static_cast<float>(mut_t10[i] / wsum);
            }

            // C) Soft competition k128 (up to 128, decay 0.95, tau 0.05) -> col 18
            mass_k128.assign(m, 0.0);
            wsum = 0.0; wpow = 1.0;
            for (int j = 0; j < nk; ++j) {
                double w = wpow; wpow *= 0.95; wsum += w;
                float b1 = -9.0f; int ib = -1;
                for (int i = 0; i < m; ++i) {
                    if (ok[i] && Sch[static_cast<size_t>(i) * nk + j] > b1) {
                        b1 = Sch[static_cast<size_t>(i) * nk + j]; ib = i;
                    }
                }
                if (ib < 0) continue;
                double z = 0.0;
                for (int i = 0; i < m; ++i) {
                    if (ok[i]) z += std::exp(static_cast<double>(Sch[static_cast<size_t>(i) * nk + j] - b1) / 0.05);
                }
                for (int i = 0; i < m; ++i) {
                    if (ok[i]) mass_k128[i] += w * std::exp(static_cast<double>(Sch[static_cast<size_t>(i) * nk + j] - b1) / 0.05) / z;
                }
            }
            for (int i = 0; i < m; ++i) {
                if (!ok[i]) continue;
                out21[(co + i) * 21 + 18] = static_cast<float>(mass_k128[i] / wsum * m);
            }

            // D) Event-type == 1 (first 32 valid type-1 history items): hard rrw (col 16) + soft e1 (col 19)
            // Note: we check H128 first, and if fewer than 32 type-1 found within first 128 valid events, continue scanning hlen
            int e1_idx[32];
            int ne1 = 0;
            for (int j = 0; j < nk && ne1 < 32; ++j) {
                if (H128_et[j] == 1) e1_idx[ne1++] = j;
            }
            if (ne1 == 0) {
                for (int i = 0; i < m; ++i) {
                    if (!ok[i]) continue;
                    out21[(co + i) * 21 + 16] = nanf_val();
                    out21[(co + i) * 21 + 19] = nanf_val();
                }
            } else {
                rrw.assign(m, 0.0);
                mass_e1.assign(m, 0.0);
                wsum = 0.0; wpow = 1.0;
                for (int t = 0; t < ne1; ++t) {
                    int j = e1_idx[t];
                    double w = wpow; wpow *= 0.85; wsum += w;
                    std::iota(order.begin(), order.end(), 0);
                    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                        return Sch[static_cast<size_t>(a) * nk + j] > Sch[static_cast<size_t>(b) * nk + j];
                    });
                    for (int r = 0; r < m; ++r) rrw[order[r]] += w / (1.0 + r);
                    float b1 = Sch[static_cast<size_t>(order[0]) * nk + j];
                    double z = 0.0;
                    for (int i = 0; i < m; ++i) {
                        if (ok[i]) z += std::exp(static_cast<double>(Sch[static_cast<size_t>(i) * nk + j] - b1) / 0.05);
                    }
                    if (z > 0.0) {
                        for (int i = 0; i < m; ++i) {
                            if (ok[i]) mass_e1[i] += w * std::exp(static_cast<double>(Sch[static_cast<size_t>(i) * nk + j] - b1) / 0.05) / z;
                        }
                    }
                }
                for (int i = 0; i < m; ++i) {
                    if (!ok[i]) continue;
                    out21[(co + i) * 21 + 16] = static_cast<float>(rrw[i] / wsum);
                    out21[(co + i) * 21 + 19] = static_cast<float>(mass_e1[i] / wsum * m);
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. History matches (val/test fine-tune extras): seq_max_all, seq_top3, seq_argmax_hpos
// -----------------------------------------------------------------------------
void build_history_matches_3(
    int64_t n_feeds,
    const int64_t* cand_off,
    const int32_t* n_cand,
    const int64_t* hist_off,
    const int32_t* n_hist,
    const int32_t* cand_emb,
    const int32_t* hist_emb,
    const int8_t* item_table,
    float* out3,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        std::vector<float> HV;
        std::vector<int32_t> hp;
        HV.reserve(256 * 128);
        hp.reserve(256);
        #pragma omp for schedule(dynamic, 128)
        for (int64_t f = 0; f < n_feeds; ++f) {
            const int64_t co = cand_off[f];
            const int m = n_cand[f];
            const int64_t ho = hist_off[f];
            const int h = n_hist[f];
            HV.resize(static_cast<size_t>(std::max(h, 1)) * 128);
            hp.resize(std::max(h, 1));
            int nv = 0;
            for (int j = 0; j < h; ++j) {
                int32_t ei = hist_emb[ho + j];
                if (ei < 0) continue;
                if (!load_unit_i8(item_table + static_cast<int64_t>(ei) * 128, HV.data() + static_cast<size_t>(nv) * 128)) continue;
                hp[nv++] = j;
            }
            float cv[128];
            for (int i = 0; i < m; ++i) {
                float* dst = out3 + (co + i) * 3;
                int32_t ei = cand_emb[co + i];
                if (ei < 0 || nv == 0 || !load_unit_i8(item_table + static_cast<int64_t>(ei) * 128, cv)) {
                    dst[0] = dst[1] = dst[2] = nanf_val();
                    continue;
                }
                float mx = -2.0f, t1 = -2.0f, t2 = -2.0f, t3 = -2.0f;
                int amx = 0;
                for (int k = 0; k < nv; ++k) {
                    float dt = dot128(cv, HV.data() + static_cast<size_t>(k) * 128);
                    if (dt > mx) { mx = dt; amx = hp[k]; }
                    if (dt > t1) { t3 = t2; t2 = t1; t1 = dt; }
                    else if (dt > t2) { t3 = t2; t2 = dt; }
                    else if (dt > t3) { t3 = dt; }
                }
                dst[0] = mx;
                dst[1] = (nv >= 3) ? (t1 + t2 + t3) / 3.0f : ((nv == 2) ? (t1 + t2) / 2.0f : t1);
                dst[2] = static_cast<float>(amx);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Causal Co-Visitation query kernel (exact match to hivaze covisitation.py)
// -----------------------------------------------------------------------------
void query_covisitation(
    int64_t n_sel,
    const int64_t* sel,
    const int64_t* cand_off,
    const int32_t* n_cand,
    const int64_t* hist_off,
    const int32_t* n_hist,
    const int32_t* feed_user,
    const int32_t* feed_time,
    const int32_t* cand_item,
    const int32_t* hist_item,
    const int32_t* seq_items,
    const int64_t* seq_starts,
    const int32_t* seq_lengths,
    const int32_t* seq_users,
    const int32_t* seq_times,
    const uint8_t* seq_only_before,
    int64_t n_unique_items,
    const int32_t* item_ids,
    const int64_t* first_occ,
    const int64_t* count_occ,
    const int32_t* occ_seq,
    const int16_t* occ_pos,
    float* out3,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    // Precompute 0.95^p table
    double dec95[512];
    dec95[0] = 1.0;
    for (int p = 1; p < 512; ++p) dec95[p] = dec95[p - 1] * 0.95;

    #pragma omp parallel
    {
        std::vector<std::pair<int32_t, double>> own;
        own.reserve(256);

        #pragma omp for schedule(dynamic, 128)
        for (int64_t q = 0; q < n_sel; ++q) {
            const int64_t f = sel[q];
            const int h = n_hist[f];
            const int64_t ho = hist_off[f];
            const int32_t user = feed_user[f];
            const int32_t ftime = feed_time[f];

            own.clear();
            for (int j = 0; j < h; ++j) {
                double w = (j < 512) ? dec95[j] : std::pow(0.95, j);
                own.emplace_back(hist_item[ho + j], w);
            }
            std::sort(own.begin(), own.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            int n_own = 0;
            for (int j = 0; j < static_cast<int>(own.size()); ++j) {
                if (n_own > 0 && own[n_own - 1].first == own[j].first) {
                    if (own[j].second > own[n_own - 1].second) own[n_own - 1].second = own[j].second;
                } else {
                    own[n_own++] = own[j];
                }
            }
            own.resize(n_own);

            const int64_t co = cand_off[f];
            const int m = n_cand[f];
            for (int i = 0; i < m; ++i) {
                const int64_t r = co + i;
                float* dst = out3 + r * 3;
                dst[0] = dst[1] = dst[2] = 0.0f;
                if (n_own == 0) continue;
                const int32_t c = cand_item[r];
                const int32_t* it = std::lower_bound(item_ids, item_ids + n_unique_items, c);
                if (it == item_ids + n_unique_items || *it != c) continue;
                const int64_t k = it - item_ids;
                const int64_t n_occ = count_occ[k];
                const int64_t occ_from = first_occ[k] + std::max<int64_t>(0, n_occ - 3000);
                const int64_t occ_to = first_occ[k] + n_occ;
                double invd = 0.0;
                double scanned = 0.0;
                for (int64_t e = occ_from; e < occ_to; ++e) {
                    const int32_t s = occ_seq[e];
                    if (user != 0 && seq_users[s] == user) continue;
                    if (seq_only_before[s] && seq_times[s] >= ftime) continue;
                    scanned += 1.0;
                    const int p = occ_pos[e];
                    const int64_t st = seq_starts[s];
                    const int lo = std::max(0, p - 20);
                    const int hi = std::min<int>(seq_lengths[s], p + 21);
                    for (int qq = lo; qq < hi; ++qq) {
                        if (qq == p) continue;
                        const int32_t x = seq_items[st + qq];
                        if (x == c) continue;
                        // Binary search in own
                        int l = 0, hi_b = n_own;
                        while (l < hi_b) {
                            int mid = (l + hi_b) >> 1;
                            if (own[mid].first < x) l = mid + 1;
                            else hi_b = mid;
                        }
                        if (l < n_own && own[l].first == x) {
                            invd += own[l].second / static_cast<double>(std::abs(qq - p));
                        }
                    }
                }
                dst[0] = static_cast<float>(invd);
                dst[1] = static_cast<float>(scanned);
                dst[2] = static_cast<float>(invd / std::sqrt(scanned + 1.0));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Leave-User-Out History Counts (exact subtraction of same-user later snapshots)
//    Input: sorted multi-user history records (user, item, th, et) for users with >=2 feeds.
// -----------------------------------------------------------------------------
struct UserHistRec {
    int32_t user;
    int32_t item;
    int32_t th;
    int8_t et;
};

void compute_luo_counts(
    int64_t n_feeds,
    const int64_t* cand_off,
    const int32_t* n_cand,
    const int32_t* feed_user,
    const int32_t* feed_time,
    const int32_t* cand_item,
    int64_t n_items,
    const int32_t* global_cnt_11,  // [11, n_items]: row 0=all, rows 1..10=et1..10
    int64_t n_rec,
    const int32_t* rec_user,
    const int32_t* rec_item,
    const int32_t* rec_th,
    const int8_t* rec_et,
    int n_out_cols,                // 5 (all, et1..4) for train, 11 (all, et1..10) for val/test
    float* out_luo,                // [n_cand_total, n_out_cols]
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    // Build sorted (user, item) index over multi-user history records
    std::vector<UserHistRec> recs(n_rec);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n_rec; ++i) {
        recs[i] = {rec_user[i], rec_item[i], rec_th[i], rec_et[i]};
    }
    std::sort(recs.begin(), recs.end(), [](const UserHistRec& a, const UserHistRec& b) {
        if (a.user != b.user) return a.user < b.user;
        if (a.item != b.item) return a.item < b.item;
        return a.th < b.th;
    });

    #pragma omp parallel for schedule(dynamic, 512)
    for (int64_t f = 0; f < n_feeds; ++f) {
        const int64_t co = cand_off[f];
        const int m = n_cand[f];
        const int32_t u = feed_user[f];
        const int32_t tc = feed_time[f];

        // Find user slice in recs if u > 0
        int64_t u_lo = 0, u_hi = 0;
        if (u > 0 && n_rec > 0) {
            UserHistRec key_lo{u, std::numeric_limits<int32_t>::min(), 0, 0};
            UserHistRec key_hi{u, std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(), 0};
            auto it_lo = std::lower_bound(recs.begin(), recs.end(), key_lo, [](const UserHistRec& a, const UserHistRec& b) {
                return a.user < b.user;
            });
            auto it_hi = std::upper_bound(it_lo, recs.end(), key_hi, [](const UserHistRec& a, const UserHistRec& b) {
                return a.user < b.user;
            });
            u_lo = it_lo - recs.begin();
            u_hi = it_hi - recs.begin();
        }

        for (int i = 0; i < m; ++i) {
            const int64_t r = co + i;
            const int32_t item = cand_item[r];
            float* dst = out_luo + r * n_out_cols;
            int32_t sub[11] = {0};
            if (u_lo < u_hi) {
                int64_t l = u_lo, hi = u_hi;
                while (l < hi) {
                    int64_t mid = (l + hi) >> 1;
                    if (recs[mid].item < item) l = mid + 1;
                    else hi = mid;
                }
                while (l < u_hi && recs[l].item == item) {
                    if (recs[l].th > tc) {
                        sub[0] += 1;
                        int et = recs[l].et;
                        if (et >= 1 && et <= 10) sub[et] += 1;
                    }
                    ++l;
                }
            }
            for (int c = 0; c < n_out_cols; ++c) {
                int32_t g = (item >= 0 && item < n_items) ? global_cnt_11[static_cast<int64_t>(c) * n_items + item] : 0;
                dst[c] = static_cast<float>(std::max(0, g - sub[c]));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Position gap_share per train feed: missing positions / (missing + M)
// -----------------------------------------------------------------------------
void compute_gap_share(
    int64_t n_feeds,
    const int64_t* cand_off,
    const int32_t* n_cand,
    const int16_t* pos,
    float* out_gap_share,
    int n_threads
) {
    if (n_threads > 0) omp_set_num_threads(n_threads);
    #pragma omp parallel
    {
        std::vector<uint8_t> present;
        present.reserve(1024);
        #pragma omp for schedule(static)
        for (int64_t f = 0; f < n_feeds; ++f) {
            const int64_t co = cand_off[f];
            const int m = n_cand[f];
            int last = 0;
            for (int i = 0; i < m; ++i) {
                int p = pos[co + i];
                if (p > last) last = p;
            }
            present.assign(last + 1, 0);
            for (int i = 0; i < m; ++i) {
                int p = pos[co + i];
                if (p >= 0 && p <= last) present[p] = 1;
            }
            int missing = 0;
            for (int p = 0; p <= last; ++p) missing += (present[p] == 0);
            out_gap_share[f] = static_cast<float>(missing) / static_cast<float>(missing + m);
        }
    }
}

}  // extern "C"
