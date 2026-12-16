// Graph KNN v2: Session-Windowed, Short-Term Active-Intent, High-Intent TX, Same-Category,
// Directional Next-Item Transition, AND Slate-Coherence Graph KNN over ALL 584M train histories!
//
// Computes 16 ultra-sharp collaborative graph features per candidate row in ~10s on 16 cores:
//   0..3:  Recent-16 active-intent query (decay=0.82) -> Full train hist (lin, sq, cos, maxsim)
//   4..6:  High-intent TX-only query (event_type != 1) -> Full train hist (lin, cos, maxsim)
//   7..9:  Same-category restricted query (hcat == ccat) -> Full train hist (lin, cos, maxsim)
//  10..12: Session-Windowed (train recent-24 ONLY!) -> exact same-session co-occurrence (lin, cos, maxsim)
//  13..14: Directional Next-Item Transition (h happened BEFORE c in train user's history -> lin, cos)
//  15:     Slate-Coherence Graph KNN (other candidates in same slate -> train hist -> cand c, cos)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

extern "C" {

void compute_graph_knn_v2(
    int64_t n_qfeeds,
    int64_t n_tfeeds,
    // Query history
    const int64_t* q_ho,
    const int32_t* q_hid,
    const int8_t*  q_hcat,
    const int8_t*  q_htype,
    // Query candidates
    const int64_t* q_co,
    const int32_t* q_cid,
    const int8_t*  q_ccat,
    // Full train hist A^T: hid -> (tf, tw_full, min_pos_in_tf)
    const int64_t* at_ptr,
    const int32_t* at_tf,
    const float*   at_tw,
    const uint8_t* at_pos,    // earliest/most-recent pos (0..255) of hid in tf!
    // Full train hist B_h^T: cid -> (tf, pos_in_tf)
    const int64_t* bh_ptr,
    const int32_t* bh_tf,
    const uint8_t* bh_pos,    // most-recent pos (0..255) of cid in tf!
    // Session-24 train hist A24^T: hid -> (tf, tw24)
    const int64_t* a24_ptr,
    const int32_t* a24_tf,
    const float*   a24_tw,
    // Session-24 train hist B24^T: cid -> tf
    const int64_t* b24_ptr,
    const int32_t* b24_tf,
    // Slate-coherence: C_vocab -> train hist tf (same as bh_ptr/bh_tf, with tw_c!)
    const float*   bh_tw,
    float* out,               // [total_q_cands, 16]
    int n_threads
) {
    omp_set_num_threads(n_threads);

    #pragma omp parallel
    {
        std::vector<float> sim_rec(static_cast<size_t>(n_tfeeds), 0.0f);
        std::vector<float> sim_tx(static_cast<size_t>(n_tfeeds), 0.0f);
        std::vector<float> sim_s24(static_cast<size_t>(n_tfeeds), 0.0f);
        std::vector<float> sim_dir(static_cast<size_t>(n_tfeeds), 0.0f);
        std::vector<uint8_t> max_hpos(static_cast<size_t>(n_tfeeds), 0); // max pos (oldest) of matched h in tf
        std::vector<float> sim_slate(static_cast<size_t>(n_tfeeds), 0.0f);

        std::vector<int32_t> t_rec, t_tx, t_s24, t_slate;
        t_rec.reserve(32768);
        t_tx.reserve(32768);
        t_s24.reserve(32768);
        t_slate.reserve(65536);

        // Per-category similarity buffer for same-category restricted KNN (only categories present in candidates!)
        std::vector<float> sim_cat(static_cast<size_t>(n_tfeeds), 0.0f);
        std::vector<int32_t> t_cat;
        t_cat.reserve(32768);

        #pragma omp for schedule(dynamic, 16)
        for (int64_t q = 0; q < n_qfeeds; ++q) {
            int64_t hs = q_ho[q], he = q_ho[q + 1];
            int64_t cs = q_co[q], ce = q_co[q + 1];
            for (int64_t r = cs; r < ce; ++r) std::memset(out + r * 16, 0, 16 * sizeof(float));

            // 1. Recent-16 active-intent query (decay=0.82) + Directional transition + TX-only query!
            float n_rec2 = 0.0f, n_tx2 = 0.0f, n_s24_2 = 0.0f;
            int64_t h_len = he - hs;
            for (int64_t k = 0; k < h_len; ++k) {
                int64_t p = hs + k;
                int32_t hid = q_hid[p];
                if (hid < 0) continue;
                bool is_tx = (q_htype[p] != 1);

                // Recent-16 + Directional (use top-48 for directional/session!)
                if (k < 16) {
                    float w = std::pow(0.82f, static_cast<float>(k)) * (is_tx ? 1.8f : 1.0f);
                    int64_t a0 = at_ptr[hid], a1 = at_ptr[hid + 1];
                    if (a1 > a0) {
                        n_rec2 += w * w;
                        for (int64_t j = a0; j < a1; ++j) {
                            int32_t tf = at_tf[j];
                            float add = w * at_tw[j];
                            if (sim_rec[tf] == 0.0f) t_rec.push_back(tf);
                            sim_rec[tf] += add;
                            // Track oldest pos of query item h in train feed tf (pos larger = earlier in time!)
                            uint8_t hp = at_pos[j];
                            if (hp > max_hpos[tf]) max_hpos[tf] = hp;
                            sim_dir[tf] += add;
                        }
                    }
                } else if (k < 48) {
                    float w = std::pow(0.92f, static_cast<float>(k)) * (is_tx ? 1.8f : 1.0f);
                    int64_t a0 = at_ptr[hid], a1 = at_ptr[hid + 1];
                    for (int64_t j = a0; j < a1; ++j) {
                        int32_t tf = at_tf[j];
                        if (sim_rec[tf] == 0.0f && sim_dir[tf] == 0.0f) t_rec.push_back(tf);
                        uint8_t hp = at_pos[j];
                        if (hp > max_hpos[tf]) max_hpos[tf] = hp;
                        sim_dir[tf] += w * at_tw[j];
                    }
                }

                // TX-only query (all high-intent contacts/favorites in history!)
                if (is_tx) {
                    float wt = std::pow(0.96f, static_cast<float>(std::min<int64_t>(k, 120)));
                    int64_t a0 = at_ptr[hid], a1 = at_ptr[hid + 1];
                    if (a1 > a0) {
                        n_tx2 += wt * wt;
                        for (int64_t j = a0; j < a1; ++j) {
                            int32_t tf = at_tf[j];
                            if (sim_tx[tf] == 0.0f) t_tx.push_back(tf);
                            sim_tx[tf] += wt * at_tw[j];
                        }
                    }
                }

                // Session-24 query (top-24 query hist -> train recent-24 ONLY!)
                if (k < 24) {
                    float ws = std::pow(0.88f, static_cast<float>(k)) * (is_tx ? 1.8f : 1.0f);
                    int64_t a0 = a24_ptr[hid], a1 = a24_ptr[hid + 1];
                    if (a1 > a0) {
                        n_s24_2 += ws * ws;
                        for (int64_t j = a0; j < a1; ++j) {
                            int32_t tf = a24_tf[j];
                            if (sim_s24[tf] == 0.0f) t_s24.push_back(tf);
                            sim_s24[tf] += ws * a24_tw[j];
                        }
                    }
                }
            }

            // 2. Slate-Coherence scatter: all candidates in feed q -> train hist!
            float n_sl2 = 0.0f;
            for (int64_t r = cs; r < ce; ++r) {
                int32_t cid = q_cid[r];
                if (cid < 0) continue;
                int64_t p0 = bh_ptr[cid], p1 = bh_ptr[cid + 1];
                if (p1 <= p0) continue;
                n_sl2 += 1.0f;
                for (int64_t j = p0; j < p1; ++j) {
                    int32_t tf = bh_tf[j];
                    if (sim_slate[tf] == 0.0f) t_slate.push_back(tf);
                    sim_slate[tf] += bh_tw[j];
                }
            }

            float n_rec = std::sqrt(n_rec2) + 1e-6f;
            float n_tx  = std::sqrt(n_tx2)  + 1e-6f;
            float n_s24 = std::sqrt(n_s24_2) + 1e-6f;
            float n_sl  = std::sqrt(std::max(n_sl2 - 1.0f, 1.0f));

            // 3. Gather non-category features for every candidate!
            for (int64_t r = cs; r < ce; ++r) {
                int32_t cid = q_cid[r];
                if (cid < 0) continue;
                float* o = out + r * 16;

                int64_t p0 = bh_ptr[cid], p1 = bh_ptr[cid + 1];
                float deg_h = static_cast<float>(p1 - p0);
                float r_lin = 0.0f, r_sq = 0.0f, r_mx = 0.0f;
                float tx_lin = 0.0f, tx_mx = 0.0f;
                float dir_lin = 0.0f;
                float sl_lin = 0.0f;
                for (int64_t j = p0; j < p1; ++j) {
                    int32_t tf = bh_tf[j];
                    float sr = sim_rec[tf];
                    if (sr > 0.0f) {
                        r_lin += sr;
                        r_sq += sr * sr;
                        if (sr > r_mx) r_mx = sr;
                    }
                    float st = sim_tx[tf];
                    if (st > 0.0f) {
                        tx_lin += st;
                        if (st > tx_mx) tx_mx = st;
                    }
                    // Directional: cand c appeared MORE RECENTLY (bh_pos < max_hpos) than query item h in tf!
                    float sd = sim_dir[tf];
                    if (sd > 0.0f && bh_pos[j] < max_hpos[tf]) {
                        dir_lin += sd;
                    }
                    // Slate coherence LOO: subtract self contribution bh_tw[j]!
                    float ss = sim_slate[tf] - bh_tw[j];
                    if (ss > 0.0f) sl_lin += ss;
                }

                // Session-24 gather
                int64_t q0 = b24_ptr[cid], q1 = b24_ptr[cid + 1];
                float deg_24 = static_cast<float>(q1 - q0);
                float s24_lin = 0.0f, s24_mx = 0.0f;
                for (int64_t j = q0; j < q1; ++j) {
                    float s = sim_s24[b24_tf[j]];
                    if (s > 0.0f) {
                        s24_lin += s;
                        if (s > s24_mx) s24_mx = s;
                    }
                }

                o[0]  = std::log1p(r_lin);
                o[1]  = std::log1p(r_sq);
                o[2]  = std::log1p(500.0f * r_lin / (n_rec * std::sqrt(deg_h + 4.0f) + 1e-4f));
                o[3]  = std::log1p(r_mx);
                o[4]  = std::log1p(tx_lin);
                o[5]  = std::log1p(500.0f * tx_lin / (n_tx * std::sqrt(deg_h + 4.0f) + 1e-4f));
                o[6]  = std::log1p(tx_mx);
                o[10] = std::log1p(s24_lin);
                o[11] = std::log1p(500.0f * s24_lin / (n_s24 * std::sqrt(deg_24 + 4.0f) + 1e-4f));
                o[12] = std::log1p(s24_mx);
                o[13] = std::log1p(dir_lin);
                o[14] = std::log1p(500.0f * dir_lin / (n_rec * std::sqrt(deg_h + 4.0f) + 1e-4f));
                o[15] = std::log1p(500.0f * sl_lin / (n_sl * std::sqrt(deg_h + 4.0f) + 1e-4f));
            }

            // Clear primary buffers
            for (int32_t tf : t_rec)   { sim_rec[tf] = 0.0f; sim_dir[tf] = 0.0f; max_hpos[tf] = 0; }
            for (int32_t tf : t_tx)    sim_tx[tf] = 0.0f;
            for (int32_t tf : t_s24)   sim_s24[tf] = 0.0f;
            for (int32_t tf : t_slate) sim_slate[tf] = 0.0f;
            t_rec.clear(); t_tx.clear(); t_s24.clear(); t_slate.clear();

            // 4. Same-Category Restricted Graph KNN (loop over unique positive categories in candidates that also exist in history!)
            uint64_t cat_mask_c = 0, cat_mask_h = 0;
            for (int64_t r = cs; r < ce; ++r) if (q_ccat[r] > 0 && q_ccat[r] < 64) cat_mask_c |= (1ULL << q_ccat[r]);
            for (int64_t p = hs; p < he; ++p) if (q_hcat[p] > 0 && q_hcat[p] < 64) cat_mask_h |= (1ULL << q_hcat[p]);
            uint64_t shared = cat_mask_c & cat_mask_h;
            while (shared) {
                int cat = __builtin_ctzll(shared);
                shared &= (shared - 1);
                float nc2 = 0.0f;
                for (int64_t k = 0; k < std::min<int64_t>(h_len, 128); ++k) {
                    int64_t p = hs + k;
                    if (q_hcat[p] != cat) continue;
                    int32_t hid = q_hid[p];
                    if (hid < 0) continue;
                    float wc = std::pow(0.94f, static_cast<float>(k)) * ((q_htype[p] != 1) ? 1.8f : 1.0f);
                    int64_t a0 = at_ptr[hid], a1 = at_ptr[hid + 1];
                    if (a1 > a0) {
                        nc2 += wc * wc;
                        for (int64_t j = a0; j < a1; ++j) {
                            int32_t tf = at_tf[j];
                            if (sim_cat[tf] == 0.0f) t_cat.push_back(tf);
                            sim_cat[tf] += wc * at_tw[j];
                        }
                    }
                }
                if (!t_cat.empty()) {
                    float nc = std::sqrt(nc2) + 1e-6f;
                    for (int64_t r = cs; r < ce; ++r) {
                        if (q_ccat[r] != cat) continue;
                        int32_t cid = q_cid[r];
                        if (cid < 0) continue;
                        int64_t p0 = bh_ptr[cid], p1 = bh_ptr[cid + 1];
                        float deg_h = static_cast<float>(p1 - p0);
                        float cl = 0.0f, cmx = 0.0f;
                        for (int64_t j = p0; j < p1; ++j) {
                            float s = sim_cat[bh_tf[j]];
                            if (s > 0.0f) {
                                cl += s;
                                if (s > cmx) cmx = s;
                            }
                        }
                        float* o = out + r * 16;
                        o[7] = std::log1p(cl);
                        o[8] = std::log1p(500.0f * cl / (nc * std::sqrt(deg_h + 4.0f) + 1e-4f));
                        o[9] = std::log1p(cmx);
                    }
                    for (int32_t tf : t_cat) sim_cat[tf] = 0.0f;
                    t_cat.clear();
                }
            }
        }
    }
}

}  // extern "C"
