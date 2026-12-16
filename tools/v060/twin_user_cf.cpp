// Exact Non-Linear Twin-User Collaborative Filtering (UserCF-12) over ALL 3.19M Users!
// Compile: g++ -O3 -fopenmp -march=native -shared -fPIC twin_user_cf.cpp -o lib_twin_user_cf.so
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <omp.h>

extern "C" {

void compute_twin_user_cf(
    // Query split (val or test)
    int64_t n_qfeeds,
    const int64_t* q_co,        // [n_qfeeds + 1] candidate offsets
    const int32_t* q_ciid,      // [n_qcand] candidate vocab idx (-1 if OOV)
    const int8_t*  q_ccat,      // [n_qcand] candidate category_id
    const int64_t* q_ho,        // [n_qfeeds + 1] query history offsets
    const int32_t* q_hiid,      // [n_qhist] query history vocab idx (-1 if OOV)
    const int32_t* q_uid,       // [n_qfeeds] query user_id (0 = anon)
    const int32_t* q_ts,        // [n_qfeeds] query timestamp
    // Source users database (latest train users + val/test users)
    int64_t n_src,
    const int64_t* s_ho,        // [n_src + 1] source history offsets
    const int32_t* s_hiid,      // [n_shist] source history vocab idx (0..n_vocab-1)
    const int8_t*  s_hcat,      // [n_shist] source history category_id
    const int8_t*  s_hes,       // [n_shist] source history event_source
    const int8_t*  s_het,       // [n_shist] source history event_type
    const int32_t* s_uid,       // [n_src] source user_id
    const int32_t* s_ts,        // [n_src] source timestamp
    const float*   s_rec,       // [n_src] source temporal recency weight
    const uint8_t* s_is_vt,     // [n_src] 1 if source is from val/test (Sep-28/29 fresh!)
    const float*   s_inv_sqrt,  // [n_src] 1 / sqrt(len(H_s) + 4)
    // Inverted index: item vocab idx -> list of source user indices
    int64_t n_vocab,
    const int64_t* inv_ptr,     // [n_vocab + 1]
    const int32_t* inv_src,     // [nnz] source user id
    const float*   item_idf,    // [n_vocab] log(N / (df + 5))
    const float*   item_df_inv, // [n_vocab] 1 / (sqrt(df) + 2)
    // Output [n_qcand, 12]
    float* out12,
    int max_q_hist,             // e.g. 48 most recent history items
    int max_postings,           // skip mega-hub items with df > max_postings (e.g. 6000)
    int top_k_twins,            // e.g. 160 sharpest twin users
    int causal_vt,              // if 1, require s_ts < q_ts for val/test sources
    int threads
) {
    if (threads > 0) omp_set_num_threads(threads);

    #pragma omp parallel
    {
        // Thread-local sparse accumulator over source users (zero allocation per feed!)
        std::vector<float> acc_sim(n_src, 0.0f);
        std::vector<uint16_t> acc_ov(n_src, 0);
        std::vector<int32_t> touched;
        touched.reserve(32768);

        struct Twin {
            int32_t s;
            float sim;
            uint16_t ov;
        };
        std::vector<Twin> twins;
        twins.reserve(top_k_twins + 64);

        // Thread-local candidate hash map (open addressing, size 1024 -> instant O(1)!)
        constexpr int HT_SZ = 2048;
        constexpr int HT_MASK = HT_SZ - 1;
        int32_t ht_key[HT_SZ];
        int32_t ht_val[HT_SZ]; // candidate local index [0..M-1]

        float cat_w[128];
        float cat_es1_w[128];

        #pragma omp for schedule(dynamic, 32)
        for (int64_t f = 0; f < n_qfeeds; ++f) {
            int64_t cs = q_co[f], ce = q_co[f + 1];
            int32_t M = (int32_t)(ce - cs);
            if (M <= 0) continue;
            std::memset(out12 + cs * 12, 0, (size_t)M * 12 * sizeof(float));

            int64_t hs = q_ho[f], he = q_ho[f + 1];
            int32_t H = (int32_t)(he - hs);
            if (H <= 0) continue;

            int32_t qu = q_uid[f];
            int32_t qt = q_ts[f];

            // 1. Walk inverted lists of U's newest max_q_hist history items (storage is newest=0 .. oldest=H-1!)
            touched.clear();
            int32_t lim = std::min(H, max_q_hist);
            // Dedup query history items in tiny local buffer
            int32_t seen_q[64];
            int32_t n_seen = 0;
            for (int32_t k = 0; k < lim; ++k) {
                int32_t vid = q_hiid[hs + k];
                if (vid < 0 || vid >= n_vocab) continue;
                bool dup = false;
                for (int32_t j = 0; j < n_seen; ++j) {
                    if (seen_q[j] == vid) { dup = true; break; }
                }
                if (dup) continue;
                if (n_seen < 64) seen_q[n_seen++] = vid;

                int64_t p0 = inv_ptr[vid], p1 = inv_ptr[vid + 1];
                int64_t deg = p1 - p0;
                if (deg <= 0 || deg > max_postings) continue;

                // Recency weight of query history item k (newest=0 gets 1.0, older decays gently)
                float qw = item_idf[vid] / (1.0f + 0.06f * (float)k);
                for (int64_t p = p0; p < p1; ++p) {
                    int32_t s = inv_src[p];
                    if (acc_ov[s] == 0) touched.push_back(s);
                    acc_sim[s] += qw;
                    acc_ov[s] += 1;
                }
            }

            if (touched.empty()) continue;

            // 2. Filter non-self (and optional causal_vt) + normalize by 1/sqrt(|H_s|+4) -> Top-K Twins!
            twins.clear();
            for (int32_t s : touched) {
                float raw = acc_sim[s];
                uint16_t ov = acc_ov[s];
                acc_sim[s] = 0.0f;
                acc_ov[s] = 0;

                if (qu > 0 && s_uid[s] == qu) continue;
                if (s_is_vt[s]) {
                    if (causal_vt && s_ts[s] >= qt) continue;
                    // For anon feeds (qu==0), avoid exact same timestamp+length self-match!
                    if (qu == 0 && s_ts[s] == qt && (int32_t)(s_ho[s + 1] - s_ho[s]) == H) continue;
                }
                float sim = raw * s_inv_sqrt[s];
                // Tiny bonus for multi-item overlap (>=2 shared items -> true twin!)
                if (ov >= 2) sim *= (1.0f + 0.25f * std::min((int)ov - 1, 5));
                twins.push_back({s, sim, ov});
            }

            if (twins.empty()) continue;
            if ((int)twins.size() > top_k_twins) {
                std::nth_element(twins.begin(), twins.begin() + top_k_twins, twins.end(),
                    [](const Twin& a, const Twin& b) { return a.sim > b.sim; });
                twins.resize(top_k_twins);
            }

            // 3. Build tiny O(1) open-addressing hash map of this feed's candidate items!
            std::memset(ht_key, -1, sizeof(ht_key));
            int32_t n_cand_mapped = 0;
            // Handle duplicate candidate item_ids in a feed safely by storing first + checking fallback?
            // Actually Avito feeds have unique item_ids per feed; still handle cleanly:
            for (int32_t i = 0; i < M; ++i) {
                int32_t cid = q_ciid[cs + i];
                if (cid < 0) continue;
                int hpos = ((uint32_t)cid * 2654435761u) & HT_MASK;
                while (ht_key[hpos] != -1 && ht_key[hpos] != cid) {
                    hpos = (hpos + 1) & HT_MASK;
                }
                if (ht_key[hpos] == -1) {
                    ht_key[hpos] = cid;
                    ht_val[hpos] = i;
                    n_cand_mapped++;
                }
            }

            // 4. Accumulate Non-Linear Twin-User Votes onto candidates AND Twin-Category shares (100% cold coverage!)
            std::memset(cat_w, 0, sizeof(cat_w));
            std::memset(cat_es1_w, 0, sizeof(cat_es1_w));
            float tot_twin_w = 1e-6f;
            float tot_es1_w = 1e-6f;

            for (const Twin& tw : twins) {
                int32_t s = tw.s;
                float sim = tw.sim;
                float p2 = sim * sim;
                float p3 = p2 * sim;
                float rec = s_rec[s];
                uint8_t is_vt = s_is_vt[s];
                uint16_t ov = tw.ov;

                int64_t sh0 = s_ho[s], sh1 = s_ho[s + 1];
                int32_t sh_len = (int32_t)(sh1 - sh0);
                // Track unique categories touched by this twin (bitmask over 128 cats!)
                uint64_t cat_mask_lo = 0, cat_mask_hi = 0;
                uint64_t cat_es1_lo = 0, cat_es1_hi = 0;
                tot_twin_w += p2;

                // Scan twin's history (limit to newest 80 items for laser speed & freshness)
                int32_t s_lim = std::min(sh_len, 80);
                for (int32_t k = 0; k < s_lim; ++k) {
                    int8_t c = s_hcat[sh0 + k];
                    int8_t es = s_hes[sh0 + k];
                    int8_t et = s_het[sh0 + k];
                    if (c >= 0 && c < 64) {
                        cat_mask_lo |= (1ULL << c);
                        if (es == 1) cat_es1_lo |= (1ULL << c);
                    } else if (c >= 64 && c < 128) {
                        cat_mask_hi |= (1ULL << (c - 64));
                        if (es == 1) cat_es1_hi |= (1ULL << (c - 64));
                    }

                    if (n_cand_mapped == 0) continue;
                    int32_t vid = s_hiid[sh0 + k];
                    if (vid < 0) continue;
                    int hpos = ((uint32_t)vid * 2654435761u) & HT_MASK;
                    while (ht_key[hpos] != -1 && ht_key[hpos] != vid) {
                        hpos = (hpos + 1) & HT_MASK;
                    }
                    if (ht_key[hpos] == vid) {
                        int32_t ci = ht_val[hpos];
                        float* dst = out12 + (cs + ci) * 12;
                        float pos_w = 1.0f / (1.0f + 0.05f * (float)k);
                        dst[0] += p2 * pos_w;                    // ucf_score_p2
                        dst[1] += p3 * pos_w;                    // ucf_score_p3
                        if (sim > dst[2]) dst[2] = sim;          // ucf_max_sim
                        if (ov >= 2) dst[3] += 1.0f;             // ucf_cnt_ov2
                        if (es == 1) dst[4] += p2 * pos_w;       // ucf_es1_p2
                        if (et == 1) dst[5] += p2 * pos_w;       // ucf_et1_p2
                        dst[6] += p2 * pos_w * rec;              // ucf_rec_p2
                        if (is_vt) dst[7] += p2 * pos_w;         // ucf_vt_p2
                    }
                }
                for (int c = 0; c < 64; ++c) {
                    if (cat_mask_lo & (1ULL << c)) cat_w[c] += p2;
                    if (cat_es1_lo & (1ULL << c)) { cat_es1_w[c] += p2; tot_es1_w += p2; }
                }
                for (int c = 0; c < 64; ++c) {
                    if (cat_mask_hi & (1ULL << c)) cat_w[64 + c] += p2;
                    if (cat_es1_hi & (1ULL << c)) { cat_es1_w[64 + c] += p2; tot_es1_w += p2; }
                }
            }

            // 5. Log-compress, compute IDF-normalized, feed-relative z-score, and 100%-cold category shares!
            float mean_l = 0.0f;
            for (int32_t i = 0; i < M; ++i) {
                float* dst = out12 + (cs + i) * 12;
                int32_t cid = q_ciid[cs + i];
                float df_i = (cid >= 0 && cid < n_vocab) ? item_df_inv[cid] : 0.0f;
                dst[8] = std::log1p(dst[0] * df_i);              // ucf_norm_p2
                dst[0] = std::log1p(dst[0]);
                dst[1] = std::log1p(dst[1]);
                dst[3] = std::log1p(dst[3]);
                dst[4] = std::log1p(dst[4]);
                dst[5] = std::log1p(dst[5]);
                dst[6] = std::log1p(dst[6]);
                dst[7] = std::log1p(dst[7]);
                mean_l += dst[0];
                int8_t cc = q_ccat[cs + i];
                if (cc >= 0 && cc < 128) {
                    dst[10] = cat_w[cc] / tot_twin_w;            // ucf_cat_share (100% cold!)
                    dst[11] = cat_es1_w[cc] / tot_twin_w;        // ucf_cat_es1   (100% cold!)
                }
            }
            mean_l /= (float)M;
            float var_l = 0.0f;
            for (int32_t i = 0; i < M; ++i) {
                float d = out12[(cs + i) * 12 + 0] - mean_l;
                var_l += d * d;
            }
            float inv_sd = 1.0f / std::sqrt(var_l / (float)M + 1e-4f);
            for (int32_t i = 0; i < M; ++i) {
                out12[(cs + i) * 12 + 9] = (out12[(cs + i) * 12 + 0] - mean_l) * inv_sd;
            }
        }
    }
}

} // extern "C"
