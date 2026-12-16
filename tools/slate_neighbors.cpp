// Exact inverted index over displayed listings. All postings belong to train.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void index_slates(int n, const int* offsets, const int* items, const int16_t* pos,
                             const int8_t* y, const uint8_t* randomized, int* cursor,
                             int* postings, double* totals) {
    for (int f = 0; f < n; ++f) {
        int start = offsets[f], end = offsets[f + 1], size = end - start;
        int lastpos = *std::max_element(pos + start, pos + end);
        int size_bin = (size > 20) + (size > 70) + (size > 150);
        for (int i = start; i < end; ++i) {
            int tail = lastpos - pos[i];
            int place = tail == 0 ? 3 : tail <= 3 ? 2 : pos[i] < 5 ? 0 : 1;
            int tag = 2 * (4 * size_bin + place) + randomized[f];
            postings[cursor[items[i]]++] = (f << 6) | (tag << 1) | y[i];
            totals[tag] += 1;
            totals[32 + tag] += y[i];
        }
    }
}

extern "C" void neighbors(int nq, int nt, const int* qoff, const int* query,
                          const int* quser, const int* tuser, const int* tm,
                          const int* iptr, int vocab, const int* postings, const double* ctr,
                          float* features, int* donors, float* affinity, int top, int threads,
                          const uint8_t* allowed, const int* eligible_counts, int eligible_feeds) {
    constexpr int cols = 19;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<uint16_t> shared(nt, 0);
        std::vector<float> mass(nt, 0);
        std::vector<int> touched;
        std::vector<std::pair<float,int>> candidates;
        #pragma omp for schedule(dynamic,4)
        for (int q = 0; q < nq; ++q) {
            touched.clear();
            candidates.clear();
            int a = qoff[q], b = qoff[q+1];
            for (int i = a; i < b; ++i) {
                int item = query[i];
                if (item < 0 || item >= vocab) continue;
                int lo = iptr[item], hi = iptr[item + 1];
                int occurrences = eligible_counts ? eligible_counts[item] : hi - lo;
                float idf = std::log1p(double(eligible_feeds)/(1 + occurrences));
                for (int j = lo; j < hi; ++j) {
                    int f = postings[j] >> 6;
                    if (j > lo && (postings[j-1] >> 6) == f) continue;
                    if (!allowed[f] || (quser[q] > 0 && quser[q] == tuser[f])) continue;
                    if (!shared[f]++) touched.push_back(f);
                    mass[f] += idf;
                }
            }
            for (int f : touched) {
                if (shared[f] >= 2)
                    candidates.emplace_back(mass[f] / std::sqrt(float(tm[f] + 20)), f);
            }
            int take = std::min(top, int(candidates.size()));
            std::partial_sort(candidates.begin(), candidates.begin() + take, candidates.end(),
                              std::greater<std::pair<float,int>>());
            for (int j = 0; j < take; ++j) {
                int ix = q*top + j;
                donors[ix] = candidates[j].second;
                affinity[ix] = candidates[j].first;
            }
            for (int i = a; i < b; ++i) {
                float* out = features + int64_t(i) * cols;
                int item = query[i];
                if (item < 0 || item >= vocab) continue;
                std::array<double,6> count{}, clicks{}, expected{};
                int max_overlap = 0;
                for (int j = iptr[item]; j < iptr[item+1]; ++j) {
                    int entry = postings[j], f = entry >> 6;
                    while (j + 1 < iptr[item+1] && (postings[j+1] >> 6) == f) {
                        ++j;
                        if (postings[j] & 1) entry = postings[j];
                    }
                    if (!shared[f]) continue;
                    int overlap = shared[f] - 1;
                    max_overlap = std::max(overlap, max_overlap);
                    int tag = (entry >> 1) & 31;
                    double y = entry & 1, p = ctr[tag];
                    double weights[] = {1., double(overlap >= 1), double(overlap >= 2),
                                        double(overlap >= 4), double(overlap >= 1 && (tag & 1)),
                                        std::min(8., overlap / std::sqrt((tm[f]+20.)/80.))};
                    for (int k = 0; k < 6; ++k) {
                        count[k] += weights[k]; clicks[k] += y*weights[k]; expected[k] += p*weights[k];
                    }
                }
                for (int k = 0; k < 6; ++k) {
                    out[3*k] = std::log1p(count[k]);
                    out[3*k+1] = std::log((clicks[k]+1.)/(expected[k]+1.));
                    out[3*k+2] = std::log1p(clicks[k]);
                }
                out[18] = std::log1p(max_overlap);
            }
            for (int f : touched) { shared[f] = 0; mass[f] = 0; }
        }
    }
}
