// Alternating ridge solves for a sparse continuous attribute matrix.
// Each entity has an intercept and four factors. The other intercept is the
// observation offset, while the other four factors are its regression design.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void solve_rows(int rows, const int32_t* indptr, const int32_t* index,
                           const float* values, const float* other, float* out,
                           float bias_reg, float factor_reg, int threads) {
    constexpr int k = 5;
    #pragma omp parallel for schedule(dynamic,128) num_threads(threads)
    for (int row = 0; row < rows; ++row) {
        double a[k][k] = {}, b[k] = {};
        a[0][0] = bias_reg;
        for (int j=1; j<k; ++j) a[j][j] = factor_reg;
        for (int q=indptr[row]; q<indptr[row+1]; ++q) {
            const float* v = other + int64_t(index[q])*k;
            const double y = values[q] - v[0];
            b[0] += y;
            a[0][0] += 1;
            for (int j=1; j<k; ++j) {
                b[j] += y*v[j];
                a[j][0] += v[j];
                for (int l=1; l<=j; ++l) a[j][l] += double(v[j])*v[l];
            }
        }
        // In-place Cholesky and two triangular solves. The ridge is positive.
        for (int j=0; j<k; ++j) {
            for (int l=0; l<=j; ++l) {
                double v=a[j][l];
                for (int h=0; h<l; ++h) v -= a[j][h]*a[l][h];
                a[j][l] = (j==l) ? std::sqrt(std::max(v,1e-12)) : v/a[l][l];
            }
            for (int l=0; l<j; ++l) b[j] -= a[j][l]*b[l];
            b[j] /= a[j][j];
        }
        auto dest=out+int64_t(row)*k;
        for (int j=k-1; j>=0; --j) {
            for (int l=j+1; l<k; ++l) b[j] -= a[l][j]*b[l];
            b[j] /= a[j][j];
            dest[j] = b[j];
        }
    }
}
