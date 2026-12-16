// Test exchangeability of the original display order against a within-feed permutation.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

extern "C" void fingerprint(int n, const int* offsets, const int16_t* pos,
                            const float* values, const int* group, const int* seeds,
                            float* obs, float* shuffled, int threads) {
    constexpr int vars=8, cats=5, dim=vars*3+cats*7, lags[]={1,2,3,4,6,8,12};
    #pragma omp parallel for num_threads(threads) schedule(dynamic,64)
    for (int f=0; f<n; ++f) {
        int start=offsets[f], size=offsets[f+1]-start;
        std::vector<int> order(size), random(size), count(size);
        std::iota(order.begin(),order.end(),start);
        std::sort(order.begin(),order.end(),[&](int i,int j){return pos[i]<pos[j];});
        random=order;
        std::mt19937 rng(static_cast<uint32_t>(seeds[f])^0x3579aff1U);
        std::shuffle(random.begin(),random.end(),rng);
        for(int k=0;k<vars;++k) {
            double sum=0, sum2=0;
            for(int i=start;i<start+size;++i) {
                double v=values[i*vars+k]; sum+=v; sum2+=v*v;
            }
            double mean=sum/size, var=std::max(1e-12,sum2/size-mean*mean);
            for(int arm=0;arm<2;++arm) {
                const auto& ix=arm ? random : order;
                float* out=(arm ? shuffled : obs)+int64_t(f)*dim+3*k;
                double trend=0, head=0, serial=0, prev=0;
                int top=std::min(8,std::max(1,size/4));
                for(int j=0;j<size;++j) {
                    double v=values[ix[j]*vars+k]-mean;
                    trend+=v*(j-.5*(size-1));
                    if(j<top) head+=v;
                    if(j) serial+=v*prev;
                    prev=v;
                }
                out[0]=trend/std::sqrt(var*size*(size*size-1.)/12.);
                out[1]=head/std::sqrt(var*top*(size-top)/(size-1.));
                out[2]=(serial/var+1.)/std::sqrt(size-1.);
            }
        }
        for(int k=0;k<cats;++k) {
            for(int j=0;j<size;++j) count[j]=group[(start+j)*cats+k];
            std::sort(count.begin(),count.end());
            double pairs=0;
            for(int j=0;j<size;) {
                int end=j+1;
                while(end<size && count[j]==count[end]) ++end;
                pairs+=double(end-j)*(end-j-1);
                j=end;
            }
            double prior=pairs/(size*(size-1.));
            for(int arm=0;arm<2;++arm) {
                const auto& ix=arm ? random : order;
                float* out=(arm ? shuffled : obs)+int64_t(f)*dim+vars*3+7*k;
                for(int z=0;z<7;++z) {
                    int lag=lags[z], trials=std::max(0,size-lag), hits=0;
                    for(int j=lag;j<size;++j) hits+=group[ix[j]*cats+k]==group[ix[j-lag]*cats+k];
                    out[z]=(hits-trials*prior)/std::sqrt(1+trials*prior*(1-prior));
                }
            }
        }
    }
}
