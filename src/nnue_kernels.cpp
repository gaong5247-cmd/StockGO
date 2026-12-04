#include "nnue_kernels.hpp"

#include <algorithm>
#include <stdexcept>

#if defined(SG_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace sg::nnue {

bool avx2_available() noexcept {
#ifdef SG_HAVE_AVX2
#if defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuidex(registers, 1, 0);
    constexpr int osxsave = 1 << 27, avx = 1 << 28;
    if ((registers[2] & (osxsave | avx)) != (osxsave | avx)) return false;
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#endif
#endif
    return false;
}

Backend choose_backend(std::string_view requested) {
    if (requested == "scalar") return Backend::Scalar;
    if (requested == "auto") return avx2_available() ? Backend::Avx2 : Backend::Scalar;
    if (requested == "avx2") {
        if (!avx2_available()) throw std::runtime_error("AVX2 unavailable on this CPU/build");
        return Backend::Avx2;
    }
    throw std::runtime_error("NNUE backend must be auto, scalar or avx2");
}

const char* name(Backend backend) noexcept {
    return backend == Backend::Avx2 ? "avx2" : "scalar";
}

void update_scalar(Accumulator& acc, const int16_t* weights,
                   const uint8_t* before, const uint8_t* after) noexcept {
    for (int p = 0; p < BoardPoints; ++p) {
        const int old = before[p], fresh = after[p];
        if (old == fresh) continue;
        for (int view = 0; view < 2; ++view) {
            auto* dest = acc.a[view].data();
            if (old) {
                const auto* w = weights + (p * 8 + ((old - 1 + 4 * view) & 7)) * Half;
                for (int j = 0; j < Half; ++j) dest[j] -= w[j];
            }
            if (fresh) {
                const auto* w = weights + (p * 8 + ((fresh - 1 + 4 * view) & 7)) * Half;
                for (int j = 0; j < Half; ++j) dest[j] += w[j];
            }
        }
    }
}

void add_local_scalar(Accumulator& acc,const int16_t* weights,int p,uint16_t before,uint16_t after) noexcept {
    const unsigned diff=before^after;
    for(int k=0;k<12;++k)if(diff&(1u<<k)){
        const int sign=(after&(1u<<k))?1:-1;
        for(int v=0;v<2;++v){
            const auto* w=weights+(p*12+(k+6*v)%12)*Half;
            for(int j=0;j<Half;++j)acc.a[v][j]+=sign*int(w[j]);
        }
    }
}

void activate_scalar(const Accumulator& acc, int view, float* x) noexcept {
    for (int j = 0; j < Half; ++j) {
        x[j] = float(std::clamp(acc.a[view][j], 0, Scale)) / Scale;
        x[Half + j] = float(std::clamp(acc.a[1-view][j], 0, Scale)) / Scale;
    }
}

} // namespace sg::nnue
