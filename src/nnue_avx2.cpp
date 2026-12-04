#include "nnue_kernels.hpp"

#include <bit>
#include <immintrin.h>

namespace sg::nnue {
namespace {

// Widen every int16 column to int32 before updating. No saturating 16-bit
// arithmetic: captures and liberty changes may touch hundreds of Go features.
inline void change_column(int32_t* dest, const int16_t* removed,
                          const int16_t* added) noexcept {
    for (int j = 0; j < Half; j += 8) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dest + j));
        if (removed) {
            auto w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(removed + j));
            v = _mm256_sub_epi32(v, _mm256_cvtepi16_epi32(w));
        }
        if (added) {
            auto w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(added + j));
            v = _mm256_add_epi32(v, _mm256_cvtepi16_epi32(w));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest + j), v);
    }
}

inline void change(Accumulator& acc, const int16_t* weights, int p,
                   int old, int fresh) noexcept {
    for (int view = 0; view < 2; ++view) {
        const auto* remove = old ? weights + (p * 8 + ((old - 1 + 4 * view) & 7)) * Half : nullptr;
        const auto* add = fresh ? weights + (p * 8 + ((fresh - 1 + 4 * view) & 7)) * Half : nullptr;
        change_column(acc.a[view].data(), remove, add);
    }
}

// Each vector lane is a different output neuron. Iteration order within a
// neuron is unchanged from scalar SGNNUE01. No approximate quantization or FMA.
template<int Count, int Stride>
inline void affine_tile(const float* input, const float* packed,
                        const float* bias, float* out, int block) noexcept {
    __m256 a = _mm256_loadu_ps(bias + block);
    __m256 b = _mm256_loadu_ps(bias + block + 8);
    for (int j = 0; j < Count; ++j) {
        if (input[j] == 0.0f) continue;
        const __m256 x = _mm256_set1_ps(input[j]);
        const float* w = packed + j * Stride + block;
        a = _mm256_add_ps(a, _mm256_mul_ps(x, _mm256_loadu_ps(w)));
        b = _mm256_add_ps(b, _mm256_mul_ps(x, _mm256_loadu_ps(w + 8)));
    }
    _mm256_storeu_ps(out + block, a);
    _mm256_storeu_ps(out + block + 8, b);
}

} // namespace

void update_avx2(Accumulator& acc, const int16_t* weights,
                 const uint8_t* before, const uint8_t* after) noexcept {
    int p = 0;
    for (; p + 32 <= BoardPoints; p += 32) {
        const auto old = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(before + p));
        const auto fresh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(after + p));
        uint32_t changed = ~uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(old, fresh)));
        while (changed) {
            const int q = p + int(std::countr_zero(changed));
            change(acc, weights, q, before[q], after[q]);
            changed &= changed - 1;
        }
    }
    for (; p < BoardPoints; ++p)
        if (before[p] != after[p]) change(acc, weights, p, before[p], after[p]);
}

void add_local_avx2(Accumulator& acc,const int16_t* weights,int p,uint16_t before,uint16_t after) noexcept {
    unsigned diff=before^after;
    while(diff){
        const int k=int(std::countr_zero(diff));diff&=diff-1;
        const bool plus=(after&(1u<<k))!=0;
        for(int v=0;v<2;++v){
            const auto* w=weights+(p*12+(k+6*v)%12)*Half;
            change_column(acc.a[v].data(),plus?nullptr:w,plus?w:nullptr);
        }
    }
}

void activate_avx2(const Accumulator& acc, int view, float* x) noexcept {
    const auto zero = _mm256_setzero_si256();
    const auto cap = _mm256_set1_epi32(Scale);
    const auto inv = _mm256_set1_ps(1.0f / Scale);
    for (int side = 0; side < 2; ++side) {
        const auto* src = acc.a[side == 0 ? view : 1-view].data();
        for (int j = 0; j < Half; j += 8) {
            auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + j));
            v = _mm256_min_epi32(_mm256_max_epi32(v, zero), cap);
            _mm256_storeu_ps(x + side * Half + j, _mm256_mul_ps(_mm256_cvtepi32_ps(v), inv));
        }
    }
}

void activate_expressive_avx2(const Accumulator& acc,int view,const float* low,const float* high,float* x) noexcept {
    const auto zero=_mm256_setzero_ps(),one=_mm256_set1_ps(1),neg=_mm256_set1_ps(-3),three=_mm256_set1_ps(3);
    const auto inv=_mm256_set1_ps(1.0f/Scale);
    for(int side=0;side<2;++side){
        const auto* src=acc.a[side==0?view:1-view].data();
        for(int j=0;j<Half;j+=8){
            auto raw=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j))),inv);
            auto core=_mm256_min_ps(_mm256_max_ps(raw,zero),one);
            auto l=_mm256_max_ps(_mm256_min_ps(raw,zero),neg);
            auto h=_mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(raw,one),zero),three);
            auto z=_mm256_add_ps(_mm256_add_ps(core,_mm256_mul_ps(l,_mm256_loadu_ps(low+j))),_mm256_mul_ps(h,_mm256_loadu_ps(high+j)));
            _mm256_storeu_ps(x+side*Half+j,z);
        }
    }
}
void residual_avx2(const float* x,const float* w1,const float* b1,const float* w2,const float* b2,float* out) noexcept {
    alignas(32) float r[Residual]{},delta[Hidden]{};
    for(int b=0;b<Residual;b+=16)affine_tile<Hidden,Residual>(x,w1,b1,r,b);
    const auto zero=_mm256_setzero_ps(),one=_mm256_set1_ps(1),neg=_mm256_set1_ps(-1);
    for(int j=0;j<Residual;j+=8)_mm256_storeu_ps(r+j,_mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(r+j),zero),one));
    for(int b=0;b<Hidden;b+=16)affine_tile<Residual,Hidden>(r,w2,b2,delta,b);
    for(int j=0;j<Hidden;j+=8){
        auto d=_mm256_min_ps(_mm256_max_ps(_mm256_loadu_ps(delta+j),neg),one);
        _mm256_storeu_ps(out+j,_mm256_add_ps(_mm256_loadu_ps(x+j),d));
    }
}

void hidden_avx2(const float* x, const float* packed, const float* bias,
                 float* z) noexcept {
    for (int block = 0; block < Hidden; block += 16)
        affine_tile<Inputs, Hidden>(x, packed, bias, z, block);
    const auto zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    for (int j = 0; j < Hidden; j += 8) {
        const auto v = _mm256_loadu_ps(z + j);
        _mm256_storeu_ps(z + j, _mm256_min_ps(_mm256_max_ps(v, zero), one));
    }
}

void policy_avx2(const float* z, const float* packed, const float* paddedBias,
                 const uint8_t* occupancy, float* out) noexcept {
    alignas(32) float temp[MovePad]{};
    for (int block = 0; block < MovePad; block += 16) {
        // Last block contains pass and padded outputs, always relevant.
        if (occupancy && block + 16 <= BoardPoints) {
            auto cells = _mm_loadu_si128(reinterpret_cast<const __m128i*>(occupancy + block));
            if (_mm_movemask_epi8(_mm_cmpeq_epi8(cells, _mm_setzero_si128())) == 0) continue;
        }
        affine_tile<Hidden, MovePad>(z, packed, paddedBias, temp, block);
    }
    for (int p = 0; p < Moves; ++p)
        out[p] = (!occupancy || p == BoardPoints || !occupancy[p]) ? temp[p] : 0.0f;
}

} // namespace sg::nnue
