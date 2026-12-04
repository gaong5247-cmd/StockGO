#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace sg::nnue {

// SGNNUE01 dimensions. Existing weight files and trainer remain unchanged.
inline constexpr int Features = 361 * 8;
inline constexpr int Half = 128;
inline constexpr int Inputs = 2 * Half + 2;
inline constexpr int Hidden = 64;
inline constexpr int Moves = 362;
inline constexpr int MovePad = 368;
inline constexpr int BoardPoints = 361;
inline constexpr int Scale = 256;
inline constexpr int Residual = 32;

enum class Backend { Scalar, Avx2 };
bool avx2_available() noexcept;
Backend choose_backend(std::string_view requested);
const char* name(Backend backend) noexcept;

// One 32-bit accumulator per perspective. Worst-case absolute 362*32768,
// within signed 32-bit even for a pathological but valid int16 file.
struct alignas(32) Accumulator {
    std::array<std::array<int32_t, Half>, 2> a{};
    std::array<uint16_t, BoardPoints> local{};
};

void update_scalar(Accumulator& acc, const int16_t* weights,
                   const uint8_t* before, const uint8_t* after) noexcept;
void add_local_scalar(Accumulator& acc, const int16_t* weights, int p, uint16_t before, uint16_t after) noexcept;
void activate_scalar(const Accumulator& acc, int view, float* x) noexcept;

#ifdef SG_HAVE_AVX2
void update_avx2(Accumulator& acc, const int16_t* weights,
                 const uint8_t* before, const uint8_t* after) noexcept;
void add_local_avx2(Accumulator& acc, const int16_t* weights, int p, uint16_t before, uint16_t after) noexcept;
void activate_avx2(const Accumulator& acc, int view, float* x) noexcept;
void activate_expressive_avx2(const Accumulator& acc,int view,const float* low,const float* high,float* x) noexcept;
void residual_avx2(const float* x,const float* w1,const float* b1,const float* w2,const float* b2,float* out) noexcept;
void hidden_avx2(const float* x, const float* packed, const float* bias,
                 float* z) noexcept;
// Null occupancy means return every policy logit. Otherwise skip occupied
// blocks; the caller never considers these entries as move candidates.
void policy_avx2(const float* z, const float* packed, const float* paddedBias,
                 const uint8_t* occupancy, float* out) noexcept;
#endif

} // namespace sg::nnue
