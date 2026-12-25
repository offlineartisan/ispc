#pragma once

// Self-contained C++17 AVX2+FMA backport of the 2x-unrolled `ispc_exp_f32`
// kernel (Cody-Waite range reduction + degree-5 Horner polynomial +
// split-exponent `pow2i`).
//
// NOTE: Rattle formal proofs cover ONLY `rattle_opt/src/lib.rt`, not this
// C++ backport.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>

namespace ispc_backport {

namespace detail {

constexpr float kInvLn2 = 1.4426950408889634f;
constexpr float kNegLn2Hi = -0.693145751953125f;
constexpr float kNegLn2Lo = -1.428606765330187e-6f;
constexpr float kExpC0 = 0.5f;
constexpr float kExpC1 = 0.1666666716337204f;
constexpr float kExpC2 = 0.041666485369205475f;
constexpr float kExpC3 = 0.008333360776305199f;
constexpr float kExpC4 = 0.0013930435525253415f;
constexpr float kExpC5 = 0.00019852761761285365f;

constexpr float kMagicF32 = 12582912.0f;
constexpr int32_t kMagicI32 = 0x4b400000;

constexpr float kLoClamp = -87.3f;
constexpr float kHiClamp = 88.7f;

inline float pow2i_scalar(int32_t e) noexcept {
    uint32_t bits = static_cast<uint32_t>(e + 127) << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float ispc_exp_scalar(float x) noexcept {
    if (x < kLoClamp) {
        return 0.0f;
    }
    if (x > kHiClamp) {
        return std::numeric_limits<float>::infinity();
    }
    float q = std::nearbyint(x * kInvLn2);
    float r = std::fma(q, kNegLn2Lo, std::fma(q, kNegLn2Hi, x));
    float p = std::fma(kExpC5, r, kExpC4);
    p = std::fma(p, r, kExpC3);
    p = std::fma(p, r, kExpC2);
    p = std::fma(p, r, kExpC1);
    p = std::fma(p, r, kExpC0);
    p = std::fma(p, r, 1.0f);
    p = std::fma(p, r, 1.0f);

    int32_t qi = static_cast<int32_t>(q);
    int32_t e1 = qi >> 1;
    int32_t e2 = qi - e1;
    return (p * pow2i_scalar(e1)) * pow2i_scalar(e2);
}

#if defined(__AVX2__) && defined(__FMA__)

inline __m256 pow2i_f32x8(__m256i e) noexcept {
    __m256i biased = _mm256_add_epi32(e, _mm256_set1_epi32(127));
    __m256i bits = _mm256_slli_epi32(biased, 23);
    return _mm256_castsi256_ps(bits);
}

inline __m256 ispc_exp_f32x8(__m256 x) noexcept {
    const __m256 lo = _mm256_set1_ps(kLoClamp);
    const __m256 hi = _mm256_set1_ps(kHiClamp);
    const __m256 inv_ln2 = _mm256_set1_ps(kInvLn2);
    const __m256 magic_f = _mm256_set1_ps(kMagicF32);
    const __m256i magic_i = _mm256_set1_epi32(kMagicI32);
    const __m256 neg_ln2_hi = _mm256_set1_ps(kNegLn2Hi);
    const __m256 neg_ln2_lo = _mm256_set1_ps(kNegLn2Lo);
    const __m256 one = _mm256_set1_ps(1.0f);

    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    // Round to nearest integer via magic-number bias.
    __m256 q_magic = _mm256_fmadd_ps(xc, inv_ln2, magic_f);
    __m256 q = _mm256_sub_ps(q_magic, magic_f);
    __m256i qi = _mm256_sub_epi32(_mm256_castps_si256(q_magic), magic_i);

    // Cody-Waite range reduction.
    __m256 t = _mm256_fmadd_ps(q, neg_ln2_hi, xc);
    __m256 r = _mm256_fmadd_ps(q, neg_ln2_lo, t);

    // Degree-5 Horner polynomial on [-ln(2)/2, ln(2)/2].
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(kExpC5), r, _mm256_set1_ps(kExpC4));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(kExpC3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(kExpC2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(kExpC1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(kExpC0));
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    // Split-exponent scaling: 2^qi = 2^e1 * 2^e2.
    __m256i e1 = _mm256_srai_epi32(qi, 1);
    __m256i e2 = _mm256_sub_epi32(qi, e1);
    __m256 y = _mm256_mul_ps(_mm256_mul_ps(p, pow2i_f32x8(e1)), pow2i_f32x8(e2));

    // Underflow / overflow / NaN handling.
    __m256 under = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    __m256 over = _mm256_cmp_ps(x, hi, _CMP_GT_OQ);
    __m256 y0 = _mm256_blendv_ps(y, _mm256_setzero_ps(), under);
    __m256 res = _mm256_blendv_ps(
        y0, _mm256_set1_ps(std::numeric_limits<float>::infinity()), over);
    return _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

#endif  // defined(__AVX2__) && defined(__FMA__)

}  // namespace detail

inline void ispc_exp_f32(const float* __restrict__ inp,
                         float* __restrict__ out,
                         size_t n) noexcept {
    size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::ispc_exp_f32x8(v0);
        __m256 y1 = detail::ispc_exp_f32x8(v1);
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        __m256 y = detail::ispc_exp_f32x8(v);
        _mm256_storeu_ps(out + i, y);
    }
#endif
    for (; i < n; ++i) {
        out[i] = detail::ispc_exp_scalar(inp[i]);
    }
}

}  // namespace ispc_backport
