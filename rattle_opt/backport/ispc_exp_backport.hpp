#pragma once

// Self-contained C++17 AVX2+FMA backport of the 2x-unrolled `ispc_exp_f32`
// and fused `ispc_softmax_f32` kernels (Cody-Waite range reduction +
// degree-5 Horner polynomial + split-exponent `pow2i`).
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

inline float hmax_f32x8(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x55));
    return _mm_cvtss_f32(m1);
}

inline float hsum_f32x8(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0x55));
    return _mm_cvtss_f32(s1);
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

// Fused AVX2+FMA Softmax backport.
// NOTE: Rattle formal proofs cover ONLY `rattle_opt/src/lib.rt`, not this C++ backport.
inline void ispc_softmax_f32(const float* __restrict__ inp,
                             float* __restrict__ out,
                             size_t n) noexcept {
    if (n == 0) {
        return;
    }

    // Pass 1: find max(inp)
    float max_val = inp[0];
    size_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 m0 = _mm256_set1_ps(max_val);
    __m256 m1 = m0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        m0 = _mm256_max_ps(m0, v0);
        m1 = _mm256_max_ps(m1, v1);
    }
    __m256 m = _mm256_max_ps(m0, m1);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        m = _mm256_max_ps(m, v);
    }
    max_val = detail::hmax_f32x8(m);
#endif
    for (; i < n; ++i) {
        if (inp[i] > max_val) {
            max_val = inp[i];
        }
    }

    // Pass 2: fused exp(x - max) + sum
    float sum = 0.0f;
    i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vmax = _mm256_set1_ps(max_val);
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::ispc_exp_f32x8(_mm256_sub_ps(v0, vmax));
        __m256 y1 = detail::ispc_exp_f32x8(_mm256_sub_ps(v1, vmax));
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
        s0 = _mm256_add_ps(s0, y0);
        s1 = _mm256_add_ps(s1, y1);
    }
    __m256 s = _mm256_add_ps(s0, s1);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        __m256 y = detail::ispc_exp_f32x8(_mm256_sub_ps(v, vmax));
        _mm256_storeu_ps(out + i, y);
        s = _mm256_add_ps(s, y);
    }
    sum = detail::hsum_f32x8(s);
#endif
    for (; i < n; ++i) {
        float y = detail::ispc_exp_scalar(inp[i] - max_val);
        out[i] = y;
        sum += y;
    }

    // Pass 3: normalize by 1.0 / sum
    const float inv = 1.0f / sum;
    i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 16 <= n; i += 16) {
        __m256 o0 = _mm256_mul_ps(_mm256_loadu_ps(out + i), vinv);
        __m256 o1 = _mm256_mul_ps(_mm256_loadu_ps(out + i + 8), vinv);
        _mm256_storeu_ps(out + i, o0);
        _mm256_storeu_ps(out + i + 8, o1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 o = _mm256_mul_ps(_mm256_loadu_ps(out + i), vinv);
        _mm256_storeu_ps(out + i, o);
    }
#endif
    for (; i < n; ++i) {
        out[i] *= inv;
    }
}

}  // namespace ispc_backport
