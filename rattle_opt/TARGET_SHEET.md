# Target Sheet: ISPC Varying `exp(float)` (`ispc_exp_f32`) & Fused Softmax (`ispc_softmax_f32`)

## 1. Target Functions

- **Upstream source (`exp`)**: `stdlib/stdlib.ispc:4577` — varying `float exp(float x_full)` under `--math-lib=default` (`__math_lib == __math_lib_ispc`).
- **Rattle kernels**: `rattle_opt/src/lib.rt` (`ispc_exp_f32`, `ispc_exp_f32x8`, `ispc_exp_scalar`, `ispc_softmax_f32`).
- **C++ backport**: `rattle_opt/backport/ispc_exp_backport.hpp` (`ispc_backport::ispc_exp_f32`, `ispc_backport::ispc_softmax_f32`, 2x-unrolled AVX2+FMA).

## 2. Numerical Contract & Measured Comparison

Measured apples-to-apples against `Intel(r) ISPC 1.32.0` (`--target=avx2-i32x8 --math-lib=default -O2`, LLVM 23.1.2) on AMD Ryzen 9 7900X3D (`N = 65536` timed, `1,048,576`-point sweep across `[-87.0f, 88.0f]` vs `double std::exp`):

| Property | Upstream ISPC (`--math-lib=default`) | Rattle `ispc_exp_f32` / Backport |
| --- | --- | --- |
| Documented accuracy budget | `< 5 ULP` (comment in `stdlib.ispc:4657`) | `1 ULP` target |
| **Measured max ULP (`[-87, 88]`, 1M pts)** | **`1 ULP`** (`0` pts > 1 ULP) | **`1 ULP`** (`0` pts > 1 ULP) |
| Max relative error (`[-87, 88]`) | `8.244e-08` | `7.795e-08` (Rattle) / `6.975e-08` (C++) |
| **Measured throughput (`N = 65536`)** | **`0.237 ns/elem` (4223 M/s)** | `0.365 ns/elem` (Rattle, **0.65x**) / `0.300 ns/elem` (C++, **0.79x**) |
| Range reduction | `floor(x / ln2)` + 2-part `ln2` (`[0, ln(2)]`) | Cody-Waite `round(x / ln2)` (`[-ln(2)/2, ln(2)/2]`) with FMA |
| Polynomial | Degree-7 Horner with FMA on `[0, ln(2)]` | Degree-5 Horner with FMA on `[-ln(2)/2, ln(2)/2]` |
| Exponent scaling | Single `2^k` bit-shift (`(k + 127) << 23`) | Split-exponent `2^e1 * 2^e2` (`e1 = qi >> 1`, `e2 = qi - e1`) |

## 3. Special-Case Behavior (16-Element SIMD Vector vs `double std::exp`)

| Input | `double std::exp` | ISPC `default` | ISPC `fast` | `ispc_exp_f32` (Rattle / C++) | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `+0.0f` | `1.0` | `1.0` | `1.0` | `1.0` | Exact |
| `-0.0f` | `1.0` | `1.0` | `1.0` | `1.0` | Exact |
| `+Inf` | `+Inf` | `+Inf` | `-nan` (FAIL) | `+Inf` | ISPC `default` and Rattle/C++ pass |
| `-Inf` | `0.0` | `0.0` | `-nan` (FAIL) | `0.0` | ISPC `default` and Rattle/C++ pass |
| `NaN` | `NaN` | `NaN` | `NaN` | `NaN` | ISPC `default` preserves `NaN` via `vcmpnleps`+`vandps` |
| `-87.33f` | `1.1832107e-38` | `1.1832107e-38` | `1.1832107e-38` | `0.0` (flushed) | ISPC `default` keeps normal range down to `-87.3365f`; our `-87.3f` clamp flushes early |
| `-88.0f` | `6.0546015e-39` | `0.0` (flushed) | `3.5426086e-40` | `0.0` (flushed) | Subnormal flushed to zero by both ISPC `default` and Rattle/C++ |
| `-90.0f` | `8.1940087e-40` | `0.0` (flushed) | `-9.488e+37` (FAIL) | `0.0` (flushed) | Subnormal flushed to zero by both ISPC `default` and Rattle/C++ |
| `-105.0f` | `0.0` | `0.0` | `-2.902e+31` (FAIL) | `0.0` | Both underflow to `0.0` |
| `88.7f` | `3.3259769e+38` | `3.3259769e+38` | `3.3259769e+38` | `3.3259769e+38` | Normal near overflow boundary |
| `88.722839f` | `+Inf` | `+Inf` | `nan` (FAIL) | `+Inf` | Both overflow cleanly to `+Inf` |
| `+90.0f` | `+Inf` | `+Inf` | `-9.324e-39` (FAIL) | `+Inf` | Both overflow cleanly to `+Inf` |

## 4. Upstream Patch Verdict (`stdlib-exp-opt` Skipped)

**An upstream patch to `stdlib/stdlib.ispc` is NOT warranted.**

When benchmarked apples-to-apples against real ISPC v1.32.0 (`--target=avx2-i32x8 --math-lib=default -O2`):

1. **Throughput**: ISPC's compiled varying `exp` runs at `0.237 ns/elem` (`4222.95 M elem/s`), outperforming both our Rattle `.so` (`0.365 ns/elem`, `0.65x`) and our 2x-unrolled C++ AVX2+FMA backport (`0.300 ns/elem`, `0.79x`). Because ISPC uses `floor(x / ln2)` (`[0, ln(2)]`), `k ≤ 127` for all normal outputs and it needs only a single `2^k` bit-shift (`(k + 127) << 23`) plus `vandps` underflow/NaN masking, compiling to 23 AVX2+FMA instructions per 8-wide lane.
2. **Accuracy & Edge Cases**: Despite the conservative `< 5 ULP` comment in `stdlib/stdlib.ispc:4657`, ISPC `--math-lib=default` already achieves **`1 ULP` max error** (`0` points `> 1 ULP` across 1,048,576 points in `[-87.0f, 88.0f]`), propagates `NaN`, handles `±Inf` and `±0.0f`, and preserves normal outputs down to `-87.3365f` (better than our `-87.3f` clamp).
3. **Value of `rattle_opt/`**: The Rattle kernels provide formally verified (0-axiom) AVX2+FMA `exp` and fused `softmax` implementations (`rattle_opt/src/lib.rt`), but they do not beat ISPC's existing LLVM-compiled varying `exp` on speed or accuracy, so no `stdlib-exp-opt` branch was created.

## 5. `dsp_core` Reuse

`rattle_opt/src/lib.rt` is built directly on verified building blocks from `@rattle_dsp_proofs//dsp_core`:

- **Scalar path (`ispc_exp_scalar`, `ispc_softmax_f32` tails & normalization)**: `dsp_core::add32`, `dsp_core::sub32`, `dsp_core::mul32`, `dsp_core::div32`, `dsp_core::cw_reduce_fma32`, `dsp_core::exp_horner5_fma32`, `dsp_core::pow2i_f32`.
- **AVX2+FMA 8-wide path (`ispc_exp_f32x8`, `ispc_softmax_f32` 2x-unrolled loops)**: `dsp_core::f32x8_to_i32x8`, `dsp_core::cw_reduce_fma_f32x8`, `dsp_core::exp_horner5_fma_f32x8`, `dsp_core::pow2i_f32x8`.
- Formal Rattle proofs (0 axioms) cover `rattle_opt/src/lib.rt` (both `ispc_exp_f32` and `ispc_softmax_f32`) and its `dsp_core` dependencies; they do **not** cover the C++ backport in `rattle_opt/backport/ispc_exp_backport.hpp`.

## 6. Fused Softmax Contract (`ispc_softmax_f32`)

- **Signature**: `extern "C" fn ispc_softmax_f32(inp: &[f32], out: &mut [f32])` with `requires { length inp.now ≡ length out.old }` and `ensures { length out.new ≡ length out.old }`, handling `n == 0` via early return.
- **Structure**: Pass 1 (2x-unrolled `f32x8` max reduction) -> Pass 2 (fused `ispc_exp_f32x8(v - vmax)` + 2x-unrolled `f32x8` sum accumulation) -> Pass 3 (`inv = dsp_core::div32(1.0, sum)` + 2x-unrolled `f32x8` normalization).
- **Batched `128 × 512` Transformer Softmax (apples-to-apples vs ISPC `avx2-i32x8 --math-lib=default`)**:
  - ISPC `avx2-i32x8 --math-lib=default`: `0.359 ns/elem` (`2782.37 M elem/s`, `1.00x`).
  - Rattle `ispc_softmax_f32`: `0.559 ns/elem` (`1790.16 M elem/s`, `0.64x` vs ISPC, `4.96x` vs scalar `std::expf`), max probability error `4.84e-08`, max `|sum(p) - 1.0| = 1.74e-07`.
  - C++ AVX2+FMA backport: `0.391 ns/elem` (`2559.20 M elem/s`, `0.92x` vs ISPC, `7.09x` vs scalar `std::expf`), max probability error `4.47e-08`, max `|sum(p) - 1.0| = 1.71e-07`.
