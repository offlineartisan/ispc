# Target Sheet: ISPC Varying `exp(float)` (`ispc_exp_f32`) & Fused Softmax (`ispc_softmax_f32`)

## 1. Target Functions

- **Upstream source (`exp`)**: `stdlib/stdlib.ispc:4577` — varying `float exp(float x_full)` under `--math-lib=default` (`__math_lib == __math_lib_ispc`).
- **Rattle kernels**: `rattle_opt/src/lib.rt` (`ispc_exp_f32`, `ispc_exp_f32x8`, `ispc_exp_scalar`, `ispc_softmax_f32`).
- **C++ backport**: `rattle_opt/backport/ispc_exp_backport.hpp` (`ispc_backport::ispc_exp_f32`, `ispc_backport::ispc_softmax_f32`, 2x-unrolled AVX2+FMA).

## 2. Numerical Contract

| Property | Upstream ISPC (`--math-lib=default`) | Rattle `ispc_exp_f32` / Backport |
| --- | --- | --- |
| Accuracy budget | `< 5 ULP` (typical ISPC default math lib) | **1 ULP** max on `[-80.0, 80.0]` (`N = 65536`) |
| Max relative error (`[-80, 80]`) | — | `1.183e-07` |
| Range reduction | `floor(x / ln2)` + 2-part `ln2` | Cody-Waite (`[-ln(2)/2, ln(2)/2]`) with FMA |
| Polynomial | Degree-6 on `[0, ln(2)]` | Degree-5 Horner with FMA on `[-ln(2)/2, ln(2)/2]` |
| Exponent scaling | Single `2^k` bit-shift (`k + 127`) | Split-exponent `2^e1 * 2^e2` (`e1 = qi >> 1`, `e2 = qi - e1`) |

## 3. Special-Case Behavior

Audited via `rattle_opt/backport/test_backport.cpp` (AVX2+FMA path vs `std::expf`):

| Input | `std::expf` | `ispc_exp_f32` (AVX2+FMA) | ULP / Rel Err | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| `+0.0f` | `1.0` | `1.0` | `0` / `0` | PASS | Exact |
| `-0.0f` | `1.0` | `1.0` | `0` / `0` | PASS | Exact |
| `+Inf` | `+Inf` | `+Inf` | `0` / `0` | PASS | `x > 88.7f` selects `+Inf` |
| `-Inf` | `0.0` | `0.0` | `0` / `0` | PASS | `x < -87.3f` selects `0.0` |
| `NaN` | `NaN` | `NaN` | `0` / `0` | PASS | `x.simd_ne(x).select(x, res)` (`_CMP_UNORD_Q` blend in C++) propagates `NaN` |
| `-90.0f` | `8.1940087e-40` (subnormal) | `0.0` | `584744` ULP / `1.0` | FAIL | Flushed to zero below `-87.3f` (upstream ISPC also flushes `k_real <= -127`, i.e. `x <= -88.03f`, to `0.0`) |
| `-104.0f` | `0.0` | `0.0` | `0` / `0` | PASS | Both underflow to `0.0` |

## 4. Honest Baseline Caveat

The current benchmarks in `rattle_opt/BENCHMARK.md` (`bench/bench.cpp` and `backport/test_backport.cpp`) compare the AVX2+FMA kernels against a **scalar C++ `std::exp` / `std::expf` loop** (`-O3 -march=native`).

- **This is a scalar reference, NOT ISPC's real baseline.**
- ISPC's actual baseline is ISPC's own vectorized varying `exp` (`stdlib/stdlib.ispc:4577`, `--math-lib=default`).
- Speedups over scalar `std::expf` (`6.32x` Rattle, `7.17x` C++ backport) primarily reflect SIMD vectorization + FMA + 2x unrolling over scalar libm, not a direct apples-to-apples speedup over ISPC's compiled varying `exp`.

## 5. `dsp_core` Reuse

`rattle_opt/src/lib.rt` is built directly on verified building blocks from `@rattle_dsp_proofs//dsp_core`:

- **Scalar path (`ispc_exp_scalar`, `ispc_softmax_f32` tails & normalization)**: `dsp_core::add32`, `dsp_core::sub32`, `dsp_core::mul32`, `dsp_core::div32`, `dsp_core::cw_reduce_fma32`, `dsp_core::exp_horner5_fma32`, `dsp_core::pow2i_f32`.
- **AVX2+FMA 8-wide path (`ispc_exp_f32x8`, `ispc_softmax_f32` 2x-unrolled loops)**: `dsp_core::f32x8_to_i32x8`, `dsp_core::cw_reduce_fma_f32x8`, `dsp_core::exp_horner5_fma_f32x8`, `dsp_core::pow2i_f32x8`.
- Formal Rattle proofs (0 axioms) cover `rattle_opt/src/lib.rt` (both `ispc_exp_f32` and `ispc_softmax_f32`) and its `dsp_core` dependencies; they do **not** cover the C++ backport in `rattle_opt/backport/ispc_exp_backport.hpp`.

## 6. Fused Softmax Contract (`ispc_softmax_f32`)

- **Signature**: `extern "C" fn ispc_softmax_f32(inp: &[f32], out: &mut [f32])` with `requires { length inp.now ≡ length out.old }` and `ensures { length out.new ≡ length out.old }`, handling `n == 0` via early return.
- **Structure**: Pass 1 (2x-unrolled `f32x8` max reduction) -> Pass 2 (fused `ispc_exp_f32x8(v - vmax)` + 2x-unrolled `f32x8` sum accumulation) -> Pass 3 (`inv = dsp_core::div32(1.0, sum)` + 2x-unrolled `f32x8` normalization).
- **Batched `128 × 512` Transformer Softmax accuracy & throughput (vs scalar C++ `std::expf` softmax reference)**:
  - Rattle `ispc_softmax_f32`: `4.95x` speedup (`0.562 ns/elem`), max probability error `4.84e-08`, max `|sum(p) - 1.0| = 1.74e-07`.
  - C++ AVX2+FMA backport: `7.06x` speedup (`0.396 ns/elem`), max probability error `4.47e-08`, max `|sum(p) - 1.0| = 1.71e-07`.
