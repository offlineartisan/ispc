# `rattle_opt` Benchmark (`ispc_exp_f32` & Fused `ispc_softmax_f32`)

Benchmarks the verified AVX2+FMA Rattle kernels `ispc_exp_f32` and fused `ispc_softmax_f32` (dynamically loaded from `bazel-bin/libispc_rattle.so`) and the C++17 AVX2+FMA backport (`backport/ispc_exp_backport.hpp`) **apples-to-apples** against ISPC's own compiled varying `exp` (`ispc v1.32.0 --target=avx2-i32x8 --math-lib=default -O2`, plus `--math-lib=fast -O2` for reference) and scalar C++ `std::expf` (`-O3 -march=native`).

> **Key Finding:** Against ISPC's real vectorized baseline (`ispc v1.32.0 --target=avx2-i32x8 --math-lib=default -O2`), ISPC's existing `stdlib/stdlib.ispc:4577` implementation **already achieves `1 ULP` max error** across `[-87.0f, 88.0f]` (1,048,576-point sweep vs `double std::exp`, `0` points `> 1 ULP`), handles `±0.0f`, `±Inf`, `NaN`, and `-87.33f` cleanly, and **beats both our Rattle `.so` (`0.65x`) and C++ AVX2+FMA backport (`0.79x`) on throughput** (`0.237 ns/elem` vs `0.365` / `0.300 ns/elem`). Earlier `6.32x` / `7.17x` figures were against scalar `std::expf` only.

## Environment

- **CPU**: AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, AVX2 + FMA + AVX-512)
- **ISPC Compiler**: `Intel(r) ISPC 1.32.0 (build commit 2b17b0ef24032610 @ 20261012, LLVM 23.1.2)`
- **C++ Compiler**: `g++ (GCC) 16.2.1 20260810` (`-O3 -march=native -std=c++17`)
- **Workload**: `N = 65536` floats across `[-87.0f, 88.0f]`, 50 warmup iterations, 500 timed iterations (median reported); `__attribute__((noinline))` wrappers + `volatile` output sinks to prevent DCE.

## Apples-to-Apples `exp(float)` Comparison (`N = 65536`, `[-87.0f, 88.0f]`)

Accuracy measured against `double std::exp` (and verified on a 1,048,576-point sweep across `[-87.0f, 88.0f]`):

| Implementation | Median (ns/elem) | Throughput (M elem/s) | Speedup vs ISPC `default` | Speedup vs scalar `std::expf` | Max ULP (`[-87, 88]`) | Max Rel Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar `std::expf` (`-O3 -march=native`) | 2.159 | 463.13 | 0.11x | 1.00x | `1` | `5.921e-08` |
| **ISPC `avx2-i32x8 --math-lib=default` (`-O2`)** | **0.237** | **4222.95** | **1.00x** | **9.11x** | **`1`** (`0` > 1 ULP / 1M) | `8.244e-08` |
| ISPC `avx2-i32x8 --math-lib=fast` (`-O2`)\* | 0.218 | 4590.32 | 1.09x | 9.90x | `1` | `7.780e-08` |
| Rattle `ispc_exp_f32` (AVX2+FMA `.so`) | 0.365 | 2740.37 | **0.65x** | 5.92x | `1` (`0` > 1 ULP / 1M) | `7.795e-08` |
| C++ AVX2+FMA backport (2x unrolled) | 0.300 | 3337.37 | **0.79x** | 7.20x | `1` (`0` > 1 ULP / 1M) | `6.975e-08` |

\*`--math-lib=fast` has no overflow/underflow/Inf guards and produces `-nan` or garbage negative values outside `[-88, 88.7]` (see edge-case table below).

### Why ISPC `--math-lib=default` Is Faster

Inspecting `objdump -d` of ISPC v1.32.0's `--target=avx2-i32x8 --math-lib=default -O2` output shows LLVM 23 compiles `stdlib/stdlib.ispc:4577` into a tight 23-instruction AVX2+FMA hot loop:

- Uses `floor(x / ln2)` (`vroundps` + `vcvttps2dq`) so `x_red ∈ [0, ln(2)]` and `k ≤ 127` for all normal outputs — enabling a **single** `2^k` bit-shift (`(k + 127) << 23`) instead of split-exponent `2^e1 * 2^e2` scaling.
- Uses `vcmpltps` + `vblendvps` for overflow (`+Inf`) and `vcmpnleps` + `vandps` for underflow (`0.0f`), which preserves `NaN` automatically without a separate `vcmpunordps` + `vblendvps`.
- Our Rattle/C++ kernel's input clamping (`vminps`/`vmaxps`), magic-number rounding, split-exponent `pow2i`, and explicit 3-way `under`/`over`/`NaN` blending emit more vector instructions per 8-wide lane than the 2 extra Horner FMAs (`c7`, `c6`) saved by degree-5 on `[-ln(2)/2, ln(2)/2]`.

## Edge-Case Audit (16-Element SIMD Vector vs `double std::exp`)

| Input | `double std::exp` | ISPC `default` | ISPC `fast` | Rattle `.so` | C++ backport |
| --- | ---: | ---: | ---: | ---: | ---: |
| `+0.0f` | `1.0000000e+00` | `1.0000000e+00` | `1.0000000e+00` | `1.0000000e+00` | `1.0000000e+00` |
| `-0.0f` | `1.0000000e+00` | `1.0000000e+00` | `1.0000000e+00` | `1.0000000e+00` | `1.0000000e+00` |
| `+Inf` | `inf` | `inf` | `-nan` (FAIL) | `inf` | `inf` |
| `-Inf` | `0.0000000e+00` | `0.0000000e+00` | `-nan` (FAIL) | `0.0000000e+00` | `0.0000000e+00` |
| `NaN` | `nan` | `nan` | `nan` | `nan` | `nan` |
| `-87.33f` | `1.1832107e-38` | `1.1832107e-38` | `1.1832107e-38` | `0.0000000e+00` (flushed) | `0.0000000e+00` (flushed) |
| `-88.0f` | `6.0546015e-39` | `0.0000000e+00` (flushed) | `3.5426086e-40` | `0.0000000e+00` (flushed) | `0.0000000e+00` (flushed) |
| `-90.0f` | `8.1940087e-40` | `0.0000000e+00` (flushed) | `-9.4880179e+37` (FAIL) | `0.0000000e+00` (flushed) | `0.0000000e+00` (flushed) |
| `-105.0f` | `0.0000000e+00` | `0.0000000e+00` | `-2.9024068e+31` (FAIL) | `0.0000000e+00` | `0.0000000e+00` |
| `88.7f` | `3.3259769e+38` | `3.3259769e+38` | `3.3259769e+38` | `3.3259769e+38` | `3.3259769e+38` |
| `88.722839f` | `inf` | `inf` | `nan` (FAIL) | `inf` | `inf` |
| `+90.0f` | `inf` | `inf` | `-9.3242736e-39` (FAIL) | `inf` | `inf` |

- Both ISPC `default` and our Rattle/C++ kernels flush subnormal outputs (`-88.0f`, `-90.0f`) to `0.0f`. ISPC `default` preserves normal outputs down to `-87.3365f` (`k_real = -126`), whereas our clamp at `-87.3f` flushes `-87.33f` early.

## Batched Softmax Comparison (`128 × 512 = 65536` floats)

Three-pass softmax (`max` -> `exp(x - max)` + `sum` -> normalize by `1.0 / sum`) over deterministic attention-like logits in `[-8.0, 8.0]`, 50 warmup iterations, 500 timed iterations (median reported):

| Implementation | Median (ns/elem) | Throughput (M elem/s) | Speedup vs ISPC `default` | Speedup vs scalar `std::expf` |
| --- | ---: | ---: | ---: | ---: |
| Scalar `std::expf` softmax (`-O3 -march=native`) | 2.774 | 360.48 | 0.13x | 1.00x |
| **ISPC `avx2-i32x8 --math-lib=default` (`-O2`)** | **0.359** | **2782.37** | **1.00x** | **7.73x** |
| Rattle `ispc_softmax_f32` (AVX2+FMA `.so`) | 0.559 | 1790.16 | **0.64x** | 4.96x |
| C++ AVX2+FMA softmax backport (2x unrolled) | 0.391 | 2559.20 | **0.92x** | 7.09x |

- **Softmax accuracy** (vs scalar C++ `std::expf` softmax reference, `128 × 512`):
  - Rattle `ispc_softmax_f32`: max probability error `4.842877e-08`, max `|sum(p) - 1.0| = 1.741756e-07`.
  - C++ AVX2+FMA fused softmax backport: max probability error `4.470348e-08`, max `|sum(p) - 1.0| = 1.705316e-07`.

## Standalone Rattle & Backport Harnesses

From `rattle_opt/`:

```bash
# Rattle .so vs scalar reference
g++ -O3 -march=native -std=c++17 bench/bench.cpp -ldl -o ~/scratch/bench_ispc && ~/scratch/bench_ispc

# C++ AVX2+FMA backport vs scalar reference
g++ -O3 -march=native -std=c++17 backport/test_backport.cpp -o ~/scratch/test_ispc_backport && ~/scratch/test_ispc_backport
```

> **Note:** Rattle formal proofs (0 axioms) cover only `rattle_opt/src/lib.rt`, not the C++ backport in `rattle_opt/backport/ispc_exp_backport.hpp`.
