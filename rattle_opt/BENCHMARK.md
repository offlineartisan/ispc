# `rattle_opt` Benchmark (`ispc_exp_f32` & Fused `ispc_softmax_f32`)

Benchmarks the verified AVX2+FMA Rattle kernels `ispc_exp_f32` and fused `ispc_softmax_f32` (dynamically loaded from `bazel-bin/libispc_rattle.so`) against `-O3 -march=native` C++ `std::exp` / `std::expf` **scalar reference** loops.

> **Baseline Caveat:** `std::exp` / `std::expf` is a **scalar C++ reference**, **not** ISPC's real baseline. ISPC's actual baseline is ISPC's own vectorized varying `exp` (`stdlib/stdlib.ispc:4577`, `--math-lib=default`). The speedups below measure AVX2+FMA throughput against scalar libm, not an apples-to-apples comparison against ISPC-compiled varying code. Both `bench/bench.cpp` and `backport/test_backport.cpp` use `__attribute__((noinline))` wrappers and `volatile` output sinks to prevent dead-code elimination (DCE).

## Environment

- **CPU**: AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, AVX2 + FMA + AVX-512)
- **Compiler**: `g++ (GCC) 16.2.1 20260810`
- **Workload**: `N = 65536` floats, 50 warmup iterations, 500 timed iterations (median reported)

## Reproduce

From `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 bench/bench.cpp -ldl -o /tmp/bench_ispc
/tmp/bench_ispc
```

## Accuracy (vs `std::expf` on `[-80.0, 80.0]`)

| Metric | Value |
| --- | --- |
| Max ULP error | `1` ULP |
| Max relative error | `1.183455e-07` |
| Max absolute error | `4.951760e+27` (at large `exp(x)` near `x = 80`) |

## Throughput & Speedup

| Implementation | Median (ns/elem) | Throughput (M elem/s) | Speedup (vs scalar ref) |
| --- | ---: | ---: | ---: |
| C++ `std::exp` scalar reference (`-O3 -march=native`) | 2.363 | 423.19 | 1.00x |
| Rattle `ispc_exp_f32` (AVX2+FMA) | 0.374 | 2673.19 | **6.32x** |

## C++ AVX2+FMA Backport

`backport/ispc_exp_backport.hpp` provides a self-contained C++17 AVX2+FMA (`<immintrin.h>`) backport of the 2x-unrolled `ispc_exp_f32` kernel (Cody-Waite range reduction + degree-5 Horner polynomial + split-exponent `pow2i`).

> **Note:** Rattle formal proofs cover only the Rattle kernels in `rattle_opt/src/lib.rt`, not this C++ backport.

### Reproduce

From `rattle_opt/`:

```bash
g++ -O3 -march=native -std=c++17 backport/test_backport.cpp -o /tmp/test_ispc_backport
/tmp/test_ispc_backport
```

### Accuracy (vs `std::expf` on `[-80.0, 80.0]`, `N = 65536`)

| Metric | Value |
| --- | --- |
| Max ULP error | `1` ULP |
| Max relative error | `1.182636e-07` |
| Max absolute error | `4.951760e+27` (at large `exp(x)` near `x = 80`) |

### Throughput & Speedup

| Implementation | Median (ns/elem) | Throughput (M elem/s) | Speedup (vs scalar ref) |
| --- | ---: | ---: | ---: |
| C++ `std::expf` scalar reference (`-O3 -march=native`) | 2.191 | 456.47 | 1.00x |
| C++ AVX2+FMA backport (2x unrolled) | 0.305 | 3274.02 | **7.17x** |

### Edge-Case Audit (`backport/test_backport.cpp`, AVX2+FMA path vs `std::expf`)

| Input | `std::expf` | Backport | ULP | Rel Error | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| `+0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0` | `0.0000e+00` | PASS |
| `-0.0f` | `1.0000000e+00` | `1.0000000e+00` | `0` | `0.0000e+00` | PASS |
| `+Inf` | `inf` | `inf` | `0` | `0.0000e+00` | PASS |
| `-Inf` | `0.0000000e+00` | `0.0000000e+00` | `0` | `0.0000e+00` | PASS |
| `NaN` | `nan` | `nan` | `0` | `0.0000e+00` | PASS |
| `-90.0f` | `8.1940087e-40` | `0.0000000e+00` | `584744` | `1.0000e+00` | **FAIL** |
| `-104.0f` | `0.0000000e+00` | `0.0000000e+00` | `0` | `0.0000e+00` | PASS |

- **`NaN` propagation**: `x.simd_ne(x).select(x, res)` in Rattle (`_mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q))` in C++) preserves `NaN` inputs.
- **`-90.0f` subnormal flush**: inputs `< -87.3f` are clamped/flushed to `0.0f` rather than producing subnormals (upstream ISPC `--math-lib=default` similarly flushes `k_real <= -127`, i.e. `x <= -88.03f`, to `0.0f`).

## Fused AVX2+FMA Softmax (`ispc_softmax_f32`, Batched `128 × 512`)

Three-pass fused AVX2+FMA Softmax over `128 × 512` (`65536` floats, deterministic attention-like logits spanning `[-8.0, 8.0]`), 50 warmup iterations, 500 timed iterations (median reported):

1. **Pass 1 (max)**: 2x-unrolled `f32x8` `simd_max` (`m0`, `m1`, 16 floats/iter) -> 8-wide cleanup -> horizontal max + scalar tail.
2. **Pass 2 (fused `exp(x - max)` + sum)**: 2x-unrolled `f32x8` calling `ispc_exp_f32x8(v - vmax)`, storing to `out`, and accumulating into two independent `f32x8` sum accumulators (`s0`, `s1`) -> 8-wide cleanup -> horizontal sum + scalar tail.
3. **Pass 3 (normalize)**: `inv = 1.0f / sum` (`dsp_core::div32` in Rattle), 2x-unrolled `f32x8` multiply `out[i] * vinv` -> 8-wide cleanup -> scalar tail.

> **Baseline Caveat:** The reference is a `__restrict__` C++ `std::expf` 3-pass **scalar reference** softmax compiled with `-O3 -march=native`. Rattle formal proofs cover only `rattle_opt/src/lib.rt`, not the C++ backport in `backport/ispc_exp_backport.hpp`.

### Accuracy (vs scalar C++ `std::expf` softmax reference, `128 × 512`)

| Implementation | Max Probability Error | Max `\|sum(p) - 1.0\|` |
| --- | ---: | ---: |
| Rattle `ispc_softmax_f32` (AVX2+FMA fused) | `4.842877e-08` | `1.741756e-07` |
| C++ AVX2+FMA fused softmax backport | `4.470348e-08` | `1.705316e-07` |

### End-to-End Throughput & Speedup (`128 × 512` batched Softmax)

| Implementation | Median (ns/elem) | Throughput (M elem/s) | Speedup (vs scalar ref) |
| --- | ---: | ---: | ---: |
| C++ `std::expf` scalar softmax ref (`bench/bench.cpp`) | 2.781 | 359.59 | 1.00x |
| Rattle `ispc_softmax_f32` (AVX2+FMA fused) | 0.562 | 1778.50 | **4.95x** |
| C++ `std::expf` scalar softmax ref (`backport/test_backport.cpp`) | 2.796 | 357.62 | 1.00x |
| C++ AVX2+FMA fused softmax backport | 0.396 | 2525.57 | **7.06x** |
