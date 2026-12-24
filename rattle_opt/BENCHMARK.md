# `rattle_opt` Benchmark (`ispc_exp_f32`)

Benchmarks the verified AVX2+FMA Rattle kernel `ispc_exp_f32` (dynamically loaded from `bazel-bin/libispc_rattle.so`) against a `-O3 -march=native` C++ `std::exp` scalar loop over `N = 65536` `float` elements spanning `[-80.0, 80.0]`.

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

| Implementation | Median (ns/elem) | Throughput (M elem/s) | Speedup |
| --- | ---: | ---: | ---: |
| C++ `std::exp` (`-O3 -march=native`) | 2.116 | 472.57 | 1.00x |
| Rattle `ispc_exp_f32` (AVX2+FMA) | 0.320 | 3123.74 | **6.61x** |
