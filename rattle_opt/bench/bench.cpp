#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

using ispc_exp_f32_fn = void (*)(const float*, size_t, float*, size_t);

__attribute__((noinline))
static void scalar_exp_f32(const float* __restrict__ inp,
                           float* __restrict__ out,
                           size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::exp(inp[i]);
    }
}

static uint32_t ulp_distance(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return UINT32_MAX;
    if (a == b) return 0;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof(ia));
    std::memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = static_cast<int32_t>(0x80000000u) - ia;
    if (ib < 0) ib = static_cast<int32_t>(0x80000000u) - ib;
    int64_t diff = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
    return static_cast<uint32_t>(diff < 0 ? -diff : diff);
}

int main(int argc, char** argv) {
    const char* lib_path = (argc > 1) ? argv[1] : "bazel-bin/libispc_rattle.so";
    void* handle = dlopen(lib_path, RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", lib_path, dlerror());
        return 1;
    }

    dlerror();
    auto rattle_exp = reinterpret_cast<ispc_exp_f32_fn>(dlsym(handle, "ispc_exp_f32"));
    const char* sym_err = dlerror();
    if (sym_err || !rattle_exp) {
        std::fprintf(stderr, "dlsym(ispc_exp_f32) failed: %s\n", sym_err ? sym_err : "null");
        dlclose(handle);
        return 1;
    }

    constexpr size_t N = 65536;
    constexpr int WARMUP = 50;
    constexpr int ITERS = 500;

    std::vector<float> inp(N);
    std::vector<float> out_ref(N);
    std::vector<float> out_rattle(N);

    // Deterministic input sweep across [-80.0, 80.0] (normal finite exp range).
    for (size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(N - 1);
        inp[i] = static_cast<float>(-80.0 + 160.0 * t);
    }

    scalar_exp_f32(inp.data(), out_ref.data(), N);
    rattle_exp(inp.data(), N, out_rattle.data(), N);

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    uint32_t max_ulp = 0;
    size_t worst_idx = 0;

    for (size_t i = 0; i < N; ++i) {
        double ref = static_cast<double>(out_ref[i]);
        double got = static_cast<double>(out_rattle[i]);
        double abs_err = std::abs(got - ref);
        double rel_err = (ref != 0.0) ? (abs_err / std::abs(ref)) : abs_err;
        uint32_t ulp = ulp_distance(out_ref[i], out_rattle[i]);
        if (abs_err > max_abs_err) max_abs_err = abs_err;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        if (ulp > max_ulp) {
            max_ulp = ulp;
            worst_idx = i;
        }
    }

    // Benchmark scalar C++ std::exp loop.
    for (int i = 0; i < WARMUP; ++i) {
        scalar_exp_f32(inp.data(), out_ref.data(), N);
    }
    std::vector<double> scalar_ns(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        scalar_exp_f32(inp.data(), out_ref.data(), N);
        auto t1 = std::chrono::steady_clock::now();
        scalar_ns[i] = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(N);
    }

    // Benchmark Rattle AVX2+FMA ispc_exp_f32.
    for (int i = 0; i < WARMUP; ++i) {
        rattle_exp(inp.data(), N, out_rattle.data(), N);
    }
    std::vector<double> rattle_ns(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        rattle_exp(inp.data(), N, out_rattle.data(), N);
        auto t1 = std::chrono::steady_clock::now();
        rattle_ns[i] = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(N);
    }

    std::sort(scalar_ns.begin(), scalar_ns.end());
    std::sort(rattle_ns.begin(), rattle_ns.end());
    double scalar_med = scalar_ns[ITERS / 2];
    double rattle_med = rattle_ns[ITERS / 2];
    double speedup = scalar_med / rattle_med;

    // Prevent dead-code elimination.
    volatile float sink = out_ref[N / 2] + out_rattle[N / 2];
    (void)sink;

    std::printf("N = %zu, warmup = %d, iters = %d\n", N, WARMUP, ITERS);
    std::printf("Accuracy (vs std::expf on [-80, 80]):\n");
    std::printf("  max_abs_err = %.6e\n", max_abs_err);
    std::printf("  max_rel_err = %.6e\n", max_rel_err);
    std::printf("  max_ulp     = %u (at x = %.6f, ref = %.9e, got = %.9e)\n",
                max_ulp, inp[worst_idx], out_ref[worst_idx], out_rattle[worst_idx]);
    std::printf("Performance (median):\n");
    std::printf("  C++ std::exp (-O3 -march=native): %.3f ns/elem (%.2f M elem/s)\n",
                scalar_med, 1000.0 / scalar_med);
    std::printf("  Rattle ispc_exp_f32 (AVX2+FMA):   %.3f ns/elem (%.2f M elem/s)\n",
                rattle_med, 1000.0 / rattle_med);
    std::printf("  Speedup:                          %.2fx\n", speedup);

    dlclose(handle);
    return 0;
}
