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
using ispc_softmax_f32_fn = void (*)(const float*, size_t, float*, size_t);

__attribute__((noinline))
static void scalar_exp_f32(const float* __restrict__ inp,
                           float* __restrict__ out,
                           size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::exp(inp[i]);
    }
}

__attribute__((noinline))
static void scalar_softmax_f32(const float* __restrict__ inp,
                               float* __restrict__ out,
                               size_t n) {
    if (n == 0) return;
    float max_val = inp[0];
    for (size_t i = 1; i < n; ++i) {
        if (inp[i] > max_val) max_val = inp[i];
    }
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float e = std::expf(inp[i] - max_val);
        out[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (size_t i = 0; i < n; ++i) {
        out[i] *= inv;
    }
}

__attribute__((noinline))
static void scalar_softmax_batched(const float* __restrict__ inp,
                                   float* __restrict__ out,
                                   size_t batch,
                                   size_t seq) {
    for (size_t b = 0; b < batch; ++b) {
        scalar_softmax_f32(inp + b * seq, out + b * seq, seq);
    }
}

__attribute__((noinline))
static void rattle_softmax_batched(ispc_softmax_f32_fn fn,
                                   const float* __restrict__ inp,
                                   float* __restrict__ out,
                                   size_t batch,
                                   size_t seq) {
    for (size_t b = 0; b < batch; ++b) {
        fn(inp + b * seq, seq, out + b * seq, seq);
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

    dlerror();
    auto rattle_softmax = reinterpret_cast<ispc_softmax_f32_fn>(dlsym(handle, "ispc_softmax_f32"));
    sym_err = dlerror();
    if (sym_err || !rattle_softmax) {
        std::fprintf(stderr, "dlsym(ispc_softmax_f32) failed: %s\n", sym_err ? sym_err : "null");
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

    // Batched 128 x 512 Transformer Softmax benchmark (vs scalar std::expf reference).
    constexpr size_t BATCH = 128;
    constexpr size_t SEQ = 512;
    constexpr size_t TOTAL = BATCH * SEQ;
    std::vector<float> sm_in(TOTAL);
    std::vector<float> sm_ref(TOTAL);
    std::vector<float> sm_rattle(TOTAL);
    for (size_t b = 0; b < BATCH; ++b) {
        for (size_t j = 0; j < SEQ; ++j) {
            // Deterministic attention-like logits spanning [-8.0, 8.0].
            uint32_t h = static_cast<uint32_t>(b * 1315423911u ^ j * 2654435761u);
            h ^= h >> 16;
            h *= 0x7feb352du;
            h ^= h >> 15;
            double u = static_cast<double>(h & 0x00ffffffu) / static_cast<double>(0x01000000u);
            sm_in[b * SEQ + j] = static_cast<float>(-8.0 + 16.0 * u);
        }
    }

    scalar_softmax_batched(sm_in.data(), sm_ref.data(), BATCH, SEQ);
    rattle_softmax_batched(rattle_softmax, sm_in.data(), sm_rattle.data(), BATCH, SEQ);

    double max_prob_err = 0.0;
    double max_sum_err = 0.0;
    for (size_t b = 0; b < BATCH; ++b) {
        double row_sum = 0.0;
        for (size_t j = 0; j < SEQ; ++j) {
            size_t idx = b * SEQ + j;
            double err = std::abs(static_cast<double>(sm_rattle[idx]) - static_cast<double>(sm_ref[idx]));
            if (err > max_prob_err) max_prob_err = err;
            row_sum += static_cast<double>(sm_rattle[idx]);
        }
        double sum_err = std::abs(row_sum - 1.0);
        if (sum_err > max_sum_err) max_sum_err = sum_err;
    }

    for (int i = 0; i < WARMUP; ++i) {
        scalar_softmax_batched(sm_in.data(), sm_ref.data(), BATCH, SEQ);
    }
    std::vector<double> sm_scalar_ns(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        scalar_softmax_batched(sm_in.data(), sm_ref.data(), BATCH, SEQ);
        auto t1 = std::chrono::steady_clock::now();
        sm_scalar_ns[i] = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(TOTAL);
    }

    for (int i = 0; i < WARMUP; ++i) {
        rattle_softmax_batched(rattle_softmax, sm_in.data(), sm_rattle.data(), BATCH, SEQ);
    }
    std::vector<double> sm_rattle_ns(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        rattle_softmax_batched(rattle_softmax, sm_in.data(), sm_rattle.data(), BATCH, SEQ);
        auto t1 = std::chrono::steady_clock::now();
        sm_rattle_ns[i] = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(TOTAL);
    }

    std::sort(sm_scalar_ns.begin(), sm_scalar_ns.end());
    std::sort(sm_rattle_ns.begin(), sm_rattle_ns.end());
    double sm_scalar_med = sm_scalar_ns[ITERS / 2];
    double sm_rattle_med = sm_rattle_ns[ITERS / 2];
    double sm_speedup = sm_scalar_med / sm_rattle_med;

    volatile float sm_sink = sm_ref[TOTAL / 2] + sm_rattle[TOTAL / 2];
    (void)sm_sink;

    std::printf("\nBatched Transformer Softmax (%zu x %zu = %zu floats, warmup = %d, iters = %d):\n",
                BATCH, SEQ, TOTAL, WARMUP, ITERS);
    std::printf("Accuracy (vs scalar C++ std::expf softmax reference):\n");
    std::printf("  max_prob_err     = %.6e\n", max_prob_err);
    std::printf("  max |sum(p)-1.0| = %.6e\n", max_sum_err);
    std::printf("Performance (median):\n");
    std::printf("  C++ std::expf scalar softmax ref (-O3 -march=native): %.3f ns/elem (%.2f M elem/s)\n",
                sm_scalar_med, 1000.0 / sm_scalar_med);
    std::printf("  Rattle ispc_softmax_f32 (AVX2+FMA fused):             %.3f ns/elem (%.2f M elem/s)\n",
                sm_rattle_med, 1000.0 / sm_rattle_med);
    std::printf("  Speedup:                                              %.2fx\n", sm_speedup);

    dlclose(handle);
    return (max_prob_err < 1e-6 && max_sum_err < 1e-5) ? 0 : 1;
}
