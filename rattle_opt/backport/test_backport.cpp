#include "ispc_exp_backport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

__attribute__((noinline))
static void scalar_exp_f32(const float* __restrict__ inp,
                           float* __restrict__ out,
                           size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::expf(inp[i]);
    }
}

__attribute__((noinline))
static void backport_exp_f32(const float* __restrict__ inp,
                             float* __restrict__ out,
                             size_t n) {
    ispc_backport::ispc_exp_f32(inp, out, n);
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
static void backport_softmax_batched(const float* __restrict__ inp,
                                     float* __restrict__ out,
                                     size_t batch,
                                     size_t seq) {
    for (size_t b = 0; b < batch; ++b) {
        ispc_backport::ispc_softmax_f32(inp + b * seq, out + b * seq, seq);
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

int main() {
    constexpr size_t N = 65536;
    constexpr int WARMUP = 50;
    constexpr int ITERS = 500;

    std::vector<float> inp(N);
    std::vector<float> out_ref(N);
    std::vector<float> out_bp(N);

    // Deterministic input sweep across [-80.0, 80.0] (normal finite exp range).
    for (size_t i = 0; i < N; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(N - 1);
        inp[i] = static_cast<float>(-80.0 + 160.0 * t);
    }

    scalar_exp_f32(inp.data(), out_ref.data(), N);
    backport_exp_f32(inp.data(), out_bp.data(), N);

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    uint32_t max_ulp = 0;
    size_t worst_idx = 0;

    for (size_t i = 0; i < N; ++i) {
        double ref = static_cast<double>(out_ref[i]);
        double got = static_cast<double>(out_bp[i]);
        double abs_err = std::abs(got - ref);
        double rel_err = (ref != 0.0) ? (abs_err / std::abs(ref)) : abs_err;
        uint32_t ulp = ulp_distance(out_ref[i], out_bp[i]);
        if (abs_err > max_abs_err) max_abs_err = abs_err;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        if (ulp > max_ulp) {
            max_ulp = ulp;
            worst_idx = i;
        }
    }

    // Benchmark scalar C++ std::expf loop.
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

    // Benchmark C++ AVX2+FMA backport.
    for (int i = 0; i < WARMUP; ++i) {
        backport_exp_f32(inp.data(), out_bp.data(), N);
    }
    std::vector<double> bp_ns(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        backport_exp_f32(inp.data(), out_bp.data(), N);
        auto t1 = std::chrono::steady_clock::now();
        bp_ns[i] = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(N);
    }

    std::sort(scalar_ns.begin(), scalar_ns.end());
    std::sort(bp_ns.begin(), bp_ns.end());
    double scalar_med = scalar_ns[ITERS / 2];
    double bp_med = bp_ns[ITERS / 2];
    double speedup = scalar_med / bp_med;

    // Prevent dead-code elimination.
    volatile float sink = out_ref[N / 2] + out_bp[N / 2];
    (void)sink;

    std::printf("N = %zu, warmup = %d, iters = %d\n", N, WARMUP, ITERS);
    std::printf("Accuracy (vs std::expf on [-80, 80]):\n");
    std::printf("  max_abs_err = %.6e\n", max_abs_err);
    std::printf("  max_rel_err = %.6e\n", max_rel_err);
    std::printf("  max_ulp     = %u (at x = %.6f, ref = %.9e, got = %.9e)\n",
                max_ulp, inp[worst_idx], out_ref[worst_idx], out_bp[worst_idx]);
    std::printf("Performance (median):\n");
    std::printf("  C++ std::expf (-O3 -march=native):   %.3f ns/elem (%.2f M elem/s)\n",
                scalar_med, 1000.0 / scalar_med);
    std::printf("  C++ AVX2+FMA backport (2x unrolled): %.3f ns/elem (%.2f M elem/s)\n",
                bp_med, 1000.0 / bp_med);
    std::printf("  Speedup:                             %.2fx\n", speedup);

    // Edge-case audit: ±0.0, ±Inf, NaN, and subnormal/underflow inputs (-90.0f, -104.0f).
    // Padded to 16 elements so the 2x-unrolled AVX2+FMA path is exercised.
    struct EdgeCase {
        const char* name;
        float x;
    };
    const EdgeCase cases[] = {
        {"+0.0f",   0.0f},
        {"-0.0f",  -0.0f},
        {"+Inf",    std::numeric_limits<float>::infinity()},
        {"-Inf",   -std::numeric_limits<float>::infinity()},
        {"NaN",     std::numeric_limits<float>::quiet_NaN()},
        {"-90.0f", -90.0f},
        {"-104.0f",-104.0f},
    };
    constexpr size_t kNumCases = sizeof(cases) / sizeof(cases[0]);
    std::vector<float> edge_in(16, 0.0f);
    std::vector<float> edge_ref(16, 0.0f);
    std::vector<float> edge_bp(16, 0.0f);
    for (size_t i = 0; i < kNumCases; ++i) {
        edge_in[i] = cases[i].x;
    }
    scalar_exp_f32(edge_in.data(), edge_ref.data(), edge_in.size());
    backport_exp_f32(edge_in.data(), edge_bp.data(), edge_in.size());

    std::printf("\nEdge-case audit (AVX2+FMA path vs std::expf):\n");
    std::printf("  %-8s | %-14s | %-14s | %-10s | %-12s | %s\n",
                "Input", "std::expf", "backport", "ULP", "rel_err", "Status");
    for (size_t i = 0; i < kNumCases; ++i) {
        float ref = edge_ref[i];
        float got = edge_bp[i];
        bool pass = false;
        uint32_t ulp = 0;
        double rel_err = 0.0;
        if (std::isnan(ref)) {
            pass = std::isnan(got);
            ulp = pass ? 0 : UINT32_MAX;
            rel_err = pass ? 0.0 : std::numeric_limits<double>::quiet_NaN();
        } else if (std::isinf(ref)) {
            pass = std::isinf(got) && (std::signbit(ref) == std::signbit(got));
            ulp = pass ? 0 : UINT32_MAX;
            rel_err = pass ? 0.0 : std::numeric_limits<double>::infinity();
        } else {
            ulp = ulp_distance(ref, got);
            double abs_err = std::abs(static_cast<double>(got) - static_cast<double>(ref));
            rel_err = (ref != 0.0f) ? (abs_err / std::abs(static_cast<double>(ref))) : abs_err;
            pass = (ulp <= 2);
        }
        std::printf("  %-8s | %-14.7e | %-14.7e | %-10u | %-12.4e | %s\n",
                    cases[i].name, ref, got, ulp, rel_err, pass ? "PASS" : "FAIL");
    }

    // Batched 128 x 512 Transformer Softmax benchmark (vs scalar std::expf reference).
    constexpr size_t BATCH = 128;
    constexpr size_t SEQ = 512;
    constexpr size_t TOTAL = BATCH * SEQ;
    std::vector<float> sm_in(TOTAL);
    std::vector<float> sm_ref(TOTAL);
    std::vector<float> sm_bp(TOTAL);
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
    backport_softmax_batched(sm_in.data(), sm_bp.data(), BATCH, SEQ);

    double max_prob_err = 0.0;
    double max_sum_err = 0.0;
    for (size_t b = 0; b < BATCH; ++b) {
        double row_sum = 0.0;
        for (size_t j = 0; j < SEQ; ++j) {
            size_t idx = b * SEQ + j;
            double err = std::abs(static_cast<double>(sm_bp[idx]) - static_cast<double>(sm_ref[idx]));
            if (err > max_prob_err) max_prob_err = err;
            row_sum += static_cast<double>(sm_bp[idx]);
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
        backport_softmax_batched(sm_in.data(), sm_bp.data(), BATCH, SEQ);
    }
    std::vector<double> sm_bp_ns(ITERS);
    for (int i = 0; i < ITERS; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        backport_softmax_batched(sm_in.data(), sm_bp.data(), BATCH, SEQ);
        auto t1 = std::chrono::steady_clock::now();
        sm_bp_ns[i] = std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(TOTAL);
    }

    std::sort(sm_scalar_ns.begin(), sm_scalar_ns.end());
    std::sort(sm_bp_ns.begin(), sm_bp_ns.end());
    double sm_scalar_med = sm_scalar_ns[ITERS / 2];
    double sm_bp_med = sm_bp_ns[ITERS / 2];
    double sm_speedup = sm_scalar_med / sm_bp_med;

    volatile float sm_sink = sm_ref[TOTAL / 2] + sm_bp[TOTAL / 2];
    (void)sm_sink;

    std::printf("\nBatched Transformer Softmax (%zu x %zu = %zu floats, warmup = %d, iters = %d):\n",
                BATCH, SEQ, TOTAL, WARMUP, ITERS);
    std::printf("Accuracy (vs scalar C++ std::expf softmax reference):\n");
    std::printf("  max_prob_err     = %.6e\n", max_prob_err);
    std::printf("  max |sum(p)-1.0| = %.6e\n", max_sum_err);
    std::printf("Performance (median):\n");
    std::printf("  C++ std::expf scalar softmax ref (-O3 -march=native): %.3f ns/elem (%.2f M elem/s)\n",
                sm_scalar_med, 1000.0 / sm_scalar_med);
    std::printf("  C++ AVX2+FMA fused softmax backport:                  %.3f ns/elem (%.2f M elem/s)\n",
                sm_bp_med, 1000.0 / sm_bp_med);
    std::printf("  Speedup:                                              %.2fx\n", sm_speedup);

    return (max_ulp <= 2 && max_prob_err < 1e-6 && max_sum_err < 1e-5) ? 0 : 1;
}
