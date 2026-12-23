#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

static constexpr uint32_t N         = (1u << 20); // 1,048,576 floats = 4 MB
static constexpr uint32_t LOG_COUNT = 64;
static constexpr int      THREADS   = 256;
static constexpr int      BLOCKS    = (N + THREADS - 1) / THREADS;

struct StageLog {
    float x;
    float s1;
    float s2;
    float s3;
};

static float    h_in[N];
static float    h_out[N];
static StageLog h_log[LOG_COUNT];
static float    g_my_quan   = 0.75f; // argv[2]: 0.15, 0.25, 0.5, 0.75, 0.85
static int      g_stage_opt = 3;     // argv[1]: 1 -> s1, 2 -> s2, 3 -> s3

__global__ void relu_kernel(const float* __restrict__ in,
                            float* __restrict__ out,
                            uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        out[i] = (x > 0.0f) ? x : 0.0f;
    }
}

__global__ void gelu_kernel(const float* __restrict__ in,
                            float* __restrict__ out,
                            uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        float c = 0.7978845608f * (x + 0.044715f * x * x * x);
        out[i] = 0.5f * x * (1.0f + tanhf(c));
    }
}

__global__ void lag3_kernel(const float* __restrict__ in,
                            float* __restrict__ out,
                            StageLog* __restrict__ log_buf,
                            uint32_t log_count,
                            uint32_t n,
                            float my_quan,
                            int stage_opt) {
    __shared__ float s_x[THREADS];
    uint32_t tid = threadIdx.x;
    uint32_t i   = blockIdx.x * blockDim.x + tid;

    float x = (i < n) ? in[i] : 0.0f;
    s_x[tid] = x;
    __syncthreads();

    float prev1 = (blockIdx.x == 0) ? 0.0f : in[i - 1];
    float prev2 = prev1;
    float prev3 = prev2;

    if (tid == 0 && i < n) {
        float alpha = my_quan * 0.25f;
        for (uint32_t k = 0; k < THREADS && (blockIdx.x * THREADS + k) < n; ++k) {
            float xk = s_x[k];
            prev1 = __fmaf_rn(alpha, (xk - prev1), prev1);
            prev2 = __fmaf_rn(alpha, (prev1 - prev2), prev2);
            prev3 = __fmaf_rn(alpha, (prev2 - prev3), prev3);

            uint32_t idx = blockIdx.x * THREADS + k;
            float chosen = (stage_opt == 1) ? prev1 : (stage_opt == 2) ? prev2 : prev3;
            out[idx] = chosen;
            if (log_buf && idx < log_count) {
                log_buf[idx] = { xk, prev1, prev2, prev3 };
            }
        }
        return;
    }

    if (i < n) {
        float s1 = __fmaf_rn(my_quan, (x - 0.0f), 0.0f);
        float s2 = __fmaf_rn(my_quan, (x - s1),   s1);
        float s3 = __fmaf_rn(my_quan, (x - s2),   s2);
        out[i] = (stage_opt == 1) ? s1 : (stage_opt == 2) ? s2 : s3;
    }
}

static float bench_roundtrip(void (*launch)(const float*, float*, uint32_t),
                             float* d_in, float* d_out,
                             int iters, cudaEvent_t start, cudaEvent_t stop) {
    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
    launch(d_in, d_out, N);
    cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

    cudaEventRecord(start);
    for (int k = 0; k < iters; ++k) {
        cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
        launch(d_in, d_out, N);
        cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    return ms / static_cast<float>(iters);
}

static void launch_relu(const float* d_in, float* d_out, uint32_t n) {
    relu_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, n);
}
static void launch_gelu(const float* d_in, float* d_out, uint32_t n) {
    gelu_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, n);
}
static void launch_lag3(const float* d_in, float* d_out, uint32_t n) {
    lag3_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, nullptr, 0, n, g_my_quan, g_stage_opt);
}

int main(int argc, char** argv) {
    if (argc >= 2) {
        g_stage_opt = std::atoi(argv[1]);
        if (g_stage_opt < 1 || g_stage_opt > 3) {
            std::fprintf(stderr, "Usage: %s [stage: 1|2|3] [my_quan: 0.15|0.25|0.5|0.75|0.85]\n", argv[0]);
            return 1;
        }
    }
    if (argc >= 3) {
        g_my_quan = std::strtof(argv[2], nullptr);
    }

    for (uint32_t i = 0; i < N; ++i) {
        h_in[i] = static_cast<float>(static_cast<int>(i & 1023u) - 512) / 128.0f;
    }

    float*    d_in  = nullptr;
    float*    d_out = nullptr;
    StageLog* d_log = nullptr;

    cudaMalloc(&d_in,  N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    cudaMalloc(&d_log, LOG_COUNT * sizeof(StageLog));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    constexpr int ITERS = 50;
    float rt_relu = bench_roundtrip(launch_relu, d_in, d_out, ITERS, start, stop);
    float rt_gelu = bench_roundtrip(launch_gelu, d_in, d_out, ITERS, start, stop);
    float rt_lag3 = bench_roundtrip(launch_lag3, d_in, d_out, ITERS, start, stop);

    std::printf("stage = s%d | my_quan = %.4f\n", g_stage_opt, g_my_quan);
    std::printf("Full Roundtrip (H2D 4MB + Kernel + D2H 4MB), avg over %d iters:\n", ITERS);
    std::printf("  ReLU : %.4f ms\n", rt_relu);
    std::printf("  GELU : %.4f ms\n", rt_gelu);
    std::printf("  Lag3 : %.4f ms\n", rt_lag3);

    lag3_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, d_log, LOG_COUNT, N, g_my_quan, g_stage_opt);
    cudaDeviceSynchronize();
    cudaMemcpy(h_log, d_log, LOG_COUNT * sizeof(StageLog), cudaMemcpyDeviceToHost);

    FILE* fp = std::fopen("lag_log.txt", "a");
    if (!fp) {
        std::perror("fopen lag_log.txt");
    } else {
        std::fprintf(fp, "\n=== stage=s%d | my_quan = %.4f | ReLU=%.4f ms | GELU=%.4f ms | Lag3=%.4f ms ===\n",
                     g_stage_opt, g_my_quan, rt_relu, rt_gelu, rt_lag3);
        std::fprintf(fp, "%-6s %-8s %-10s %-12s %-12s %-12s %-12s\n",
                     "idx", "stage", "my_quan", "x", "s1", "s2", "s3");
        for (uint32_t i = 0; i < LOG_COUNT; ++i) {
            std::fprintf(fp, "%-6u s%-7d %-10.4f %-12.6f %-12.6f %-12.6f %-12.6f\n",
                         i, g_stage_opt, g_my_quan, h_log[i].x, h_log[i].s1, h_log[i].s2, h_log[i].s3);
        }
        std::fclose(fp);
        std::printf("Appended stage=s%d my_quan=%.4f trace to lag_log.txt\n", g_stage_opt, g_my_quan);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_log);
    return 0;
}
