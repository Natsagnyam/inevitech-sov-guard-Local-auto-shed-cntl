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
static float    g_my_quan = 0.75f; // tuning parameter (override via argv[1])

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
                            float my_quan) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        float y = 0.0f;

        float s1 = __fmaf_rn(my_quan, (x - y),  y);
        float s2 = __fmaf_rn(my_quan, (x - s1), s1);
        float s3 = __fmaf_rn(my_quan, (x - s2), s2);

        if (log_buf && i < log_count) {
            log_buf[i] = { x, s1, s2, s3 };
        }
        out[i] = s3;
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
    lag3_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, nullptr, 0, n, g_my_quan);
}

int main(int argc, char** argv) {
    if (argc >= 2) {
        g_my_quan = std::strtof(argv[1], nullptr);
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

    std::printf("my_quan = %.4f\n", g_my_quan);
    std::printf("Full Roundtrip (H2D 4MB + Kernel + D2H 4MB), avg over %d iters:\n", ITERS);
    std::printf("  ReLU : %.4f ms\n", rt_relu);
    std::printf("  GELU : %.4f ms\n", rt_gelu);
    std::printf("  Lag3 : %.4f ms\n", rt_lag3);

    lag3_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, d_log, LOG_COUNT, N, g_my_quan);
    cudaDeviceSynchronize();
    cudaMemcpy(h_log, d_log, LOG_COUNT * sizeof(StageLog), cudaMemcpyDeviceToHost);

    // Append mode ("a") so multiple my_quan sweeps accumulate in lag_log.txt
    FILE* fp = std::fopen("lag_log.txt", "a");
    if (!fp) {
        std::perror("fopen lag_log.txt");
    } else {
        std::fprintf(fp, "\n=== my_quan = %.4f | ReLU=%.4f ms | GELU=%.4f ms | Lag3=%.4f ms ===\n",
                     g_my_quan, rt_relu, rt_gelu, rt_lag3);
        std::fprintf(fp, "%-6s %-10s %-12s %-12s %-12s %-12s\n",
                     "idx", "my_quan", "x", "s1", "s2", "s3");
        for (uint32_t i = 0; i < LOG_COUNT; ++i) {
            std::fprintf(fp, "%-6u %-10.4f %-12.6f %-12.6f %-12.6f %-12.6f\n",
                         i, g_my_quan, h_log[i].x, h_log[i].s1, h_log[i].s2, h_log[i].s3);
        }
        std::fclose(fp);
        std::printf("Appended my_quan=%.4f trace to lag_log.txt\n", g_my_quan);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_log);
    return 0;
}
