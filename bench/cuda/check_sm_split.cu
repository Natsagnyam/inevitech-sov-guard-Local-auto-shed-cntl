#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

static constexpr uint32_t N       = (1u << 20); // 1,048,576 floats = 4 MB
static constexpr int      THREADS = 256;
static constexpr int      BLOCKS  = (N + THREADS - 1) / THREADS;
static constexpr int      ITERS   = 50;

enum class KernelKind : int { Relu = 0, Gelu = 1, Lag3 = 2 };

__global__ void relu_kernel(const float* __restrict__ in, float* __restrict__ out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        out[i] = (x > 0.0f) ? x : 0.0f;
    }
}

__global__ void gelu_kernel(const float* __restrict__ in, float* __restrict__ out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        float c = 0.7978845608f * (x + 0.044715f * x * x * x);
        out[i] = 0.5f * x * (1.0f + tanhf(c));
    }
}

__global__ void lag3_kernel(const float* __restrict__ in, float* __restrict__ out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        float y = 0.0f;
        y = __fmaf_rn(0.25f,   (x - y), y);
        y = __fmaf_rn(0.20f,   (x - y), y);
        y = __fmaf_rn(0.1667f, (x - y), y);
        out[i] = y;
    }
}

static void launch_kernel(KernelKind kind, const float* d_in, float* d_out, uint32_t n) {
    switch (kind) {
        case KernelKind::Relu: relu_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, n); break;
        case KernelKind::Gelu: gelu_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, n); break;
        case KernelKind::Lag3: lag3_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, n); break;
    }
}

struct Stats {
    double h2d_ms = 0.0;
    double ker_ms = 0.0;
    double d2h_ms = 0.0;
};

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("GPU: %s | SMs: %d | Max threads/SM: %d | Warps/SM: %d\n",
                prop.name,
                prop.multiProcessorCount,
                prop.maxThreadsPerMultiProcessor,
                prop.maxThreadsPerMultiProcessor / prop.warpSize);

    float *h_in = nullptr, *h_out = nullptr, *d_in = nullptr, *d_out = nullptr;
    cudaHostAlloc(&h_in,  N * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&h_out, N * sizeof(float), cudaHostAllocDefault);
    cudaMalloc(&d_in,  N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));

    for (uint32_t i = 0; i < N; ++i) {
        h_in[i] = static_cast<float>(static_cast<int>(i & 1023u) - 512) / 128.0f;
    }

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);

    Stats sum[3]{};
    const KernelKind order[3] = { KernelKind::Relu, KernelKind::Gelu, KernelKind::Lag3 };

    // Warmup once per kernel
    for (int k = 0; k < 3; ++k) {
        cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
        launch_kernel(order[k], d_in, d_out, N);
        cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);
    }

    // Interleaved roundtrip measurement
    for (int iter = 0; iter < ITERS; ++iter) {
        int slot = (iter + (iter % 3)) % 3;
        for (int step = 0; step < 3; ++step) {
            KernelKind kind = order[(slot + step) % 3];
            int idx = static_cast<int>(kind);

            cudaEventRecord(e0);
            cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
            cudaEventRecord(e1);
            launch_kernel(kind, d_in, d_out, N);
            cudaEventRecord(e2);
            cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);
            cudaEventRecord(e3);
            cudaEventSynchronize(e3);

            float h2d = 0.0f, ker = 0.0f, d2h = 0.0f;
            cudaEventElapsedTime(&h2d, e0, e1);
            cudaEventElapsedTime(&ker, e1, e2);
            cudaEventElapsedTime(&d2h, e2, e3);

            sum[idx].h2d_ms += h2d;
            sum[idx].ker_ms += ker;
            sum[idx].d2h_ms += d2h;
        }
    }

    const char* names[3] = { "ReLU", "GELU", "Lag3" };
    std::printf("\nPinned avg over %d interleaved passes (N=%u, 4 MB each way):\n", ITERS, N);
    std::printf("  %-6s | %9s | %9s | %9s | %9s\n", "Kernel", "H2D (ms)", "GPU (ms)", "D2H (ms)", "Total");
    for (int i = 0; i < 3; ++i) {
        double h2d = sum[i].h2d_ms / ITERS;
        double ker = sum[i].ker_ms / ITERS;
        double d2h = sum[i].d2h_ms / ITERS;
        std::printf("  %-6s | %9.4f | %9.4f | %9.4f | %9.4f\n",
                    names[i], h2d, ker, d2h, h2d + ker + d2h);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    cudaFree(d_in); cudaFree(d_out);
    cudaFreeHost(h_in); cudaFreeHost(h_out);
    return 0;
}
