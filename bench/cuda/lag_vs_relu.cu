#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cmath>

// Power-of-two size: 1,048,576 elements (4 MB per float array, fits easily in 2 GB VRAM)
static constexpr uint32_t N_POW  = 20;
static constexpr uint32_t N      = (1u << N_POW);
static constexpr uint32_t MASK   = (N - 1u);
static constexpr int      THREADS = 256;
// 6 SMs on GTX 950 -> keep blocks a multiple of 6
static constexpr int      BLOCKS  = ((N + THREADS - 1) / THREADS);

static float h_in[N];
static float h_out_relu[N];
static float h_out_gelu[N];
static float h_out_lag[N];

// -----------------------------------------------------------------------------
// Baseline 1: ReLU
// -----------------------------------------------------------------------------
__global__ void relu_kernel(const float* __restrict__ in,
                            float* __restrict__ out,
                            uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        out[i] = (x > 0.0f) ? x : 0.0f;
    }
}

// -----------------------------------------------------------------------------
// Baseline 2: GELU (tanh approximation, standard in transformers)
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// Custom: 3-stage cascaded first-order Lag() activation (register-only FMA)
// y[k] = y[k-1] + alpha * (x - y[k-1])  unrolled across 3 stages
// -----------------------------------------------------------------------------
__global__ void lag3_kernel(const float* __restrict__ in,
                            float* __restrict__ out,
                            uint32_t n,
                            float alpha1,
                            float alpha2,
                            float alpha3) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in[i];
        float y = 0.0f;
        y = __fmaf_rn(alpha1, (x - y), y);
        y = __fmaf_rn(alpha2, (x - y), y);
        y = __fmaf_rn(alpha3, (x - y), y);
        out[i] = y;
    }
}

// -----------------------------------------------------------------------------
// Timing helper
// -----------------------------------------------------------------------------
static float bench_kernel(void (*launch)(const float*, float*, uint32_t),
                          const float* d_in, float* d_out, int iters,
                          cudaEvent_t start, cudaEvent_t stop) {
    // Warmup
    launch(d_in, d_out, N);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    for (int k = 0; k < iters; ++k) {
        launch(d_in, d_out, N);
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
    // T = 3, T = 5 style discrete smoothing coefficients
    lag3_kernel<<<BLOCKS, THREADS>>>(d_in, d_out, n, 0.25f, 0.20f, 0.1667f);
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::printf("GPU: %s | SMs: %d | Compute: sm_%d%d | N: %u (MASK=0x%X)\n",
                prop.name, prop.multiProcessorCount, prop.major, prop.minor, N, MASK);

    // Deterministic synthetic input in [-4, 4]
    for (uint32_t i = 0; i < N; ++i) {
        h_in[i] = static_cast<float>(static_cast<int>(i & 1023u) - 512) / 128.0f;
    }

    float *d_in = nullptr, *d_out = nullptr;
    cudaMalloc(&d_in,  N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float));
    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    constexpr int ITERS = 200;
    float ms_relu = bench_kernel(launch_relu, d_in, d_out, ITERS, start, stop);
    cudaMemcpy(h_out_relu, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

    float ms_gelu = bench_kernel(launch_gelu, d_in, d_out, ITERS, start, stop);
    cudaMemcpy(h_out_gelu, d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

    float ms_lag3 = bench_kernel(launch_lag3, d_in, d_out, ITERS, start, stop);
    cudaMemcpy(h_out_lag,  d_out, N * sizeof(float), cudaMemcpyDeviceToHost);

    std::printf("\nAverage kernel time over %d iterations:\n", ITERS);
    std::printf("  ReLU : %.4f ms\n", ms_relu);
    std::printf("  GELU : %.4f ms\n", ms_gelu);
    std::printf("  Lag3 : %.4f ms  (vs GELU: %.2fx | vs ReLU: %.2fx)\n",
                ms_lag3, ms_gelu / ms_lag3, ms_relu / ms_lag3);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
