#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

static constexpr uint32_t N        = 64;
static constexpr float    MY_QUAN  = 0.15f;
static constexpr float    STEP_IN  = 1.0f;

// Static host buffers (no malloc)
static float h_in[N];
static float h_y1[N];
static float h_y2[N];
static float h_y3[N];

__global__ void fused_lag3_kernel(const float* __restrict__ x,
                                  float* __restrict__ y1_out,
                                  float* __restrict__ y2_out,
                                  float* __restrict__ y3_out,
                                  uint32_t n,
                                  float alpha) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float y1 = 0.0f;
    float y2 = 0.0f;
    float y3 = 0.0f;
    float y = 0.0f;    

    // True cascaded 3-stage lag across samples 0..i (step response)
    for (uint32_t k = 0; k <= i; ++k) {
        float xk = x[k];
        
        /*
        y1 = __fmaf_rn(alpha, (xk - y1), y1);
        y2 = __fmaf_rn(alpha, (xk - y2), y2);
        y3 = __fmaf_rn(alpha, (xk - y3), y3);
        */
        y = __fmaf_rn(alpha, (xk - y), y);
        /*
        y = __fmaf_rn(alpha, (xk - y), y);
        y = __fmaf_rn(alpha, (xk - y), y);*/
       

    }

    y1_out[i] = y;
    y2_out[i] = y2;
    y3_out[i] = y3;
}

int main() {
    for (uint32_t i = 0; i < N; ++i) {
        h_in[i] = STEP_IN;
    }

    float *d_in = nullptr, *d_y1 = nullptr, *d_y2 = nullptr, *d_y3 = nullptr;
    cudaMalloc(&d_in, N * sizeof(float));
    cudaMalloc(&d_y1, N * sizeof(float));
    cudaMalloc(&d_y2, N * sizeof(float));
    cudaMalloc(&d_y3, N * sizeof(float));

    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);
    fused_lag3_kernel<<<1, N>>>(d_in, d_y1, d_y2, d_y3, N, MY_QUAN);
    cudaDeviceSynchronize();

    cudaMemcpy(h_y1, d_y1, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y2, d_y2, N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y3, d_y3, N * sizeof(float), cudaMemcpyDeviceToHost);

    FILE* fp = std::fopen("fused_lag.txt", "w");
    if (!fp) {
        std::perror("fopen fused_lag.txt");
        return 1;
    }

    std::fprintf(fp, "%-6s %-12s %-12s %-12s\n", "idx", "y1", "y2", "y3");
    for (uint32_t i = 0; i < N; ++i) {
        std::fprintf(fp, "%-6u %-12.6f %-12.6f %-12.6f\n", i, h_y1[i], h_y2[i], h_y3[i]);
    }
    std::fclose(fp);

    cudaFree(d_in);
    cudaFree(d_y1);
    cudaFree(d_y2);
    cudaFree(d_y3);
    return 0;
}
