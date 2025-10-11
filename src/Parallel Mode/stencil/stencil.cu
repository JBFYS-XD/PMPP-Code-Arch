#define STENCIL_RADIUS 1

/**
 * @file stencil
 * 
 * @version 1.0
 * 
 * @brief 3 维 7 点 stencil 模板基础实现 STENCIL_RADIUS = 1
 * 
 * @note 7 点的系数值存入常量里
 * @note in (N, N, N) || out (N, N, N)
 * @note vaild stencil 操作存于 
 *          out[1 ~ N - 1 - STENCIL_RADIUS][1 ~ N - 1 - STENCIL_RADIUS][1 ~ N - 1 - STENCIL_RADIUS]
 */

__constant__ float c[1 + 6 * STENCIL_RADIUS] = {0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
__global__ void stencil_Kernel(float* in, float* out, int N) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int j = blockDim.y * blockIdx.y + threadIdx.y;
    int k = blockDim.z * blockIdx.z + threadIdx.z;
    if (0 < i && i < N - 1 && 0 < j && j < N - 1 && 0 < k && k < N - 1) {
        out[k * N * N + j * N + i] = c[0] * in[k * N * N + j * N + i]
                                   + c[1] * in[k * N * N + j * N + (i - 1)]
                                   + c[2] * in[k * N * N + j * N + (i + 1)]
                                   + c[3] * in[k * N * N + (j - 1) * N + i]
                                   + c[4] * in[k * N * N + (j + 1) * N + i]
                                   + c[5] * in[(k - 1) * N * N + j * N + i]
                                   + c[6] * in[(k + 1) * N * N + j * N + i];
    }
}

void stencil(float* in_h, float* out_h, int N) {
    float* in_d;
    float* out_d;

    cudaMalloc(&in_d, sizeof(float) * N * N * N);
    cudaMalloc(&out_d, sizeof(float) * N * N * N);
    
    cudaMemset(out_d, 0, sizeof(float) * N * N * N);

    cudaMemcpy(in_d, in_h, sizeof(float) * N * N * N, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(8, 8, 8);
    dim3 blocksPerGird((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                        (N + threadsPerBlock.y - 1) / threadsPerBlock.y,
                        (N + threadsPerBlock.z - 1) / threadsPerBlock.z);

    stencil_Kernel<<<blocksPerGird, threadsPerBlock>>>(in_d, out_d, N);
    cudaDeviceSynchronize();

    cudaFree(in_d);
    cudaFree(out_d);
}