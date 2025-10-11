#define STENCIL_RADIUS 1
#define IN_TILE_DIM 8
#define OUT_TILE_DIM (IN_TILE_DIM - 2 * STENCIL_RADIUS)

/**
 * @file stencil_tile_coarsen
 * 
 * @version 3.0
 * 
 * @brief 粗化优化
 * 
 * @note 7 点的系数值存入常量里
 * @note in (N, N, N) || out (N, N, N)
 * @note vaild stencil 操作存于 
 *          out[1 ~ N - 1 - STENCIL_RADIUS][1 ~ N - 1 - STENCIL_RADIUS][1 ~ N - 1 - STENCIL_RADIUS]
 */

__constant__ float c[1 + 6 * STENCIL_RADIUS] = {0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
__global__ void stencil_Kernel(float* in, float* out, int N) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;

    int i = OUT_TILE_DIM * blockIdx.x + threadIdx.x - STENCIL_RADIUS;
    int j = OUT_TILE_DIM * blockIdx.y + threadIdx.y - STENCIL_RADIUS;
    int kStart = OUT_TILE_DIM * blockIdx.z;

    __shared__ float inPrev_s[IN_TILE_DIM][IN_TILE_DIM];
    __shared__ float inCurr_s[IN_TILE_DIM][IN_TILE_DIM];
    __shared__ float inNext_s[IN_TILE_DIM][IN_TILE_DIM];

    if (0 <= i && i < N && 0 <= j && j < N && 0 <= (kStart - 1) && (kStart - 1) < N) {
        inPrev_s[ty][tx] = in[(kStart - 1) * N * N + j * N + i];
    }
    if (0 <= i && i < N && 0 <= j && j < N && 0 <= (kStart) && (kStart) < N) {
        inCurr_s[ty][tx] = in[(kStart) * N * N + j * N + i];
    }
    for (int k = kStart; k < kStart + OUT_TILE_DIM; k ++) {
        if (0 <= i && i < N && 0 <= j && j < N && 0 <= (kStart + 1) && (kStart) < N) {
            inNext_s[ty][tx] = in[(kStart + 1) * N * N + j * N + i];
        }
        __syncthreads();
        if (0 < i && i < N - 1 && 0 < j && j < N - 1 && 0 < k && k < N - 1) {
            if (
                0 < tx && tx < IN_TILE_DIM - 1 &&
                0 < ty && ty < IN_TILE_DIM - 1 &&
                0 < tz && tz < IN_TILE_DIM - 1 
            ) {
                out[k * N * N + j * N + i] = c[0] * inCurr_s[ty][tx]
                                           + c[1] * inCurr_s[ty][tx - 1]
                                           + c[2] * inCurr_s[ty][tx + 1]
                                           + c[3] * inCurr_s[ty - 1][tx]
                                           + c[4] * inCurr_s[ty + 1][tx]
                                           + c[5] * inPrev_s[ty][tx]
                                           + c[6] * inNext_s[ty][tx];
            }
        }
        __syncthreads();
        inPrev_s[ty][tx] = inCurr_s[ty][tx];
        inCurr_s[ty][tx] = inNext_s[ty][tx];
    }
}

void stencil(float* in_h, float* out_h, int N) {
    float* in_d;
    float* out_d;

    cudaMalloc(&in_d, sizeof(float) * N * N * N);
    cudaMalloc(&out_d, sizeof(float) * N * N * N);
    
    cudaMemset(out_d, 0, sizeof(float) * N * N * N);

    cudaMemcpy(in_d, in_h, sizeof(float) * N * N * N, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(IN_TILE_DIM, IN_TILE_DIM, 1);
    dim3 blocksPerGird((N + OUT_TILE_DIM - 1) / OUT_TILE_DIM,
                        (N + OUT_TILE_DIM - 1) / OUT_TILE_DIM,
                        (N + OUT_TILE_DIM - 1) / OUT_TILE_DIM);

    stencil_Kernel<<<blocksPerGird, threadsPerBlock>>>(in_d, out_d, N);
    cudaDeviceSynchronize();

    cudaFree(in_d);
    cudaFree(out_d);
}