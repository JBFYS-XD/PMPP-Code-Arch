#define FILTER_RADIUS 2
#define TILE_DIM 32

/**
 * @file convolution2D_const_tile_same
 * 
 * @version 3.2
 * 
 * @brief tile + 单元缓存优化(缓存优化 global 访存)
 * 
 * @note 只能事先定死卷积核的半径且不能太大
 * @note N (height, width) || F (2 * r + 1, 2 * r + 1) || P (height, width)
 * @note (width, height) ≡ (0, 0) (mod (blockDim.x, blockDim.y))
 */

__constant__ float F[2 * FILTER_RADIUS + 1][2 * FILTER_RADIUS + 1];

__global__ void convolution2D_Kernel(float* N, float* P, int r, int width, int height) {
    int col = TILE_DIM * blockIdx.x + threadIdx.x;
    int row = TILE_DIM * blockIdx.y + threadIdx.y;
    __shared__ float N_s[TILE_DIM][TILE_DIM];
    if (col < width && row < height) {
        N_s[threadIdx.y][threadIdx.x] = N[row * width + col];
    } else {
        N_s[threadIdx.y][threadIdx.x] = 0.;
    }
    __syncthreads();
    if (col < width && row < height) {
        float pval = 0.;
        for (int frow = 0; frow < 2 * r + 1; frow ++) {
            for (int fcol = 0; fcol < 2 * r + 1; fcol ++) {
                if (
                    0 <= threadIdx.y - FILTER_RADIUS + frow &&
                    threadIdx.y - FILTER_RADIUS + frow < TILE_DIM &&
                    0 <= threadIdx.x - FILTER_RADIUS + fcol &&
                    threadIdx.x - FILTER_RADIUS + fcol < TILE_DIM
                ) {

                    pval += N_s[threadIdx.y - FILTER_RADIUS + frow][threadIdx.x - FILTER_RADIUS + fcol] 
                            * F[frow][fcol];
                } else if (
                    0 <= row - FILTER_RADIUS + frow &&
                    row - FILTER_RADIUS + frow < height &&
                    0 <= col - FILTER_RADIUS + fcol &&
                    col - FILTER_RADIUS + fcol < width
                ) {
                    pval += N[(row - FILTER_RADIUS + frow) * width + col - FILTER_RADIUS + fcol]
                            * F[frow][fcol];
                }
            }
        }
        P[row * width + col] = pval;
    }
}

void convolution2D(float* N_h, float* F_h, float* P_h, int r, int width, int height) {
    float* N_d;
    float* P_d;

    cudaMalloc(&N_d, sizeof(float) * width * height);
    cudaMalloc(&P_d, sizeof(float) * width * height);

    cudaMemcpy(N_d, N_h, sizeof(float) * width * height, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(F, F_h, sizeof(float) * (2 * r + 1) * (2 * r + 1));

    dim3 threadsPerBlock(32, 32);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
                        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    convolution2D_Kernel<<<blocksPerGrid, threadsPerBlock>>>(N_d, P_d, r, width, height);
    cudaDeviceSynchronize();

    cudaMemcpy(P_h, P_d, sizeof(float) * width * height, cudaMemcpyDeviceToHost);

    cudaFree(N_d);
    cudaFree(P_d);
}