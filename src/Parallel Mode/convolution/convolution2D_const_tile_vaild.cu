#define FILTER_RADIUS 2
#define N_TILE_DIM 32
#define P_TILE_DIM (N_TILE_DIM - 2 * (FILTER_RADIUS))


/**
 * @file convolution2D_const_tile_vaild
 * 
 * @version 3.1
 * 
 * @brief tile 进一步优化
 * 
 * @note 只能事先定死卷积核的半径且不能太大
 * @note N (height, width) || F (2 * r + 1, 2 * r + 1) || P (height, width)
 * @note 此 pmpp 中的代码有迷惑性， 虽然输出块 P 与输入块 N 的矩阵大小相同， 
 *       但却是实现了一个 vaild convolution 存在了原矩阵左上角[0 ~ height - 2 * r - 1][0 ~ width - 2 * r - 1],
 *       存在此问题在于 line45 的 row * width, 或是便于统一测试保留。
 */

__constant__ float F[2 * FILTER_RADIUS + 1][2 * FILTER_RADIUS + 1];

__global__ void convolution2D_Kernel(float* N, float* P, int r, int width, int height) {
    int col = P_TILE_DIM * blockIdx.x + threadIdx.x - FILTER_RADIUS;
    int row = P_TILE_DIM * blockIdx.y + threadIdx.y - FILTER_RADIUS;
    __shared__ float N_s[N_TILE_DIM][N_TILE_DIM];
    
    if (0 <= row && row < height && 0 <= col && col < width) {
        N_s[threadIdx.y][threadIdx.x] = N[row * width + col];
    } else {
        N_s[threadIdx.y][threadIdx.x] = 0.;
    }
    __syncthreads();

    int tileCol = threadIdx.x - FILTER_RADIUS;
    int tileRow = threadIdx.y - FILTER_RADIUS;
    if (0 <= col && col < width && 0 <= row && row < height) {
        if (0 <= tileCol && tileCol < P_TILE_DIM && 0 <= tileRow && tileRow < P_TILE_DIM) {
            float pval = 0.;
            for (int frow = 0; frow < 2 * r + 1; frow ++) {
                for (int fcol = 0; fcol < 2 * r + 1; fcol ++) {
                    pval += F[frow][fcol] * N_s[tileRow + frow][tileCol + fcol];
                }
            }
            P[row * width + col] = pval;
        }
    }
}

void convolution2D(float* N_h, float* F_h, float* P_h, int r, int width, int height) {
    float* N_d;
    float* P_d;

    cudaMalloc(&N_d, sizeof(float) * width * height);
    cudaMalloc(&P_d, sizeof(float) * width * height);
    
    // 防止存入垃圾碎片
    cudaMemset(P_d, 0, sizeof(float) * width * height);
    
    cudaMemcpy(N_d, N_h, sizeof(float) * width * height, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(F, F_h, sizeof(float) * (2 * r + 1) * (2 * r + 1));

    dim3 threadsPerBlock(N_TILE_DIM, N_TILE_DIM);
    dim3 blocksPerGrid(((width - 2 * r) + P_TILE_DIM - 1) / P_TILE_DIM,
                        ((height - 2 * r) + P_TILE_DIM - 1) / P_TILE_DIM);

    convolution2D_Kernel<<<blocksPerGrid, threadsPerBlock>>>(N_d, P_d, r, width, height);
    cudaDeviceSynchronize();

    cudaMemcpy(P_h, P_d, sizeof(float) * width * height, cudaMemcpyDeviceToHost);

    cudaFree(N_d);
    cudaFree(P_d);
}