#define TILE_WIDTH 16

/**
 * @file convLayerForward
 * 
 * @version 1.0
 * 
 * @brief 深度学习前向传播的并行传播方法
 * 
 * @note N                                              分的批次数
 * @note X_h (C, H, W)                                  每批次的输入特征图 (特征图数量， 特征图高度， 特征图宽度)
 * @note W_h (M, C, K, K)                               2D 滤波器 (用于输出图的数量， 用于输入图的数量， 滤波器高度， 滤波器宽度)
 * @note Y_h (M, H_out(H - K + 1), W_out(W - K + 1))    每批次的输出特征图 (特征图数量， 特征图高度， 特征图宽度)
 * @note (H_out, W_out) ≡ (0, 0) mod (TILE_WIDTH, TILE_WIDTH)
 */


__global__ void convLayerForward_Kernel(int N, int M, int C, int H, int W, int K, int W_grid, float* X, float* F, float* Y) {
    int H_out = H - K + 1;
    int W_out = W - K + 1;

    int m = blockIdx.x;
    int h = (blockIdx.y / W_grid) * TILE_WIDTH + threadIdx.y;
    int w = (blockIdx.y % W_grid) * TILE_WIDTH + threadIdx.x;
    int n = blockIdx.z;

    float acc = 0;
    for (int c = 0; c < C; c ++) {
        for (int p = 0; p < K; p ++) {
            for (int q = 0; q < K; q ++) {
                int idx_X = (((n * C) + c) * H + (h + p)) * W + (w + q);
                int idx_F = (((m * C) + c) * K + p) * K + q;
                acc += X[idx_X] * F[idx_F];
            }
        }
    }
    int idx_Y = (((n * M) + m) * H_out + h) * W_out + w;
    Y[idx_Y] = acc; 
}

void convLayerForward(int N, int M, int C, int H, int W, int K, float* X_h, float* F_h, float* Y_h) {
    int H_out = H - K + 1;
    int W_out = W - K + 1;
    
    float* X_d;
    float* F_d;
    float* Y_d;
    
    cudaMalloc(&X_d, sizeof(float) * N * C * H * W);
    cudaMalloc(&F_d, sizeof(float) * M * C * K * K);
    cudaMalloc(&Y_d, sizeof(float) * N * M * H_out * W_out);
    
    cudaMemcpy(X_d, X_h, sizeof(float) * N * C * H * W, cudaMemcpyHostToDevice);
    cudaMemcpy(F_d, F_h, sizeof(float) * M * C * K * K, cudaMemcpyHostToDevice);
    
    int H_grid = H_out / TILE_WIDTH;
    int W_grid = W_out / TILE_WIDTH;
    int T = H_grid * W_grid;

    dim3 blockSize(TILE_WIDTH, TILE_WIDTH, 1);
    dim3 gridSize(M, T, N);

    convLayerForward_Kernel<<<gridSize, blockSize>>>(N, M, C, H, W, K, W_grid, X_d, F_d, Y_d);
    cudaDeviceSynchronize();

    cudaMemcpy(Y_h, Y_d, sizeof(float) * N * M * H_out * W_out, cudaMemcpyDeviceToHost);

    cudaFree(X_d);
    cudaFree(F_d);
    cudaFree(Y_d);
}