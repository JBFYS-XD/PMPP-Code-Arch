#define FILTER_RADIUS 2

/**
 * @file convolution2D_const_same
 * 
 * @version 2.0
 * 
 * @brief 通过常量优化 2 维卷积 kernel
 * 
 * @note 只能事先定死卷积核的半径且不能太大
 * @note N (height, width) || F (2 * r + 1, 2 * r + 1) || P (height, width)
 * @note (width, height) ≡ (0, 0) (mod (blockDim.x, blockDim.y))
 */

__constant__ float F[2 * FILTER_RADIUS + 1][2 * FILTER_RADIUS + 1];

__global__ void convolution2D_Kernel(float* N, float* P, int r, int width, int height) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    float pval = 0.;
    for (int frow = 0; frow < 2 * r + 1; frow ++) {
        for (int fcol = 0; fcol < 2 * r + 1; fcol ++) {
            int ncol = col - r + fcol;
            int nrow = row - r + frow;
            if (0 <= ncol && ncol < width && 0 <= nrow && nrow < height)
                pval += N[nrow * width + ncol] * F[frow][fcol];
        }
    }
    P[row * width + col] = pval;
}

void convolution2D(float* N_h, float* F_h, float* P_h, int r, int width, int height) {
    float* N_d;
    float* P_d;

    cudaMalloc(&N_d, sizeof(float) * width * height);
    cudaMalloc(&P_d, sizeof(float) * width * height);

    cudaMemcpy(N_d, N_h, sizeof(float) * width * height, cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(F, F_h, sizeof(float) * (2 * r + 1) * (2 * r + 1));

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
                        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    convolution2D_Kernel<<<blocksPerGrid, threadsPerBlock>>>(N_d, P_d, r, width, height);
    cudaDeviceSynchronize();

    cudaMemcpy(P_h, P_d, sizeof(float) * width * height, cudaMemcpyDeviceToHost);

    cudaFree(N_d);
    cudaFree(P_d);
}