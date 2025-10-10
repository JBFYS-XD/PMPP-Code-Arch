
/**
 * @file convolution2D_same
 * 
 * @version 1.0
 * 
 * @brief 二维卷积
 * 
 * @note N (height, width) || F (2 * r + 1, 2 * r + 1) || P (height, width)
 * @note (width, height) ≡ (0, 0) (mod (blockDim.x, blockDim.y))
 */
__global__ void convolution2D_Kernel(float* N, float* F, float* P, int r, int width, int height) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    float pval = 0.;
    for (int frow = 0; frow < 2 * r + 1; frow ++) {
        for (int fcol = 0; fcol < 2 * r + 1; fcol ++) {
            int ncol = col - r + fcol;
            int nrow = row - r + frow;
            if (0 <= ncol && ncol < width && 0 <= nrow && nrow < height)
                pval += N[nrow * width + ncol] * F[frow * (2 * r + 1) + fcol];
        }
    }
    P[row * width + col] = pval;
}

void convolution2D(float* N_h, float* F_h, float* P_h, int r, int width, int height) {
    float* N_d;
    float* F_d;
    float* P_d;

    cudaMalloc(&N_d, sizeof(float) * width * height);
    cudaMalloc(&F_d, sizeof(float) * (2 * r + 1) * (2 * r + 1));
    cudaMalloc(&P_d, sizeof(float) * width * height);

    cudaMemcpy(N_d, N_h, sizeof(float) * width * height, cudaMemcpyHostToDevice);
    cudaMemcpy(F_d, F_h, sizeof(float) * (2 * r + 1) * (2 * r + 1), cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x,
                        (height + threadsPerBlock.y - 1) / threadsPerBlock.y);

    convolution2D_Kernel<<<blocksPerGrid, threadsPerBlock>>>(N_d, F_d, P_d, r, width, height);
    cudaDeviceSynchronize();

    cudaMemcpy(P_h, P_d, sizeof(float) * width * height, cudaMemcpyDeviceToHost);

    cudaFree(N_d);
    cudaFree(F_d);
    cudaFree(P_d);
}