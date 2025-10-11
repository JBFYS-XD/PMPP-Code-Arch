
/**
 * @file matrixMul
 * 
 * @version 1.0
 * 
 * @brief P = M * N
 * 
 * @note M (width * width) || N (width * width) || P(width * width)
 * @note 列坐标为 x, 行坐标为 y
 */
__global__ void matrixMul_Kernel(float* M, float* N, float* P, int width) {
    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    if (col < width && row < width) {
        float pVal = 0.;
        for (int i = 0; i < width; i ++) {
            pVal += M[row * width + i] * N[i * width + col];
        }
        P[row * width + col] = pVal;
    }
}

void matrixMul(float* M_h, float* N_h, float* P_h, int width) {
    float* M_d;
    float* N_d;
    float* P_d;

    cudaMalloc(&M_d, sizeof(float) * width * width);
    cudaMalloc(&N_d, sizeof(float) * width * width);
    cudaMalloc(&P_d, sizeof(float) * width * width);

    cudaMemcpy(M_d, M_h, sizeof(float) * width * width, cudaMemcpyHostToDevice);
    cudaMemcpy(N_d, N_h, sizeof(float) * width * width, cudaMemcpyHostToDevice);
    
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((width + threadsPerBlock.x - 1) / threadsPerBlock.x, 
    (width + threadsPerBlock.y - 1) / threadsPerBlock.y);
    
    matrixMul_Kernel<<<blocksPerGrid, threadsPerBlock>>>(M_d, N_d, P_d, width);    
    cudaDeviceSynchronize();

    cudaMemcpy(P_h, P_d, sizeof(float) * width * width, cudaMemcpyDeviceToHost);

    cudaFree(M_d);
    cudaFree(N_d);
    cudaFree(P_d);
}