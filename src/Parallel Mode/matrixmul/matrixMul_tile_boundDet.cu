#define TILE_WIDTH 16

/**
 * @file matrixMul_tile_boundDet
 * 
 * @version 3.0
 * 
 * @brief 加入边缘检测适用于任意长度的 width
 */
__global__ void matrixMul_Kernel(float* M, float* N, float* P, int width) {
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x, by = blockIdx.y;

    int col = blockDim.x * bx + tx;
    int row = blockDim.y * by + ty;

    float pVal = 0.;
    for (int i = 0; i < width; i += TILE_WIDTH) {
        if (row < width && (i + tx) < width)
            Mds[ty][tx] = M[row * width + (i + tx)];
        else Mds[ty][tx] = 0.;
        if ((i + ty) < width && col < width)
            Nds[ty][tx] = N[(i + ty) * width + col];
        else Nds[ty][tx] = 0.;
        __syncthreads();
        
        for (int j = 0; j < TILE_WIDTH; j ++) {
            pVal += Mds[ty][j] * Nds[j][tx];
        }
        __syncthreads();
    }
    if (row < width && col < width)
        P[row * width + col] = pVal;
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