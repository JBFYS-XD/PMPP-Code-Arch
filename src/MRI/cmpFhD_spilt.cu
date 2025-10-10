#define FHD_THREADS_PER_BLOCK 1024
#define GPU_PI __acos(-1)

/**
 * @file cmpFhD
 * 
 * @version 1.0
 * 
 * @brief 并行优化 MRI 重建中伴随算子 FhD 的计算
 * 
 * @note 利用 FFT 优化过的矩阵乘(matrix-free)， 此步骤已经是逆变换的步骤了
 * @note FFT 比较简单的优化：高精度整数乘 就是这一优化的实践之一
 * @note M ≡ 0 mod FHD_THREADS_PER_BLOCK
 * @note N ≡ 0 mod FHD_THREADS_PER_BLOCK
 */

__global__ void cmpMu_Kernel(float* rPhi, float* iPhi, float* rD, float* iD, float* rMu, float* iMu) {
    int m = blockDim.x * blockIdx.x + threadIdx.x;
    rMu[m] = rPhi[m] * rD[m] + iPhi[m] * iD[m];
    iMu[m] = rPhi[m] * iD[m] - iPhi[m] * rD[m];
}

__global__ void cmpFhD_Kernel(
    float* kx, float* ky, float* kz, float* x, float* y, float* z,
    float* rMu, float* iMu, float* rFhD, float* iFhD, int M
) {
    int n = blockDim.x * blockIdx.x + threadIdx.x;
    for (int m = 0; m < M; m ++) {
        float expFhD = 2 * GPU_PI  * (kx[m] * x[n] + ky[m] * y[n] + kz[m] * z[n]);
        float cArg = __cos(expFhD);
        float sArg = __sin(expFhD);
        rFhD[n] += rMu[m] * cArg - iMu[m] * sArg;
        iFhD[n] += iMu[m] * cArg + rMu[m] * sArg;
    }
}

void cmpFhD(
    float* rPhi_h, float* iPhi_h, float* rD_h, float* iD_h,
    float* kx_h, float* ky_h, float* kz_h, float* x_h, float* y_h, float* z_h,
    float* rMu_h, float* iMu_h, float* rFhD_h, float* iFhD_h, int N, int M
) {

    float* rPhi_d;
    float* iPhi_d; 
    float* rD_d; 
    float* iD_d;
    float* kx_d; 
    float* ky_d; 
    float* kz_d; 
    float* x_d; 
    float* y_d; 
    float* z_d;
    float* rMu_d; 
    float* iMu_d; 
    float* rFhD_d; 
    float* iFhD_d;

    cudaMalloc(&rPhi_d, sizeof(float) * M);
    cudaMalloc(&iPhi_d, sizeof(float) * M);
    cudaMalloc(&rD_d, sizeof(float) * M);
    cudaMalloc(&iD_d, sizeof(float) * M);
    cudaMalloc(&kx_d, sizeof(float) * M);
    cudaMalloc(&ky_d, sizeof(float) * M);
    cudaMalloc(&kz_d, sizeof(float) * M);
    cudaMalloc(&x_d, sizeof(float) * N);
    cudaMalloc(&y_d, sizeof(float) * N);
    cudaMalloc(&z_d, sizeof(float) * N);
    cudaMalloc(&rMu_d, sizeof(float) * M);
    cudaMalloc(&iMu_d, sizeof(float) * M);
    cudaMalloc(&rFhD_d, sizeof(float) * N);
    cudaMalloc(&iFhD_d, sizeof(float) * N);

    cudaMemset(rFhD_d, 0, sizeof(float) * N);
    cudaMemset(iFhD_d, 0, sizeof(float) * N);

    cudaMemcpy(rPhi_d, rPhi_h, sizeof(float) * M, cudaMemcpyHostToDevice);
    cudaMemcpy(iPhi_d, iPhi_h, sizeof(float) * M, cudaMemcpyHostToDevice);
    cudaMemcpy(rD_d, rD_h, sizeof(float) * M, cudaMemcpyHostToDevice);
    cudaMemcpy(iD_d, iD_h, sizeof(float) * M, cudaMemcpyHostToDevice);
    cudaMemcpy(kx_d, kx_h, sizeof(float) * M, cudaMemcpyHostToDevice);
    cudaMemcpy(ky_d, ky_h, sizeof(float) * M, cudaMemcpyHostToDevice);
    cudaMemcpy(kz_d, kz_h, sizeof(float) * M, cudaMemcpyHostToDevice);
    cudaMemcpy(x_d, x_h, sizeof(float) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(y_d, y_h, sizeof(float) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(z_d, z_h, sizeof(float) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(rMu_d, rMu_h, sizeof(float) * M, cudaMemcpyHostToDevice);
    cudaMemcpy(iMu_d, iMu_h, sizeof(float) * M, cudaMemcpyHostToDevice);

    int blockSize = FHD_THREADS_PER_BLOCK;
    
    int gridSize = (M + blockSize - 1) / M;
    cmpMu_Kernel<<<gridSize, blockSize>>> (rPhi_d, iPhi_d, rD_d, iD_d, rMu_d, iMu_d);
    cudaDeviceSynchronize();

    gridSize = (N + blockSize - 1) / N;
    cmpFhD_Kernel<<<gridSize, blockSize>>>(
        kx_d, ky_d, kz_d, x_d, y_d, z_d,
        rMu_d, iMu_d, rFhD_d, iFhD_d, M
    );
    cudaDeviceSynchronize();

    cudaMemcpy(rFhD_h, rFhD_d, sizeof(float) * N, cudaMemcpyDeviceToHost);
    cudaMemcpy(iFhD_h, iFhD_d, sizeof(float) * N, cudaMemcpyDeviceToHost);

    cudaFree(rPhi_d);
    cudaFree(iPhi_d); 
    cudaFree(rD_d); 
    cudaFree(iD_d);
    cudaFree(kx_d); 
    cudaFree(ky_d); 
    cudaFree(kz_d); 
    cudaFree(x_d); 
    cudaFree(y_d); 
    cudaFree(z_d);
    cudaFree(rMu_d); 
    cudaFree(iMu_d); 
    cudaFree(rFhD_d); 
    cudaFree(iFhD_d);
}