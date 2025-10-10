
/**
 * @file unroll
 * 
 * @version 1.0
 * 
 * @brief 展开 X 变量， 便于使用 GEMM 进一步加速
 * 
 */

__global__ void unroll_Kernel(int C, int H, int W, int K, float* X, float* X_unroll) {
    int idx  = blockDim.x * blockIdx.x + threadIdx.x;
    int H_out = H - K + 1;
    int W_out = W - K + 1;
    int W_unroll = H_out * W_out;

    if (idx < C * W_unroll) {
        int c = idx / W_unroll;
        int w_unroll = idx % W_unroll;
        int h_out = w_unroll / W_out;
        int w_out = w_unroll % W_out;
        int w_base = c * K * K;
        for (int p = 0; p < K; p ++) {
            for (int q = 0; q < K; q ++) {
                int h_unroll = w_base + p * K + q;
                int idx_X_unroll = h_unroll * W_unroll + w_unroll;
                int idx_X = ((c * H) + (h_out + p)) * W + (w_out + q);  
                X_unroll[idx_X_unroll] = X[idx_X];
            }
        }
    }
}

void unroll(int C, int H, int W, int K, float* X_h, float* X_unroll_h) {
    int H_out = H - K + 1;
    int W_out = W - K + 1;
    int H_unroll = K * K * C;
    int W_unroll = H_out * W_out;
    
    float* X_d;
    float* X_unroll_d;

    cudaMalloc(&X_d, sizeof(float) * C * H * W);
    cudaMalloc(&X_unroll_d, sizeof(float) * H_unroll * W_unroll);

    cudaMemcpy(X_d, X_h, sizeof(float) * C * H * W, cudaMemcpyHostToDevice);
    
    int blockSize = 256;
    int gridSize = (C * W_unroll + blockSize - 1) / blockSize;
    
    unroll_Kernel<<<gridSize, blockSize>>>(C, H, W, K, X_d, X_unroll_d);
    cudaDeviceSynchronize();
    
    cudaMemcpy(X_unroll_h, X_unroll_d, sizeof(float) * H_unroll * W_unroll, cudaMemcpyDeviceToHost);

    cudaFree(X_d);
    cudaFree(X_unroll_d);
}