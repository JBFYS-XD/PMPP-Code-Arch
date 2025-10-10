
/**
 * @file merge
 * 
 * @version 1.0
 * 
 * @brief 利用二分秩实现的并行归并
 * 
 * @note 单线程块解决， 即 GridDim == 1
 * @note 书中对 ceil 的使用有点问题， 建议在分子上乘一个 1.0
 */
__device__ int co_rank(int k, int* A, int m, int* B, int n) {
    // i 为 A 的下标， j 为 B 的下标
    int i = k < m ? k : m;
    int i_low = 0 > k - n ? 0 : k - n;
    int j = k - i;
    int j_low = 0 > k - m ? 0 : k - m;
    int delat;
    bool active = true;
    while (active) {
        if (i > 0 && j < n && A[i - 1] > B[j]) {
            delat = ((i - i_low) + 1) >> 1;
            j_low = j;
            i -= delat;
            j += delat;
        } else if (j > 0 && i < m && B[j - 1] > A[i]) {
            delat = ((j - j_low) + 1) >> 1;
            i_low = i;
            j -= delat;
            i += delat;
        } else {
            active = false;
        }
     }
    return i;
}

__device__ void merge_sequential(int* A, int m, int* B, int n, int* C) {
    int i = 0, j = 0, k = 0;
    while (i < m && j < n) {
        if (A[i] <= B[j])
            C[k ++] = A[i ++];
        else 
            C[k ++] = B[j ++];
    }
    while (i < m)
        C[k ++] = A[i ++];
    while (j < m)
        C[k ++] = B[j ++];
}

__global__ void merge_Kernel(int* A, int m, int* B, int n, int* C) {
    int tx = threadIdx.x;
    // int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int elementsPerThread = (m + n + gridDim.x * blockDim.x - 1) / (gridDim.x * blockDim.x);
    int k_curr = tx * elementsPerThread;
    int k_next = min((tx + 1) * elementsPerThread, m + n);
    int i_curr = co_rank(k_curr, A, m, B, n);
    int i_next = co_rank(k_next, A, m, B, n);
    int j_curr = k_curr - i_curr;
    int j_next = k_next - i_next;
    merge_sequential(&A[i_curr], i_next - i_curr, &B[j_curr], j_next - j_curr, &C[k_curr]);
}

void merge(int* A_h, int m, int* B_h, int n, int* C_h) {
    int* A_d;
    int* B_d;
    int* C_d;

    cudaMalloc(&A_d, sizeof(int) * m);
    cudaMalloc(&B_d, sizeof(int) * n);
    cudaMalloc(&C_d, sizeof(int) * (m + n));

    cudaMemcpy(A_d, A_h, sizeof(int) * m, cudaMemcpyHostToDevice);
    cudaMemcpy(B_d, B_h, sizeof(int) * n, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = 1;

    merge_Kernel<<<blocksPerGrid, threadsPerBlock>>>(A_d, m, B_d, n, C_d);
    cudaDeviceSynchronize();

    cudaMemcpy(C_h, C_d, sizeof(int) * (m + n), cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}