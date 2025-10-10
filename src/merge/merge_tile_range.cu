#define MAX_GRIDSIZE 32
#define BLOCKSIZE 256
#define TILESIZE BLOCKSIZE * 4

/**
 * @file merge
 * 
 * @version 2.0
 * 
 * @brief 对共享内存缓冲区进行循环复用
 * 
 * @note 书中 tile_size 是局部变量， 共享内存也是动态分配的， 这里直接改为常量了
 * @note 三个函数均有改动
 */
__device__ int co_rank(int k, int* A, int m, int* B, int n, int A_start = 0, int B_start = 0, int mod = INT_MAX) {
    // i 为 A 的下标， j 为 B 的下标
    int i = k < m ? k : m;
    int i_low = 0 > k - n ? 0 : k - n;
    int j = k - i;
    int j_low = 0 > k - m ? 0 : k - m;
    int delat;
    bool active = true;
    while (active) {
        if (i > 0 && j < n && A[(i - 1 + A_start) % mod] > B[(j + B_start) % mod]) {
            delat = ((i - i_low) + 1) >> 1;
            j_low = j;
            i -= delat;
            j += delat;
        } else if (j > 0 && i < m && B[(j - 1 + B_start) % mod] > A[(i + A_start) % mod]) {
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

__device__ void merge_sequential(int* A, int m, int* B, int n, int* C, int A_start = 0, int B_start = 0, int mod = INT_MAX) {
    int i = 0, j = 0, k = 0;
    while (i < m && j < n) {
        if (A[(i + A_start) % mod] <= B[(j + B_start) % mod])
            C[k ++] = A[(A_start + (i ++)) % mod];
        else 
            C[k ++] = B[(B_start + (j ++)) % mod];
    }
    while (i < m)
        C[k ++] = A[(A_start + (i ++)) % mod];
    while (j < n)
        C[k ++] = B[(B_start + (j ++)) % mod];
}

__global__ void merge_Kernel(int* A, int m, int* B, int n, int* C) {

    int tx = threadIdx.x;
    int bx = blockIdx.x;
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ int A_s[TILESIZE];
    __shared__ int B_s[TILESIZE];
    
    int elementsPerBlock = (m + n + gridDim.x - 1) / gridDim.x;
    int C_curr = bx * elementsPerBlock;
    int C_next = min((bx + 1) * elementsPerBlock, (m + n));

    if (tx == 0) {
        A_s[0] = co_rank(C_curr, A, m, B, n);
        A_s[1] = co_rank(C_next, A, m, B, n);
    }
    __syncthreads();
    
    int A_curr = A_s[0];
    int A_next = A_s[1];
    int B_curr = C_curr - A_curr;
    int B_next = C_next - A_next;
    __syncthreads();

    int C_length = C_next - C_curr;
    int A_length = A_next - A_curr;
    int B_length = B_next - B_curr;
    int counter = 0;
    int total_iteration = (C_length + TILESIZE - 1) / TILESIZE;
    int C_completed = 0;
    int A_consumed = 0; // 此处变量意思更接近载入而非被消耗(用于 C 中)
    int B_consumed = 0;
    int A_s_start = 0; // 上一轮消耗的下一位
    int B_s_start = 0;
    int A_s_consumed = TILESIZE; // 上一轮消耗的， 即上一循环未消耗的有 (TILESIZE - A_s_consumed) 个
    int B_s_consumed = TILESIZE;
    while (counter < total_iteration) {
        for (int i = tx; i < A_s_consumed; i += blockDim.x) {
            if (A_curr + A_consumed + i < A_next)
                A_s[(A_s_start + i + (TILESIZE - A_s_consumed)) % TILESIZE] = A[A_curr + A_consumed + i];
        }
        for (int i = tx; i < B_s_consumed; i += blockDim.x) {
            if (B_curr + B_consumed + i < B_next)
                B_s[(B_s_start + i + (TILESIZE - B_s_consumed)) % TILESIZE] = B[B_curr + B_consumed + i];
        }
        __syncthreads();

        int elementsPerThread = (TILESIZE + blockDim.x - 1) / (blockDim.x);
        int k_curr = min(tx * elementsPerThread, C_length - C_completed);
        int k_next = min((tx + 1) * elementsPerThread, C_length - C_completed);
        int i_curr = co_rank(k_curr, A_s, min(A_length - A_consumed, TILESIZE),
                                     B_s, min(B_length - B_consumed, TILESIZE),
                                     A_s_start, B_s_start, TILESIZE);
        int i_next = co_rank(k_next, A_s, min(A_length - A_consumed, TILESIZE),
                                     B_s, min(B_length - B_consumed, TILESIZE),
                                     A_s_start, B_s_start, TILESIZE);
        int j_curr = k_curr - i_curr;
        int j_next = k_next - i_next;
        merge_sequential(&A_s[i_curr], i_next - i_curr, 
                         &B_s[j_curr], j_next - j_curr, 
                         &C[C_curr + C_completed + k_curr],
                         A_s_start + i_curr, B_s_start + j_curr, TILESIZE);

        counter ++;
        A_s_consumed = co_rank(min(TILESIZE, C_length - C_completed),
                               A_s, min(TILESIZE, A_length - A_consumed),
                               B_s, min(TILESIZE, B_length - B_consumed),
                               A_s_start, B_s_start, TILESIZE);
        B_s_consumed = min(TILESIZE, C_length - C_completed) - A_s_consumed;
        C_completed += min(TILESIZE, C_length - C_completed);
        A_consumed += A_s_consumed;
        B_consumed += B_s_consumed;
        A_s_start = (A_s_start + A_s_consumed) % TILESIZE;
        B_s_start = (B_s_start + B_s_consumed) % TILESIZE;
        __syncthreads();
    }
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
    int blocksPerGrid = min(MAX_GRIDSIZE, ((m + n) + threadsPerBlock - 1) / threadsPerBlock);

    merge_Kernel<<<blocksPerGrid, threadsPerBlock>>>(A_d, m, B_d, n, C_d);
    cudaDeviceSynchronize();

    cudaMemcpy(C_h, C_d, sizeof(int) * (m + n), cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}