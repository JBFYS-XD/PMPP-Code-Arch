#define BLOCKSIZE 256

/**
 * @file scan_Kogge-Stone
 * 
 * @version 2.1
 * 
 * @brief 这里以基础的 Kogge-Stone 进行多块协同
 *
 * @note 进行多层 scan(多次启动， 直至层数据量可以一个块解决)
 * @note 对于 exclude 只有第一层会进行 exclue, 所以这里只展示 include
 * @note 任意长度的 scan 分两步， 全局上的向上规约和向下传播(忽然感觉像 Brent-Kung), 核内用 Kogge-Stone
 * @note 因为第二步会涉及较多跨块操作而第一步分步没有跨块操作，所以第一步直接在 input 进行， 第二步再写至 output 
 */

__global__ void scan_Kernel(float* input, int N, int gStride) {
    int tx = threadIdx.x;
    int idx = (blockDim.x * blockIdx.x + threadIdx.x + 1) * gStride - 1;

    __shared__ float smem[BLOCKSIZE];

    if (idx < N)
        smem[tx] = input[idx];
    else
        smem[tx] = 0.;

    for (int stride = 0; stride < BLOCKSIZE; stride <<= 1) {
        __syncthreads();
        float tmp = 0.;
        if (tx >= stride) {
            tmp = smem[tx] + smem[tx - stride];
        }
        __syncthreads();
        if (tx >= stride)
            smem[tx] = tmp;
    }
    if (idx < N)
        input[idx] = smem[tx];
}

__global__ void scan_broadcast_Kernel(float* input, float* output, int N) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < N) {
        int val = idx < N ? input[idx] : 0.;
        for (int stride = BLOCKSIZE; stride < N; stride *= BLOCKSIZE) {
            int pos = (idx + 1) / stride;
            if (pos == 0 || (pos + 1 % stride) == 0) continue;
            val += input[pos * stride - 1];
        }
        output[idx] = val;
    }
}

void scan(float* input_h, float* output_h, int N) {
    float* input_d;
    float* output_d;

    cudaMalloc(&input_d, sizeof(float) * N);
    cudaMalloc(&output_d, sizeof(float) * N);

    cudaMemcpy(input_d, input_h, sizeof(float) * N, cudaMemcpyHostToDevice);

    
    for (int gStride = 1; gStride < N; gStride *= BLOCKSIZE) {
        int oper_size = N / oper_size;
        
        int threadsPerBlock = BLOCKSIZE;
        int blocksPerGrid = (oper_size + threadsPerBlock - 1) / threadsPerBlock;

        scan_Kernel<<<blocksPerGrid, threadsPerBlock>>>(input_d, N, gStride);
        cudaDeviceSynchronize();
    }

    int threadsPerBlock = BLOCKSIZE;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    scan_broadcast_Kernel<<<blocksPerGrid, threadsPerBlock>>>(input_d, output_d, N);
    cudaDeviceSynchronize();

    cudaMemcpy(output_h, output_d, sizeof(float) * N, cudaMemcpyDeviceToHost);

    cudaFree(input_d);
    cudaFree(output_d);
}