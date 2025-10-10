#define BLOCKSIZE 256

/**
 * @file scan_Kogge-Stone
 * 
 * @version 1.0
 * 
 * @brief 基于 Kogge-Stone 加法器的 scan 扫描和
 *
 * @note GRIDSIZE == 1 即 N <= BLOCKSIZE
 * @note 这是一个包含性扫描, 如需要独占性扫描请添加 #define EXCLUDE
 */

__global__ void scan_Kernel(float* input, float* output, int N) {
    int tx = threadIdx.x;
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ float smem[BLOCKSIZE];

#ifndef EXCLUDE

    if (idx < N)
        smem[tx] = input[idx];
    else
        smem[tx] = 0.;

#else
    
    if (0 <= idx - 1 && idx - 1 < N)
        smem[tx] = input[idx - 1];
    else
        smem[tx] = 0.;

#endif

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
        output[idx] = smem[tx];
}

void scan(float* input_h, float* output_h, int N) {
    float* input_d;
    float* output_d;

    cudaMalloc(&input_d, sizeof(float) * N);
    cudaMalloc(&output_d, sizeof(float) * N);

    cudaMemcpy(input_d, input_h, sizeof(float) * N, cudaMemcpyHostToDevice);

    int threadsPerBlock = BLOCKSIZE;
    int blocksPerGrid = 1;

    scan_Kernel<<<blocksPerGrid, threadsPerBlock>>>(input_d, output_d, N);
    cudaDeviceSynchronize();

    cudaMemcpy(output_h, output_d, sizeof(float) * N, cudaMemcpyDeviceToHost);

    cudaFree(input_d);
    cudaFree(output_d);
}