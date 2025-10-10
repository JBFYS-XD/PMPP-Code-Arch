#define BLOCKSIZE 256
#define CFACTOR 4

/**
 * @file scan_Kogge-Stone
 * 
 * @version 2.0
 * 
 * @brief 粗化优化
 *
 * @note GRIDSIZE == 1 即 N <= BLOCKSIZE * CFACTOR
 * @note 这是一个包含性扫描, 如需要独占性扫描请添加 #define EXCLUDE
 */

__global__ void scan_Kernel(float* input, float* output, int N) {
    int tx = threadIdx.x;
    int idx = (blockDim.x * blockIdx.x + threadIdx.x) * CFACTOR;

    __shared__ float smem[BLOCKSIZE];

    int exclude = 0;
    float sum = 0.;

#ifdef EXCLUDE

    exclude = 1;

#endif

    for (int i = 0; i < CFACTOR; i ++) {
        if (0 <= idx + i - exclude && idx + i - exclude < N)
        sum += input[idx + i - exclude];
    }

    smem[tx] = sum;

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
    __syncthreads();

    sum = (tx == 0) ? 0. : smem[tx - 1];
    for (int i = 0; i < CFACTOR; i ++) {
        sum += (0 <= idx + i - exclude && idx + i - exclude < N) ? input[idx + i - exclude] : 0.;
        if (idx + i < N)
            output[idx + i] = sum;
    }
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