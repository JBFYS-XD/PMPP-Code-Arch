#define BLOCKSIZE 256


/**
 * @file reduction_convg_smem_blocks
 * 
 * @version 4.0
 * 
 * @brief 多块协同（更长）
 * @note 任意长度
 * @note 不知道为什么 pmpp 内并未有参数 N 且并未处理边界， 这里加上
 */

__global__ void reduction_Kernel(float* input, float* output, int N) {
    int tx = threadIdx.x;
    int start = blockDim.x * blockIdx.x * 2;
    int idx = start + tx;

    __shared__ float input_s[BLOCKSIZE];

    input_s[tx] = (idx < N ? input[idx] : 0.) 
                + ((idx + BLOCKSIZE < N) ? input[idx + BLOCKSIZE] : 0.);
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tx < stride) {
            input_s[tx] += input_s[tx + stride];
        }
        __syncthreads();
    }
    if (tx == 0)
        atomicAdd(output, input_s[0]);
}

void reduction(float* input_h, float* output_h, int N) {
    float* input_d;
    float* output_d;

    cudaMalloc(&input_d, sizeof(float) * BLOCKSIZE);
    cudaMalloc(&output_d, sizeof(float));

    cudaMemcpy(input_d, input_h, sizeof(float) * BLOCKSIZE, cudaMemcpyHostToDevice);

    int threadsPerBlock = BLOCKSIZE;
    int blocksPerGrid = ((N + 1) / 2 + threadsPerBlock - 1) / threadsPerBlock;

    reduction_Kernel<<<blocksPerGrid, threadsPerBlock>>>(input_d, output_d, N);
    cudaDeviceSynchronize();

    cudaMemcpy(output_h, output_d, sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(input_d);
    cudaFree(output_d);
}