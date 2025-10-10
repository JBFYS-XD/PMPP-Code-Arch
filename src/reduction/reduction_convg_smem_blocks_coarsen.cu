#define BLOCKSIZE 256
#define CFACTOR 2

/**
 * @file reduction_convg_smem_blocks
 * 
 * @version 5.0
 * 
 * @brief 粗化(在加载共享内存时进行粗化) 
 * @note 任意长度
 */

__global__ void reduction_Kernel(float* input, float* output, int N) {
    int tx = threadIdx.x;
    int start = CFACTOR * blockDim.x * blockIdx.x * 2;
    int idx = start + tx;

    __shared__ float input_s[BLOCKSIZE];

    float sum = 0.;
    for (int tile = 0; tile < 2 * CFACTOR; tile ++) {
        if (tile * BLOCKSIZE + start < N)
            sum += input[tile * BLOCKSIZE + start];
    }
    input_s[tx] = sum;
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
    int blocksPerGrid = ((N + 2 * CFACTOR - 1) / (2 * CFACTOR) + threadsPerBlock - 1) / threadsPerBlock;

    reduction_Kernel<<<blocksPerGrid, threadsPerBlock>>>(input_d, output_d, N);
    cudaDeviceSynchronize();

    cudaMemcpy(output_h, output_d, sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(input_d);
    cudaFree(output_d);
}