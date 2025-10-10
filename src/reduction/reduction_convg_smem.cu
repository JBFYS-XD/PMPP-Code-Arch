#define BLOCKSIZE 256


/**
 * @file reduction_convg_smem
 * 
 * @version 3.0
 * 
 * @brief 加载到共享内存减少全局内存的访问
 * @note len(input) == BLOCKSIZE * 2
 */

__global__ void reduction_Kernel(float* input, float* output) {
    int tx = threadIdx.x;
    int idx = tx;
    
    __shared__ float input_s[BLOCKSIZE];

    input_s[tx] = input[idx] + input[idx + BLOCKSIZE];
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tx < stride) {
            input_s[tx] += input_s[tx + stride];
        }
        __syncthreads();
    }
    if (tx == 0)
        *output = input_s[0];
}

void reduction(float* input_h, float* output_h) {
    float* input_d;
    float* output_d;

    cudaMalloc(&input_d, sizeof(float) * BLOCKSIZE);
    cudaMalloc(&output_d, sizeof(float));

    cudaMemcpy(input_d, input_h, sizeof(float) * BLOCKSIZE, cudaMemcpyHostToDevice);

    int threadsPerBlock = BLOCKSIZE;
    int blocksPerGrid = 1;

    reduction_Kernel<<<blocksPerGrid, threadsPerBlock>>>(input_d, output_d);
    cudaDeviceSynchronize();

    cudaMemcpy(output_h, output_d, sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(input_d);
    cudaFree(output_d);
}