#define BLOCKSIZE 256


/**
 * @file reduction_convg
 * 
 * @version 2.0
 * 
 * @brief 对控制发散进行优化(收敛)
 * @note len(input) == BLOCKSIZE * 2
 */

__global__ void reduction_Kernel(float* input, float* output) {
    int tx = threadIdx.x;
    int idx = tx;
    for (int stride = blockDim.x; stride > 0; stride >>= 1) {
        if (tx < stride) {
            input[tx] += input[tx + stride];
        }
        __syncthreads();
    }
    if (tx == 0)
        *output = input[0];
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