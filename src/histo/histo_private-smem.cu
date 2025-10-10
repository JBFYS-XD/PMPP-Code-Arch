#include <stdint.h>

#define HISTO_SIZE 26
#define NUM_BINS ((HISTO_SIZE + 3) / 4)

/**
 * @file histo_private-smem
 * 
 * @version 2.1
 * 
 * @brief 利用块内私有内存进行
 * 
 * @note 统计小写字符
 */
__global__ void histo_Kernel(char* data, int length, uint32_t* histo) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ uint32_t histo_s[NUM_BINS];
    for (int bin = threadIdx.x; bin < NUM_BINS; bin += blockDim.x) {
        histo_s[bin] = 0U;
    }

    if (idx < length) {
        int alphabet_position = data[idx] - 'a';
        if (0 <= alphabet_position && alphabet_position < HISTO_SIZE) {
            atomicAdd(&(histo_s[alphabet_position / 4]), 1);
        }
    }
    __syncthreads();

    for (int bin = threadIdx.x; bin < NUM_BINS; bin += blockDim.x) {
        uint32_t val = histo_s[bin];
        if (val != 0) {
            atomicAdd(&histo[bin], val);
        }
    }
}

void histo(char* data_h, int length, uint32_t* histo_h) {
    char* data_d;
    uint32_t* histo_d;
    
    cudaMalloc(&data_d, sizeof(char) * length);
    cudaMalloc(&histo_d, sizeof(uint32_t) * NUM_BINS);

    cudaMemset(histo_d, 0, sizeof(uint32_t) * NUM_BINS);

    cudaMemcpy(data_d, data_h, sizeof(char) * length, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (length + threadsPerBlock - 1) / threadsPerBlock;

    histo_Kernel<<<blocksPerGrid, threadsPerBlock>>>(data_d, length, histo_d);
    cudaDeviceSynchronize();

    cudaMemcpy(histo_h, histo_d, sizeof(uint32_t) * NUM_BINS, cudaMemcpyDeviceToHost);

    cudaFree(data_d);
    cudaFree(histo_d);
}