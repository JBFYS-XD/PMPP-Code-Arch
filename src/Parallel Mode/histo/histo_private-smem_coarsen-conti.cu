#include <stdint.h>

#define HISTO_SIZE 26
#define NUM_BINS ((HISTO_SIZE + 3) / 4)
#define CFACTOR 3   // 粗化因子

/**
 * @file histo_private_coarsen
 * 
 * @version 3.0
 * 
 * @brief 连续分区粗化调优
 * 
 * @note 统计小写字符
 */
__global__ void histo_Kernel(char* data, int length, uint32_t* histo) {
    int basic_idx = (blockDim.x * blockIdx.x + threadIdx.x) * CFACTOR;

    __shared__ uint32_t histo_s[NUM_BINS];
    for (int bin = threadIdx.x; bin < NUM_BINS; bin += blockDim.x) {
        histo_s[bin] = 0U;
    }

    for (int i = 0; (i + basic_idx) < length && i < CFACTOR; i ++) {
        int idx = i + basic_idx;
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
    int blocksPerGrid = ((length + CFACTOR - 1) / CFACTOR + threadsPerBlock - 1) / threadsPerBlock;

    histo_Kernel<<<blocksPerGrid, threadsPerBlock>>>(data_d, length, histo_d);
    cudaDeviceSynchronize();

    cudaMemcpy(histo_h, histo_d, sizeof(uint32_t) * NUM_BINS, cudaMemcpyDeviceToHost);

    cudaFree(data_d);
    cudaFree(histo_d);
}