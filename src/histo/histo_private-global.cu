#include <stdint.h>

#define HISTO_SIZE 26
#define NUM_BINS ((HISTO_SIZE + 3) / 4)

/**
 * @file histo-global
 * 
 * @version 2.0
 * 
 * @brief 直方图 通过拓展全局内存建立块内私有区
 * 
 * @note 统计小写字符
 */
__global__ void histo_Kernel(char* data, int length, uint32_t* histo) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < length) {
        int alphabet_position = data[idx] - 'a';
        if (0 <= alphabet_position && alphabet_position < HISTO_SIZE) {
            atomicAdd(&(histo[NUM_BINS * blockIdx.x +  alphabet_position / 4]), 1);
        }
    }
    if (blockIdx.x > 0) {
        for (int bin = threadIdx.x; bin < NUM_BINS; bin + blockDim.x) {
            uint32_t val = histo[NUM_BINS * blockIdx.x + bin];
            if (val != 0)
                atomicAdd(&(histo[bin]), 1);
        }
    }
}

void histo(char* data_h, int length, uint32_t* histo_h) {
    int threadsPerBlock = 256;
    int blocksPerGrid = (length + threadsPerBlock - 1) / threadsPerBlock;

    char* data_d;
    uint32_t* histo_d;
    
    cudaMalloc(&data_d, sizeof(char) * length);
    cudaMalloc(&histo_d, sizeof(uint32_t) * NUM_BINS);

    cudaMemset(histo_d, 0, sizeof(uint32_t) * NUM_BINS * blocksPerGrid);

    cudaMemcpy(data_d, data_h, sizeof(char) * length, cudaMemcpyHostToDevice);

    histo_Kernel<<<blocksPerGrid, threadsPerBlock>>>(data_d, length, histo_d);
    cudaDeviceSynchronize();

    cudaMemcpy(histo_h, histo_d, sizeof(uint32_t) * NUM_BINS, cudaMemcpyDeviceToHost);

    cudaFree(data_d);
    cudaFree(histo_d);
}