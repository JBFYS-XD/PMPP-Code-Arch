#include <stdint.h>

#define HISTO_SIZE 26
#define NUM_BINS ((HISTO_SIZE + 3) / 4)
#define CFACTOR 3   // 粗化因子

/**
 * @file histo_private_coarsen
 * 
 * @version 4.0
 * 
 * @brief 统和连续相同的 bin 后统一 add
 * 
 * @note 统计小写字符
 */
__global__ void histo_Kernel(char* data, int length, uint32_t* histo) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ uint32_t histo_s[NUM_BINS];
    for (int bin = threadIdx.x; bin < NUM_BINS; bin += blockDim.x) {
        histo_s[bin] = 0U;
    }

    uint32_t accumulate = 0;
    int prevBin = 0;
    for (int i = idx; i < length; i += blockDim.x * blockIdx.x) {
        int alphabet_position = data[idx] - 'a';
        if (0 <= alphabet_position && alphabet_position < HISTO_SIZE) {
            int bin = alphabet_position / 4;
            if (bin == prevBin) {
                accumulate ++;
            } else {
                atomicAdd(&(histo_s[prevBin]), accumulate);
                accumulate = 1;
                prevBin = bin;
            }
        }
    }
    if (accumulate != 0) {
        atomicAdd(&(histo_s[prevBin]), accumulate);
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
    int blocksPerGrid = ((length / CFACTOR + threadsPerBlock - 1) / threadsPerBlock + CFACTOR - 1) / CFACTOR;

    histo_Kernel<<<blocksPerGrid, threadsPerBlock>>>(data_d, length, histo_d);
    cudaDeviceSynchronize();

    cudaMemcpy(histo_h, histo_d, sizeof(uint32_t) * NUM_BINS, cudaMemcpyDeviceToHost);

    cudaFree(data_d);
    cudaFree(histo_d);
}