#include <stdint.h>

/**
 * @file sort-radix
 * 
 * @version 1.0
 * 
 * @brief 基础基数排序
 */

__global__ void sortRadix_Kernel(uint32_t* input, uint32_t* output, uint32_t* bits, int N, uint32_t iter) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    uint32_t key, bit;
    if (idx < N) {
        key = input[idx];
        bit = (key >> iter) & 1;
        bits[idx] = bit;
    }
    // exclusionScan(bits, N);
    if (idx < N) {
        int numOnesBefore = bits[idx];
        int numOnesTotal = bits[N];
        int dst = bit ? (N - numOnesTotal + numOnesBefore) : (idx - numOnesBefore);
        output[dst] = key;
    }
}