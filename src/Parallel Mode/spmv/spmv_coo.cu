#include <vector>

/**
 * @file spmv_coo
 * 
 * 
 * @version 1.0
 * 
 * @brief 利用 coo 格式储存稀疏矩阵实现 稀疏矩阵向量乘(spmv)
 * 
 */

struct COOMatrix_h {
    int numNonzeros;
    std::vector<int> rowIdx;
    std::vector<int> colIdx;
    std::vector<float> value;

    COOMatrix_h(float* matrix, int width, int height) {
        numNonzeros = 0;
        rowIdx.clear(); colIdx.clear(); value.clear();
        for (int i = 0; i < height; i ++) {
            for (int j = 0; j < width; j ++) {
                if (matrix[i * width + j] != 0.) {
                    rowIdx.push_back(i);
                    colIdx.push_back(j);
                    value.push_back(matrix[i * width + j]);
                }
            }
        }
        numNonzeros = value.size();
    }

    void add(int row, int col, int v) {
        rowIdx.push_back(row);
        colIdx.push_back(col);
        value.push_back(v);
        numNonzeros ++;
    }
};

struct COOMatrix {
    int numNonzeros;
    int* rowIdx;
    int* colIdx;
    float* value;
};

__global__ void spmv_coo_Kernel(COOMatrix cooMatrix, float* V, float* P) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < cooMatrix.numNonzeros) {
        int row = cooMatrix.rowIdx[idx];
        int col = cooMatrix.colIdx[idx];
        float value = cooMatrix.value[idx];
        atomicAdd(&P[row], V[col] * value);
    }
}

void spmv_coo(float* Matrix, int width, int height, float* V_h, float* P_h) {
    COOMatrix_h cooMatrix_h(Matrix, width, height);
    COOMatrix cooMatrix_d;
    int N = cooMatrix_h.numNonzeros;

    cooMatrix_d.numNonzeros = cooMatrix_h.numNonzeros;
    float* V_d;
    float* P_d;
    
    cudaMalloc(&cooMatrix_d.rowIdx, sizeof(int) * N);
    cudaMalloc(&cooMatrix_d.colIdx, sizeof(int) * N);
    cudaMalloc(&cooMatrix_d.value, sizeof(float) * N);
    cudaMalloc(&V_d, sizeof(float) * width);
    cudaMalloc(&P_d, sizeof(float) * height);
    
    cudaMemset(P_d, 0, sizeof(float) * height);
    
    cudaMemcpy(cooMatrix_d.rowIdx, cooMatrix_h.rowIdx.data(), sizeof(int) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(cooMatrix_d.colIdx, cooMatrix_h.colIdx.data(), sizeof(int) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(cooMatrix_d.value, cooMatrix_h.value.data(), sizeof(float) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(V_d, V_h, sizeof(float) * width, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
    
    spmv_coo_Kernel<<<blocksPerGrid, threadsPerBlock>>>(cooMatrix_d, V_d, P_d);
    cudaDeviceSynchronize();

    cudaMemcpy(P_h, P_d, sizeof(float) * height, cudaMemcpyDeviceToHost);

    cudaFree(cooMatrix_d.rowIdx);
    cudaFree(cooMatrix_d.colIdx);
    cudaFree(cooMatrix_d.value);
    cudaFree(V_d);
    cudaFree(P_d);
}