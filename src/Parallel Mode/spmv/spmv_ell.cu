#include <vector>

/**
 * @file spmv_ell
 * 
 * 
 * @version 1.2
 * 
 * @brief 利用 ell 格式储存稀疏矩阵实现 稀疏矩阵向量乘(spmv)
 * 
 */

struct ELLMatrix_h {
    int numRows;
    std::vector<int> nnzPerRow;
    std::vector<int> colIdx;
    std::vector<float> value;

    ELLMatrix_h(float* matrix, int width, int height): numRows(height) {
        int elementsPerRow = 0;
        colIdx.clear(); value.clear();
        nnzPerRow.resize(numRows, 0);
        std::vector<std::vector<int>> nzIdx(numRows);
        for (int i = 0; i < height; i ++) {
            for (int j = 0; j < width; j ++) {
                if (matrix[i * width + j] != 0.) {
                    nzIdx[i].push_back(j);
                    nnzPerRow[i] ++;
                }
            }
            elementsPerRow = std::max(elementsPerRow, nnzPerRow[i]);
        }
        colIdx.resize(numRows * elementsPerRow, -1);
        value.resize(numRows * elementsPerRow, 0.);

        for (int i = 0; i < elementsPerRow; i ++) {
            for (int j = 0; j < numRows; j ++) {
                if (i < nzIdx[j].size()) {
                    colIdx[i * numRows + j] = nzIdx[j][i];
                    value[i * numRows + j] = matrix[j * width + nzIdx[j][i]];
                }
            }
        }
        
    }

};

struct ELLMatrix {
    int numRows;
    int* nnzPerRow;
    int* colIdx;
    float* value;
};

__global__ void spmv_ell_Kernel(ELLMatrix ellMatrix, float* V, float* P) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < ellMatrix.numRows) {
        float sum = 0.;
        for (int i = 0; i < ellMatrix.nnzPerRow[row]; i ++) {
            int idx = i * ellMatrix.numRows + row;
            int col = ellMatrix.colIdx[idx];
            float value = ellMatrix.value[idx];
            sum += V[col] * value;
        }
        P[row] = sum;
    }
}

void spmv_ell(float* Matrix, int width, int height, float* V_h, float* P_h) {
    ELLMatrix_h ellMatrix_h(Matrix, width, height);
    int rows = ellMatrix_h.nnzPerRow.size();
    int N = ellMatrix_h.value.size();
    
    ELLMatrix ellMatrix_d;
    ellMatrix_d.numRows = rows;

    float* V_d;
    float* P_d;
    
    cudaMalloc(&ellMatrix_d.nnzPerRow, sizeof(int) * rows);
    cudaMalloc(&ellMatrix_d.colIdx, sizeof(int) * N);
    cudaMalloc(&ellMatrix_d.value, sizeof(float) * N);
    cudaMalloc(&V_d, sizeof(float) * width);
    cudaMalloc(&P_d, sizeof(float) * height);
        
    cudaMemcpy(ellMatrix_d.nnzPerRow, ellMatrix_h.nnzPerRow.data(), sizeof(int) * rows, cudaMemcpyHostToDevice);
    cudaMemcpy(ellMatrix_d.colIdx, ellMatrix_h.colIdx.data(), sizeof(int) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(ellMatrix_d.value, ellMatrix_h.value.data(), sizeof(float) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(V_d, V_h, sizeof(float) * width, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (rows + threadsPerBlock - 1) / threadsPerBlock;
    
    spmv_ell_Kernel<<<blocksPerGrid, threadsPerBlock>>>(ellMatrix_d, V_d, P_d);
    cudaDeviceSynchronize();

    cudaMemcpy(P_h, P_d, sizeof(float) * height, cudaMemcpyDeviceToHost);

    cudaFree(ellMatrix_d.nnzPerRow);
    cudaFree(ellMatrix_d.colIdx);
    cudaFree(ellMatrix_d.value);
    cudaFree(V_d);
    cudaFree(P_d);
}