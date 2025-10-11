#include <vector>

/**
 * @file spmv_csr
 * 
 * 
 * @version 1.1
 * 
 * @brief 利用 csr 格式储存稀疏矩阵实现 稀疏矩阵向量乘(spmv)
 * 
 */

struct CSRMatrix_h {
    int numRows;
    std::vector<int> rowPtrs;
    std::vector<int> colIdx;
    std::vector<float> value;

    CSRMatrix_h(float* matrix, int width, int height): numRows(height) {
        rowPtrs.clear(); colIdx.clear(); value.clear();
        
        rowPtrs.push_back(0);
        for (int i = 0; i < height; i ++) {
            for (int j = 0; j < width; j ++) {
                if (matrix[i * width + j] != 0.) {
                    colIdx.push_back(j);
                    value.push_back(matrix[i * width + j]);
                }
            }
            rowPtrs.push_back(value.size());
        }
        
    }

    void add(int row, int col, float v) {
        int pos = rowPtrs[row + 1];
        for (int i = row + 1; i <= numRows; i++)
            rowPtrs[i] ++;
        colIdx.insert(colIdx.begin() + pos, col);
        value.insert(value.begin() + pos, v);
    }
};

struct CSRMatrix {
    int numRows;
    int* rowPtrs;
    int* colIdx;
    float* value;
};

__global__ void spmv_csr_Kernel(CSRMatrix csrMatrix, float* V, float* P) {
    int row = blockDim.x * blockIdx.x + threadIdx.x;
    if (row < csrMatrix.numRows) {
        float sum = 0.;
        for (int idx = csrMatrix.rowPtrs[row]; idx < csrMatrix.rowPtrs[row + 1]; idx ++) {
            int col = csrMatrix.colIdx[idx];
            float value = csrMatrix.value[idx];
            sum += V[col] * value;
        }
        P[row] = sum;
    }
}

void spmv_csr(float* Matrix, int width, int height, float* V_h, float* P_h) {
    CSRMatrix_h csrMatrix_h(Matrix, width, height);
    CSRMatrix csrMatrix_d;
    int rows = csrMatrix_h.numRows;
    int N = csrMatrix_h.rowPtrs.back();

    csrMatrix_d.numRows = rows;
    float* V_d;
    float* P_d;
    
    cudaMalloc(&csrMatrix_d.rowPtrs, sizeof(int) * (rows + 1));
    cudaMalloc(&csrMatrix_d.colIdx, sizeof(int) * N);
    cudaMalloc(&csrMatrix_d.value, sizeof(float) * N);
    cudaMalloc(&V_d, sizeof(float) * width);
    cudaMalloc(&P_d, sizeof(float) * height);
    
    cudaMemset(P_d, 0, sizeof(float) * height);
    
    cudaMemcpy(csrMatrix_d.rowPtrs, csrMatrix_h.rowPtrs.data(), sizeof(int) * (rows + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(csrMatrix_d.colIdx, csrMatrix_h.colIdx.data(), sizeof(int) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(csrMatrix_d.value, csrMatrix_h.value.data(), sizeof(float) * N, cudaMemcpyHostToDevice);
    cudaMemcpy(V_d, V_h, sizeof(float) * width, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (rows + threadsPerBlock - 1) / threadsPerBlock;
    
    spmv_csr_Kernel<<<blocksPerGrid, threadsPerBlock>>>(csrMatrix_d, V_d, P_d);
    cudaDeviceSynchronize();

    cudaMemcpy(P_h, P_d, sizeof(float) * height, cudaMemcpyDeviceToHost);

    cudaFree(csrMatrix_d.rowPtrs);
    cudaFree(csrMatrix_d.colIdx);
    cudaFree(csrMatrix_d.value);
    cudaFree(V_d);
    cudaFree(P_d);
}