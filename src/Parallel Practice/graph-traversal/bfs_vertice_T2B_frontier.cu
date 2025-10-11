#include <vector>
#include <cstdint>

/**
 * @file bfs_vertice_T2B_frontier
 * 
 * @version 2.0
 * 
 * @brief 自顶向下的以顶点为中心的 bfs, 利用边界进一步优化
 * 
 * @note 图用 CSR 存储
 */

struct CSRGraph_h {
    int numVertices;
    std::vector<int> srcPtrs;
    std::vector<int> dst;

    CSRGraph_h(std::vector<std::vector<int>> edges) {
        numVertices = edges.size();
        srcPtrs.push_back(0);
        for (int i = 0; i < edges.size(); i++) {
            for (int j = 0; j < edges[i].size(); j ++) {
                dst.push_back(edges[i][j]);
            }
            srcPtrs.push_back(dst.size());
        }
    }
};

struct CSRGraph {
    int numVertices;
    int* srcPtrs;
    int* dst;
};

__global__ void bfs_Kernel(
    CSRGraph csrGraph, uint32_t* level, 
    int* prevFrontier, int* currFrontier, int numPrevFrontier, int* numCurrFrontier, 
    uint32_t currLevel
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < numPrevFrontier) {
        int v = prevFrontier[idx];
        for (int i = csrGraph.srcPtrs[v]; i < csrGraph.srcPtrs[v + 1]; i ++) {
            int u = csrGraph.dst[i];
            if (atomicCAS(&level[u], UINT32_MAX, currLevel) == UINT32_MAX) {
                int currFrontierIdx = atomicAdd(numCurrFrontier, 1);
                currFrontier[currFrontierIdx] = u;
            }
        }
    }
}

void graph_traversal(std::vector<std::vector<int>> edges, int start) {
    CSRGraph_h csrGraph_h(edges);
    int numVertices = edges.size();
    int numEdges = csrGraph_h.srcPtrs.back();
    
    int* prevFrontier_h = new int[numVertices];
    int numPrevFrontier_h;
    
    CSRGraph csrGraph_d;
    uint32_t* level_d;
    int* prevFrontier_d;
    int* currFrontier_d;
    int* numCurrFrontier_d;

    cudaMalloc(&csrGraph_d.srcPtrs, sizeof(int) * (numVertices + 1));
    cudaMalloc(&csrGraph_d.dst, sizeof(int) * numEdges);
    cudaMalloc(&level_d, sizeof(uint32_t) * numVertices);
    cudaMalloc(&prevFrontier_d, sizeof(int) * numVertices);
    cudaMalloc(&currFrontier_d, sizeof(int) * numVertices);
    cudaMalloc(&numCurrFrontier_d, sizeof(int));

    cudaMemset(level_d, 0xFF, sizeof(uint32_t) * numVertices);
    cudaMemset(level_d + start, 0x00, sizeof(uint32_t));
    
    cudaMemcpy(csrGraph_d.srcPtrs, csrGraph_h.srcPtrs.data(), sizeof(int) * (numVertices + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(csrGraph_d.dst, csrGraph_h.dst.data(), sizeof(int) * numEdges, cudaMemcpyHostToDevice);
    
    prevFrontier_h[0] = start;
    numPrevFrontier_h = 1;
    cudaMemcpy(prevFrontier_d, prevFrontier_h, sizeof(int) * numPrevFrontier_h, cudaMemcpyHostToDevice);
    for (int i = 1; i < numVertices; i ++) {
        cudaMemset(numCurrFrontier_d, 0, sizeof(int));

        int threadsPerBlock = 256;
        int blocksPerGrid = (numPrevFrontier_h + threadsPerBlock - 1) / threadsPerBlock;
    
        bfs_Kernel<<<blocksPerGrid, threadsPerBlock>>>(
            csrGraph_d, level_d,  
            prevFrontier_d, currFrontier_d, numPrevFrontier_h, numCurrFrontier_d,
            i
        );
        cudaDeviceSynchronize();
        
        cudaMemcpy(&numPrevFrontier_h, numCurrFrontier_d, sizeof(int), cudaMemcpyDeviceToHost);
        if (!numPrevFrontier_h) break;

        std::swap(prevFrontier_d, currFrontier_d);
    }

    delete[] prevFrontier_h;

    cudaFree(csrGraph_d.srcPtrs);
    cudaFree(csrGraph_d.dst);
    cudaFree(level_d);
    cudaFree(prevFrontier_d);
    cudaFree(currFrontier_d);
    cudaFree(numCurrFrontier_d);
}