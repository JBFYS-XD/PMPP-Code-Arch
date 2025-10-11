#include <vector>
#include <stdint.h>

/**
 * @file bfs_vertice_T2B
 * 
 * @version 1.0
 * 
 * @brief 自底向上的以顶点为中心的 bfs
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

__global__ void bfs_Kernel(CSRGraph csrGraph, uint32_t* level, int* newVertexVisited, uint32_t currLevel) {
    int v = blockDim.x * blockIdx.x + threadIdx.x;
    if (v < csrGraph.numVertices && level[v] > currLevel) {
        for (int i = csrGraph.srcPtrs[v]; i < csrGraph.srcPtrs[v + 1]; i ++) {
            int u = csrGraph.dst[i];
            if (level[u] == currLevel - 1) {
                level[v] = currLevel;
                *newVertexVisited = 1;
                break;
            }
        }
    }
}

void graph_traversal(std::vector<std::vector<int>> edges, int start) {
    CSRGraph_h csrGraph_h(edges);
    int numVertices = edges.size();
    int numEdges = csrGraph_h.srcPtrs.back();
    int newVertexVisited_h;
    
    CSRGraph csrGraph_d;
    uint32_t* level_d;
    int* newVertexVisited_d;

    cudaMalloc(&csrGraph_d.srcPtrs, sizeof(int) * (numVertices + 1));
    cudaMalloc(&csrGraph_d.dst, sizeof(int) * numEdges);
    cudaMalloc(&level_d, sizeof(uint32_t) * numVertices);
    cudaMalloc(&newVertexVisited_d, sizeof(int));

    cudaMemset(level_d, 0xFF, sizeof(uint32_t) * numVertices);
    cudaMemset(level_d + start, 0x00, sizeof(uint32_t));
    
    cudaMemcpy(csrGraph_d.srcPtrs, csrGraph_h.srcPtrs.data(), sizeof(int) * (numVertices + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(csrGraph_d.dst, csrGraph_h.dst.data(), sizeof(int) * numEdges, cudaMemcpyHostToDevice);
    
    for (int i = 1; i < numVertices; i ++) {
        cudaMemset(newVertexVisited_d, 0x00, sizeof(int));

        int threadsPerBlock = 256;
        int blocksPerGrid = (numVertices + threadsPerBlock - 1) / threadsPerBlock;
    
        bfs_Kernel<<<blocksPerGrid, threadsPerBlock>>>(csrGraph_d, level_d, newVertexVisited_d, i);
        cudaDeviceSynchronize();
        
        cudaMemcpy(&newVertexVisited_h, newVertexVisited_d, sizeof(int), cudaMemcpyDeviceToHost);
        if (!newVertexVisited_h) break;
    }

    cudaFree(csrGraph_d.srcPtrs);
    cudaFree(csrGraph_d.dst);
    cudaFree(level_d);
    cudaFree(newVertexVisited_d);
}