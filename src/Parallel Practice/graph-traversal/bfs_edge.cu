#include <vector>
#include <stdint.h>

/**
 * @file bfs_edge
 * 
 * @version 1.3
 * 
 * @brief 以边为为中心的 bfs
 * 
 * @note 图用 COO 存储
 */

struct COOGraph_h {
    int numEdges;
    std::vector<int> src;
    std::vector<int> dst;

    COOGraph_h(std::vector<std::vector<int>> edges) {
        for (int i = 0; i < edges.size(); i ++) {
            for (int j = 0; j < edges[i].size(); j ++) {
                src.push_back(i);
                dst.push_back(j);
            }
        }
        numEdges = src.size();
    }
};

struct COOGraph {
    int numEdges;
    int* src;
    int* dst;
};

__global__ void bfs_Kernel(COOGraph cooGraph, uint32_t* level, int* newVertexVisited, uint32_t currLevel) {
    int edge = blockDim.x * blockIdx.x + threadIdx.x;
    if (edge < cooGraph.numEdges) {
        int v = cooGraph.src[edge];
        if (level[v] == currLevel - 1) {
            int u = cooGraph.dst[edge];
            if (u > currLevel) {
                level[u] = currLevel;
                *newVertexVisited = 1; 
            }
        }
    }
}

void graph_traversal(std::vector<std::vector<int>> edges, int start) {
    COOGraph_h cooGraph_h(edges);
    int numVertices = edges.size();
    int numEdges = cooGraph_h.numEdges;
    int newVertexVisited_h;

    COOGraph cooGraph_d;
    uint32_t* level_d;
    int* newVertexVisited_d;

    cudaMalloc(&cooGraph_d.src, sizeof(int) * numEdges);
    cudaMalloc(&cooGraph_d.dst, sizeof(int) * numEdges);
    cudaMalloc(&level_d, sizeof(uint32_t) * numVertices);
    cudaMalloc(&newVertexVisited_d, sizeof(int));

    cudaMemset(level_d, 0xFF, sizeof(uint32_t) * numVertices);
    cudaMemset(level_d + start, 0x00, sizeof(uint32_t));

    cudaMemcpy(cooGraph_d.src, cooGraph_h.src.data(), sizeof(int) * numEdges, cudaMemcpyHostToDevice);
    cudaMemcpy(cooGraph_d.dst, cooGraph_h.dst.data(), sizeof(int) * numEdges, cudaMemcpyHostToDevice);

    for (int i = 1; i < numVertices; i ++) {
        cudaMemset(newVertexVisited_d, 0x00, sizeof(int));

        int threadsPerBlock = 256;
        int blocksPerGrid = (numEdges + threadsPerBlock - 1) / threadsPerBlock;
    
        bfs_Kernel<<<blocksPerGrid, threadsPerBlock>>>(cooGraph_d, level_d, newVertexVisited_d, i);
        cudaDeviceSynchronize();
        
        cudaMemcpy(&newVertexVisited_h, newVertexVisited_d, sizeof(int), cudaMemcpyDeviceToHost);
        if (!newVertexVisited_h) break;
    }
    
    cudaFree(cooGraph_d.src);
    cudaFree(cooGraph_d.dst);
    cudaFree(level_d);
    cudaFree(newVertexVisited_d);
}