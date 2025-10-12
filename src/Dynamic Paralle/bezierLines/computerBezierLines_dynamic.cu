#include <stdio.h>
#include <cuda.h>

#define MAX_TESS_POINTS 32

struct BezierLine {
    float2 CP[3];
    float2* vertexPos;
    int nVertices;
};

extern float computeCurvature(BezierLine* bline);

__global__ void computerBezierLines_child_Kernel(int lidx, BezierLine* bLines, int nTessPoints) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < nTessPoints) {
        float u = (float)idx / (float)(nTessPoints - 1);
        float omu = 1.0f - u;
        float B3u[3];
        B3u[0] = omu * omu;
        B3u[1] = omu * u * 2.;
        B3u[2] = u * u;
        float2 position = {0, 0};
        for (int i = 0; i < 3; i ++) {
            position.x = position.x + B3u[i] * bLines[idx].CP[i].x;
            position.y = position.y + B3u[i] * bLines[idx].CP[i].y;
        }
        bLines[idx].vertexPos[idx] = position;
    }
}


__global__ void computerBezierLines_Kernel(BezierLine* bLines, int nLines) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < nLines) {
        BezierLine* currentBLines = bLines + idx;

        float curvature = computeCurvature(currentBLines);

        int nTessPoints = min(max((int)(curvature * 16.0), 4), MAX_TESS_POINTS);
        bLines[idx].nVertices = nTessPoints;

        cudaMalloc(&(bLines[idx].vertexPos), sizeof(float2) * nTessPoints);

        int blockSize = 32;
        int gridSize = (blockSize + nTessPoints - 1) / blockSize;

        computerBezierLines_child_Kernel<<<gridSize, blockSize>>>(idx, bLines, nTessPoints);
    }
}

__global__ void freeVertexMem(BezierLine* bLines, int nLines) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;

    if (idx < nLines) {
        cudaFree(bLines[idx].vertexPos);
    }
}

void computerBezierLines(BezierLine* bLines_h, int nLines) {
    BezierLine* bLines_d;

    cudaMalloc(&bLines_d, sizeof(BezierLine) * nLines);

    cudaMemcpy(bLines_d, bLines_h, sizeof(BezierLine) * nLines, cudaMemcpyHostToDevice);
    
    int blockSize = 256;
    int gridSize = (nLines + blockSize - 1) / blockSize;
    
    computerBezierLines_Kernel<<<gridSize, blockSize>>>(bLines_d, nLines);
    cudaDeviceSynchronize();

    cudaMemcpy(bLines_h, bLines_d, sizeof(BezierLine) * nLines, cudaMemcpyDeviceToHost);
    
    for (int i = 0; i < nLines; i ++) {
        int nTessPoints = bLines_h[i].nVertices;
        if (nTessPoints > 0) {
            bLines_h[i].vertexPos = (float2*)malloc(sizeof(float2) * nTessPoints);

            float2* dev_ptr;
            cudaMemcpy(&dev_ptr, &bLines_d[i].vertexPos, sizeof(float2*), cudaMemcpyDeviceToHost);
            cudaMemcpy(bLines_h[i].vertexPos, dev_ptr, sizeof(float2) * nTessPoints, cudaMemcpyDeviceToHost);
        }
    }

    freeVertexMem<<<gridSize, blockSize>>>(bLines_d, nLines);
    cudaDeviceSynchronize();

    cudaFree(bLines_d);
}