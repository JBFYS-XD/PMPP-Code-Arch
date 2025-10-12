#include <stdio.h>
#include <cuda.h>

#define MAX_TESS_POINTS 32

struct BezierLine {
    float2 CP[3];
    float2 vertexPos[MAX_TESS_POINTS];
    int nVertices;
};

extern float computeCurvature(BezierLine* bline);

__global__ void computerBezierLines_Kernel(BezierLine* bLines, int nLines) {
    int tx = threadIdx.x;
    int bx = blockIdx.x;

    if (bx < nLines) {
        
        int nTessPoints;
        if (tx == 0) {
            BezierLine* currentBLines = bLines + bx;
    
            float curvature = computeCurvature(currentBLines);
    
            nTessPoints = min(max((int)(curvature * 16.0), 4), MAX_TESS_POINTS);
            bLines[bx].nVertices = nTessPoints;
        }
        __syncthreads();

        nTessPoints = bLines[bx].nVertices;

        for (int idx = tx; idx < nTessPoints; idx += blockDim.x) {
            float u = (float)idx / (float)(nTessPoints - 1);
            float omu = 1.0f - u;
            float B3u[3];
            B3u[0] = omu * omu;
            B3u[1] = omu * u * 2.;
            B3u[2] = u * u;
            float2 position = {0, 0};
            for (int i = 0; i < 3; i ++) {
                position.x = position.x + B3u[i] * bLines[bx].CP[i].x;
                position.y = position.y + B3u[i] * bLines[bx].CP[i].y;
            }
            bLines[bx].vertexPos[idx] = position;
        }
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

    cudaFree(bLines_d);
}