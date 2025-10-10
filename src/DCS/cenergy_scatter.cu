#define CHUNK_SIZE 256

/**
 * @file cenergy_scatter
 * 
 * @version 1.0
 * 
 * @brief 计算静电势能图每个 grid 的势能
 * 
 * @note numatoms ≡ 0 mod CHUNK_SIZE
 * @note CHUNK_SIZE ≡ 0 mod blockSize
 */


__constant__ float atoms[CHUNK_SIZE * 4];

__global__ void cenergy_Kernel(float* energygrid, dim3 grid, float gridspacing, float z) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int n = idx * 4;
    
    float dz = z - atoms[n + 2];
    float charge = atoms[n + 3];

    int grid_slice_offsset = grid.x * grid.y * (int)roundf(z / gridspacing);
    
    for (int j = 0; j < grid.y; j ++) {
        float y = gridspacing * (float)j;
        float dy = y - atoms[n + 1];

        int grid_row_offset = grid_slice_offsset + grid.x * j;
        
        for (int i = 0; i < grid.x; i ++) {
            float x = gridspacing * (float)i;
            float dx = x - atoms[n];
    
            int grid_offset = grid_row_offset + i;
    
            atomicAdd(&energygrid[grid_offset], charge / sqrtf(dx * dx + dy * dy + dz * dz));
        }
    }
}

void cenergy(float* energygrid_h, dim3 grid, float gridspacing, float z, const float* atoms_h, int numatoms) {
    int energygridSize = grid.x * grid.y * grid.z;

    float* energygrid_d;

    cudaMalloc(&energygrid_d, energygridSize * sizeof(float));

    cudaMemset(energygrid_d, 0, energygridSize * sizeof(float));

    int blockSize = 256;
    int gridSize = (CHUNK_SIZE + blockSize - 1) / blockSize;

    for (int i = 0; i < numatoms; i += CHUNK_SIZE) {
        cudaMemcpyToSymbol(atoms, atoms_h + i * 4, CHUNK_SIZE * 4 * sizeof(float));

        cenergy_Kernel<<<gridSize, blockSize>>>(energygrid_d, grid, gridspacing, z);
        cudaDeviceSynchronize();
    }

    cudaMemcpy(energygrid_h, energygrid_d, energygridSize * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(energygrid_d);
}