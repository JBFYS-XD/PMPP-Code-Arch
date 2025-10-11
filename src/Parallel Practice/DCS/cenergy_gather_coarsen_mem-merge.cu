#define CHUNK_SIZE 256
#define CFACTOR 4

/**
 * @file cenergy_gather
 * 
 * @version 2.1
 * 
 * @brief 计算静电势能图每个 grid 的势能, 粗化优化
 * 
 * @note grid.x, y ≡ 0 mod blocckSize.x, y
 */


__constant__ float atoms[CHUNK_SIZE * 4];

__global__ void cenergy_Kernel(float* energygrid, dim3 grid, float gridspacing, float z, int numatoms) {
    int i = blockDim.x * blockIdx.x * 4 + threadIdx.x;
    int j = blockDim.y * blockIdx.y + threadIdx.y;
    int atomsarrdim = numatoms * 4;
    
    int grid_slice_offsset = grid.x * grid.y * (int)roundf(z / gridspacing);
    int grid_row_offset = grid_slice_offsset + grid.x * j;
    int grid_offset = grid_row_offset + i;
    
    float y = gridspacing * (float)j;
    float x = gridspacing * (float)i;
    float energy0 = 0.;
    float energy1 = 0.;
    float energy2 = 0.;
    float energy3 = 0.;

    for (int n = 0; n < atomsarrdim; n += 4) {
        float dx0 = x - atoms[n];
        float dx1 = dx0 + blockDim.x * gridspacing;
        float dx2 = dx0 + blockDim.x * gridspacing * 2;
        float dx3 = dx0 + blockDim.x * gridspacing * 3;
        float dy = y - atoms[n + 1];
        float dz = z - atoms[n + 2];
        float charge = atoms[n + 3];

        energy0 += charge / sqrtf(dx0 * dx0 + dy * dy + dz * dz);
        energy1 += charge / sqrtf(dx1 * dx1 + dy * dy + dz * dz);
        energy2 += charge / sqrtf(dx2 * dx2 + dy * dy + dz * dz);
        energy3 += charge / sqrtf(dx3 * dx3 + dy * dy + dz * dz);
    }

    energygrid[grid_offset] += energy0;
    energygrid[grid_offset + blockDim.x] += energy1;
    energygrid[grid_offset + blockDim.x * 2] += energy2;
    energygrid[grid_offset + blockDim.x * 3] += energy3;
}

void cenergy(float* energygrid_h, dim3 grid, float gridspacing, float z, const float* atoms_h, int numatoms) {
    int energygridSize = grid.x * grid.y * grid.z;

    float* energygrid_d;

    cudaMalloc(&energygrid_d, energygridSize * sizeof(float));

    cudaMemset(energygrid_d, 0, energygridSize * sizeof(float));

    dim3 blockSize(16, 16);
    dim3 gridSize = (((grid.x + CFACTOR - 1) / CFACTOR + blockSize.x - 1) / blockSize.x,
                    (grid.y + blockSize.y - 1) / blockSize.y);

    int tot = (numatoms + CHUNK_SIZE - 1) / CHUNK_SIZE;
    for (int i = 0; i < tot * CHUNK_SIZE; i += CHUNK_SIZE) {
        int len = std::min(CHUNK_SIZE, numatoms - i);

        cudaMemcpyToSymbol(atoms, atoms_h + i * 4, len * 4 * sizeof(float));

        cenergy_Kernel<<<gridSize, blockSize>>>(energygrid_d, grid, gridspacing, z, len);
        cudaDeviceSynchronize();
    }

    cudaMemcpy(energygrid_h, energygrid_d, energygridSize * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(energygrid_d);
}