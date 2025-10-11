#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <random>

#define DATA_COLLECT 32 

/**
 * @file MPMD_stencil
 * 
 * @version 1.0
 * 
 * @brief 这是一个 3维4半径25点 的模板， 且是多步(nreps)的模板操作
 * 
 * @note np == 5
 */

void call_stencil_kernel(float* d_output, float* d_input, int dimx, int dimy, int dimz, cudaStream_t stream) {
    return;
}
void store_output(float* output, int dimx, int dimy, int dimz) {
    return;
}

void compute_node_stencil(int dimx, int dimy, int dimz, int nreps) {
    int np, pid;
    MPI_Comm_rank(MPI_COMM_WORLD, &pid);
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    int server_process = np - 1;
    uint32_t num_points = dimx * dimy * (dimz + 8);
    uint32_t num_bytes = num_points * sizeof(float);
    uint32_t num_halo_points = 4 * dimx * dimy;
    uint32_t num_halo_bytes = num_halo_points * sizeof(float);

    float* h_input = (float*)malloc(num_bytes);
    memset(h_input, 0, num_bytes);

    float* d_input;
    cudaMalloc(&d_input, num_bytes);
    float* rcv_address = h_input + ((0 == pid) ? num_halo_points : 0);

    MPI_Status status;
    MPI_Recv(rcv_address, num_points, MPI_FLOAT, server_process, MPI_ANY_TAG, MPI_COMM_WORLD, &status);

    cudaMemcpy(d_input, h_input, num_bytes, cudaMemcpyHostToDevice);

    float* h_output = (float*)malloc(num_bytes);
    float* d_output;

    cudaMalloc(&d_output, num_bytes);

    float* h_left_boundary;
    float* h_right_boundary;
    float* h_left_halo;
    float* h_right_halo;

    cudaHostAlloc(&h_left_boundary, num_halo_bytes, cudaHostAllocDefault);
    cudaHostAlloc(&h_right_boundary, num_halo_bytes, cudaHostAllocDefault);
    cudaHostAlloc(&h_left_halo, num_halo_bytes, cudaHostAllocDefault);
    cudaHostAlloc(&h_right_halo, num_halo_bytes, cudaHostAllocDefault);

    cudaStream_t stream0, stream1;
    cudaStreamCreate(&stream0);
    cudaStreamCreate(&stream1);

    int left_neighbor = (pid > 0) ? pid - 1 : MPI_PROC_NULL;
    int right_neighbor = (pid < np - 2) ? pid + 1 : MPI_PROC_NULL;

    int left_halo_offset = 0;
    int right_halo_offset = dimx * dimy * (dimz + 4);
    int left_stagel_offset = 0;
    int right_stagel_offset = dimx * dimy * (dimz - 4);
    int stage2_offset = num_halo_points;
    MPI_Barrier(MPI_COMM_WORLD);

    for (int i = 0; i < nreps; i++) {
        call_stencil_kernel(d_output + left_stagel_offset, d_input + left_stagel_offset, dimx, dimy, 12, stream0);
        call_stencil_kernel(d_output + right_stagel_offset, d_input + right_stagel_offset, dimx, dimy, 12, stream0);

        call_stencil_kernel(d_output + stage2_offset, d_input + stage2_offset, dimx, dimy, dimz, stream1);
    
        cudaMemcpyAsync(h_left_boundary, d_output + num_halo_points + left_stagel_offset, num_halo_points, cudaMemcpyDeviceToHost, stream0);
        cudaMemcpyAsync(h_right_boundary, d_output + num_halo_points + right_stagel_offset, num_halo_points, cudaMemcpyDeviceToHost, stream0);
        cudaStreamSynchronize(stream0);

        MPI_Sendrecv(h_left_boundary, num_halo_points, MPI_FLOAT, left_neighbor, i, h_right_halo, num_halo_points, MPI_FLOAT, right_neighbor, i, MPI_COMM_WORLD, &status);
        MPI_Sendrecv(h_right_boundary, num_halo_points, MPI_FLOAT, right_neighbor, i, h_left_halo, num_halo_points, MPI_FLOAT, left_neighbor, i, MPI_COMM_WORLD, &status);
    
        cudaMemcpyAsync(d_output + left_halo_offset, h_left_halo, num_halo_bytes, cudaMemcpyHostToDevice, stream0);
        cudaMemcpyAsync(d_output + right_halo_offset, h_right_halo, num_halo_bytes, cudaMemcpyHostToDevice, stream0);
        cudaDeviceSynchronize();
    
        std::swap(d_input, d_output);
    }
    MPI_Barrier(MPI_COMM_WORLD);

    cudaMemcpy(h_output, d_output, num_bytes, cudaMemcpyDeviceToHost);
    float* send_address = h_output + num_halo_points;
    MPI_Send(send_address, dimx * dimy *  dimz, MPI_FLOAT, server_process, DATA_COLLECT, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);

    free(h_input); free(h_output);
    cudaFreeHost(h_left_boundary); cudaFreeHost(h_right_boundary);
    cudaFreeHost(h_left_halo); cudaFreeHost(h_right_halo);
    cudaFree(d_input); cudaFree(d_output);
}



void random_data(float* arr, int x, int y, int z, float mn, float mx) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(mn, mx);

    for (int i = 0; i < x * y * z; i ++)
        arr[i] = dis(gen);
}

void data_server(int dimx, int dimy, int  dimz, int nreps) {
    int np;
    MPI_Comm_size(MPI_COMM_WORLD, &np);

    uint32_t num_comp_nodes  = np - 1, first_node = 0, last_node = np - 2;
    uint32_t num_points  = dimx *  dimy * dimz;
    uint32_t num_bytes = num_points * sizeof(float);
    float* input = 0;
    float* output = 0;
    input = (float*)malloc(num_bytes);
    output = (float*)malloc(num_bytes);
    if (input == NULL || output == NULL) {
        printf("server couldn't allocate memory\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    random_data(input, dimx, dimy, dimz, 1., 10.);
    
    int edge_num_points = dimx * dimy * ((dimz / num_comp_nodes) + 4);
    int int_num_points = dimx * dimy * ((dimz / num_comp_nodes) + 8);
    float* send_address = input;

    MPI_Send(send_address, edge_num_points, MPI_FLOAT, first_node, 0, MPI_COMM_WORLD);
    send_address += dimx * dimy * ((dimz / num_comp_nodes) - 4);

    for (int process = 1; process < last_node; process ++) {
        MPI_Send(send_address, int_num_points, MPI_FLOAT, process, 0, MPI_COMM_WORLD);
        send_address += dimx * dimy * ((dimz / num_comp_nodes));
    }

    MPI_Send(send_address, edge_num_points, MPI_FLOAT, last_node, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);

    MPI_Status status;

    for (int process = first_node; process <= last_node; process ++) {
        MPI_Recv(output + process * num_points / num_comp_nodes, num_points / num_comp_nodes, MPI_FLOAT, process, DATA_COLLECT, MPI_COMM_WORLD, &status);
    }

    store_output(output, dimx, dimy, dimz);
    free(input);
    free(output);
}


int main(int argc, char* argv[]) {
    int pad  = 0,  dimx = 480 + pad, dimy = 480, dimz = 400,  nreps = 100;
    int pid = -1, np = -1;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &pid);
    MPI_Comm_size(MPI_COMM_WORLD, &np);
    if (np < 3) {
        if (pid == 0) {
            printf("Needed 3 or more processes.\n");
        }   
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (pid < np - 1)
        compute_node_stencil(dimx, dimy, dimz / (np - 1), nreps);
    else
        data_server(dimx, dimy, dimz, nreps);

    MPI_Finalize();
    return 0;
}