cmake_minimum_required(VERSION 3.28)

project(pmpp_code_arch VERSION 0.1 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

find_package(MPI REQUIRED)

# === 添加可执行文件 ===
add_executable(mpi_example "src/Heter Paralle/MPMD_stencil.cu")

# === 链接 MPI 库 ===
target_link_libraries(mpi_example MPI::MPI_CXX CUDA::cudart)  # C++ 项目用 MPI::MPI_CXX