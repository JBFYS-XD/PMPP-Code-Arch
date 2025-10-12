#include "src/Dynamic Paralle/quadtree/parameter.cu"

/**
 * 
 * @brief 四叉树的动态并行实现
 */

__device__ bool check_num_points_and_depth(Quadtree_node &node, Points* points, int num_points, Parameters params) {
    if (params.depth >= params.max_depth || num_points <= params.min_points_per_node) {
        if (params.point_selector == 1) {
            int begin = node.points_begin(), end = node.points_end();
            for (int it = begin + threadIdx.x; it < end; it += blockDim.x) {
                points[0].set_point(it, points[1].get_point(it));
            }
        }
        return true;
    }
    return false;
}

__device__ void count_points_in_children(const Points& in_points, int* smem, int range_begin, int range_end, float2 center) {
    if (threadIdx.x < 4) smem[threadIdx.x] = 0;
    __syncthreads();
    for (int it = range_begin + threadIdx.x; it < range_end; it += blockDim.x) {
        float2 p = in_points.get_point(it);
        if (p.x < center.x && p.y >= center.y)
            atomicAdd(&smem[0], 1);
        if (p.x >= center.x && p.y >= center.y)
            atomicAdd(&smem[1], 1);
        if (p.x < center.x && p.y < center.y)
            atomicAdd(&smem[2], 1);
        if (p.x >= center.x && p.y < center.y)
            atomicAdd(&smem[3], 1);
    }
    __syncthreads();
}

__device__ void scan_for_offsets(int node_points_begin, int* smem) {
    int* smem2 = &smem[4];
    if (threadIdx.x == 0) {
        for (int i = 0; i < 4; i ++)
            smem2[i] = i == 0 ? 0 : smem2[i - 1] + smem[i - 1];
        
        for (int i = 0; i < 4; i ++)
            smem2[i] += node_points_begin;
    }
}

__device__ void reorder_points(Points& out_points, const Points& in_points, int* smem, int range_begin, int range_end, float2 center) {
    int* smem2 = &smem[4];

    for (int it = range_begin + threadIdx.x; it < range_end; it += blockDim.x) {
        int dest;
        float2 p = in_points.get_point(it);
        if (p.x < center.x && p.y >= center.y)
            dest = atomicAdd(&smem[0], 1);
        if (p.x >= center.x && p.y >= center.y)
            dest = atomicAdd(&smem[1], 1);
        if (p.x < center.x && p.y < center.y)
            dest = atomicAdd(&smem[2], 1);
        if (p.x >= center.x && p.y < center.y)
            dest = atomicAdd(&smem[3], 1);
        out_points.set_point(dest, p);
    }
    __syncthreads();
}

__device__ void prepare_children(Quadtree_node* children, Quadtree_node& node, const Bounding_box& bbox, int* smem, float2 center) {
    int child_offset = 4 * node.id();

    children[child_offset + 0].set_id(4 * node.id() + 0);
    children[child_offset + 1].set_id(4 * node.id() + 4);
    children[child_offset + 2].set_id(4 * node.id() + 8);
    children[child_offset + 3].set_id(4 * node.id() + 12);

    const float2& p_min = bbox.get_min();
    const float2& p_max = bbox.get_max();

    children[child_offset + 0].set_bounding_box(p_min.x, center.y, center.x, p_max.y);
    children[child_offset + 1].set_bounding_box(center.x, center.y, p_max.x, p_max.y);
    children[child_offset + 2].set_bounding_box(p_min.x, p_max.y, center.x, center.y);
    children[child_offset + 3].set_bounding_box(center.x, p_max.y, p_max.x, center.y);

    children[child_offset + 0].set_range(node.points_begin(), smem[4 + 0]);
    children[child_offset + 1].set_range(smem[4 + 0], smem[4 + 1]);
    children[child_offset + 2].set_range(smem[4 + 1], smem[4 + 2]);
    children[child_offset + 3].set_range(smem[4 + 2], smem[4 + 3]);

}

__global__ void build_quadtree_kernel(Quadtree_node* nodes, Points* points, Parameters params) {
    __shared__ int smem[8];

    int tx = threadIdx.x;
    int bx = blockIdx.x;

    Quadtree_node& node = nodes[bx];
    node.set_id(node.id() + bx);
    int num_points = node.num_points();

    bool exit = check_num_points_and_depth(node, points, num_points, params);
    if (exit) return;

    const Bounding_box& bbox = node.bounding_box();
    float2 center;
    bbox.computer_center(center);

    int range_begin = node.points_begin();
    int range_end = node.points_end();
    const Points& in_points = points[params.point_selector];
    Points& out_points = points[(params.point_selector + 1) % 2];

    count_points_in_children(in_points, smem, range_begin, range_end, center);

    scan_for_offsets(node.points_begin(), smem);

    reorder_points(out_points, in_points, smem, range_begin, range_end, center);

    if (tx == blockDim.x - 1) {
        Quadtree_node* children = &nodes[params.num_nodes_at_this_level];

        prepare_children(children, node, bbox, smem, center);

        build_quadtree_kernel<<<4, blockDim.x, 8 * sizeof(int)>>>(children, points, Parameters(params, true));
    }

}