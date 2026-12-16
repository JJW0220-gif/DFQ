#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <bits/stdc++.h>
#include <cooperative_groups.h>
using namespace std;
using namespace cooperative_groups;
namespace cg = cooperative_groups;

// shared-q/atomic-sa/non-sep/lower-bound/

#ifndef TILE_LOG_A
#define TILE_LOG_A 5
#endif
#if TILE_LOG_A < 0 || TILE_LOG_A > 5
#error TILE_LOG_A must be between 0 and 5
#endif
#define TILE_SIZ_A (1 << TILE_LOG_A)
#ifndef FTR_SIZE_A
#define FTR_SIZE_A 2048
#endif
#if FTR_SIZE_A < 2048
#error FTR_SIZE_A must hold at least two 1024-thread scan batches
#endif

typedef struct
{
	int start;     // Index of first adjacent node in Ea	
	int length;    // Number of adjacent nodes 
} Node;

#include "../tools/shuffle_graph.cuh"
#ifdef DFQ_WARP_STRIPED_SCAN
#include "../tools/dfq_warp_scan.cuh"
#endif
#if defined(DFQ_BALANCED_SCAN) || defined(DFQ_ADAPTIVE_SCAN)
#include "../tools/dfq_balanced_scan.cuh"
#endif
#if (defined(DFQ_WARP_STRIPED_SCAN) + defined(DFQ_BALANCED_SCAN) + defined(DFQ_ADAPTIVE_SCAN)) > 1
#error DFQ scan modes are mutually exclusive
#endif
#if defined(DFQ_EDGE_ROTATE) && !defined(DFQ_EDGE_SPLIT)
#error DFQ_EDGE_ROTATE requires DFQ_EDGE_SPLIT
#endif
#if (defined(DFQ_EDGE_FASTPATH) || defined(DFQ_EDGE_LEVEL_ADAPTIVE)) && !defined(DFQ_EDGE_SPLIT)
#error Adaptive edge modes require DFQ_EDGE_SPLIT
#endif
#if defined(DFQ_EDGE_LEVEL_ADAPTIVE) && (defined(DFQ_BALANCED_SCAN) || defined(DFQ_WARP_STRIPED_SCAN))
#error Adaptive edge fallback supports original or adaptive scanning
#endif
#ifndef DFQ_EDGE_MIN_EDGES
#define DFQ_EDGE_MIN_EDGES 8192ULL
#endif
#ifndef DFQ_EDGE_MIN_PERCENT
#define DFQ_EDGE_MIN_PERCENT 10ULL
#endif

__device__ inline void VISIT_tiled(thread_group tile, Node *node, int *edge, short *cost, bool *done, int ftr, short iter
#ifdef DFQ_EDGE_PROFILE
    , unsigned long long *edge_counts
#endif
)
{
    int start = node[ftr].start;
    int end = start + node[ftr].length;
#ifdef DFQ_EDGE_PROFILE
    if (tile.thread_rank() == 0)
        atomicAdd(&edge_counts[(int)iter * gridDim.x + blockIdx.x],
                  (unsigned long long)node[ftr].length);
#endif
    
    for(int i = start+tile.thread_rank(); i < end; i += tile.size()){
        int nid = edge[i];
        if(cost[nid] < 0){
#ifdef DFQ_KNOWN_LEVEL
            cost[nid] = iter + 1;
#else
            cost[nid] = cost[ftr] + 1;
#endif
            *done = false;
        }
    }
}

__device__ int NODE_i;
#ifdef DFQ_EDGE_PROFILE
constexpr int edge_profile_levels = 64;
__device__ inline unsigned long long edge_profile_now() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}
#endif
template<bool Split>
__global__ void CUDA_BFS_KERNEL_CG_NEW(Node *node, int *edge, short *cost, bool *done, int *NUM_NODES
#ifdef DFQ_EDGE_SPLIT
    , int *split_vertices, int *split_count
#endif
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
    , unsigned long long *level_work
#endif
#ifdef DFQ_EDGE_PROFILE
    , unsigned long long *edge_counts, unsigned long long *level_ns, unsigned long long *profile_work
#endif
)
{
    __shared__ int ftr_AQ[FTR_SIZE_A], ftr_size_AQ;
    grid_group grid = this_grid();
    thread_group tile_S = tiled_partition(grid, TILE_SIZ_A);
    
    for(short iter = 0; !(*done) || !iter; iter++){
#ifdef DFQ_EDGE_PROFILE
        if (iter >= edge_profile_levels) {
            if (threadIdx.x == 0 && blockIdx.x == 0) level_ns[edge_profile_levels] = 1;
            return;
        }
#endif
        if(threadIdx.x == 0){
            ftr_size_AQ = 0;
        }
        if(threadIdx.x + blockIdx.x * blockDim.x == 0){
            NODE_i = gridDim.x * blockDim.x;
#ifdef DFQ_EDGE_SPLIT
            if constexpr (Split) *split_count = 0;
#endif
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
            if constexpr (Split) {
                level_work[0] = 0;
                level_work[1] = 0;
            }
#endif
        }
        grid.sync();
#ifdef DFQ_EDGE_PROFILE
        unsigned long long level_start = 0;
        if (threadIdx.x == 0 && blockIdx.x == 0) level_start = edge_profile_now();
#endif
        *done = true;
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
        unsigned long long frontier_edges = 0, high_edges = 0;
#endif
#ifdef DFQ_EDGE_PROFILE
        unsigned long long p_vertices = 0, p_edges = 0, p_high = 0, p_high_edges = 0;
#endif
#ifdef DFQ_ADAPTIVE_SCAN
        bool small_graph = (size_t)*NUM_NODES <= (size_t)blockDim.x * gridDim.x;
        size_t partition_begin = blockIdx.x * (size_t)blockDim.x;
        size_t partition_end = *NUM_NODES;
        if(small_graph) dfq_balanced_scan_bounds(*NUM_NODES, partition_begin, partition_end);
        for(size_t base = partition_begin; base < partition_end;
            base += small_graph ? blockDim.x : (size_t)blockDim.x * gridDim.x){
            size_t idx = base + threadIdx.x;
            bool in_range = idx < partition_end;
#elif defined(DFQ_BALANCED_SCAN)
        size_t partition_begin, partition_end;
        dfq_balanced_scan_bounds(*NUM_NODES, partition_begin, partition_end);
        for(size_t base = partition_begin; base < partition_end; base += blockDim.x){
            size_t idx = base + threadIdx.x;
            bool in_range = idx < partition_end;
#elif defined(DFQ_WARP_STRIPED_SCAN)
        for(size_t base = 0; base < (size_t)*NUM_NODES;
            base += (size_t)blockDim.x * gridDim.x){
            size_t idx = dfq_warp_scan_index(base);
            bool in_range = idx < (size_t)*NUM_NODES;
#else
        for(int base = blockIdx.x * blockDim.x;
            base < *NUM_NODES;
            base += blockDim.x * gridDim.x){

            int idx = base + threadIdx.x;
            bool in_range = idx < *NUM_NODES;
#endif
            bool is_frontier = in_range && cost[idx] == iter && node[idx].length;
#ifdef DFQ_EDGE_PROFILE
            if (in_range && cost[idx] == iter) ++p_vertices;
            if (is_frontier) {
                p_edges += node[idx].length;
                if (node[idx].length >= 2048) {
                    ++p_high;
                    p_high_edges += node[idx].length;
                }
            }
#endif
#ifdef DFQ_EDGE_SPLIT
            if constexpr (Split) {
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
                if (is_frontier) frontier_edges += node[idx].length;
#endif
                if (is_frontier && node[idx].length >= 2048) {
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
                    high_edges += node[idx].length;
#endif
                    split_vertices[atomicAdd(split_count, 1)] = idx;
                    is_frontier = false;
                }
            }
#endif
#ifdef DFQ_WARP_AGGREGATE_QUEUE
            unsigned mask = __ballot_sync(0xffffffff, is_frontier);
            if(mask){
                int lane = threadIdx.x & 31;
                int leader = __ffs(mask) - 1;
                int offset = 0;
                if(lane == leader) offset = atomicAdd(&ftr_size_AQ, __popc(mask));
                offset = __shfl_sync(0xffffffff, offset, leader);
                if(is_frontier)
                    ftr_AQ[offset + __popc(mask & ((1u << lane) - 1))] = idx;
            }
#else
            if(is_frontier){
                ftr_AQ[atomicAdd(&ftr_size_AQ, 1)] = idx;
            }
#endif
            __syncthreads();
            if(ftr_size_AQ >= FTR_SIZE_A - blockDim.x){
                for(int j = threadIdx.x >> TILE_LOG_A; j < ftr_size_AQ; j += blockDim.x >> TILE_LOG_A){
                    VISIT_tiled(tile_S, node, edge, cost, done, ftr_AQ[j], iter
#ifdef DFQ_EDGE_PROFILE
                        , edge_counts
#endif
                    );
                }
                __syncthreads();
                if(threadIdx.x == 0){
                    ftr_size_AQ = 0;
                }
                __syncthreads();
            }
        }
        for(int j = threadIdx.x >> TILE_LOG_A; j < ftr_size_AQ; j += blockDim.x >> TILE_LOG_A){
            VISIT_tiled(tile_S, node, edge, cost, done, ftr_AQ[j], iter
#ifdef DFQ_EDGE_PROFILE
                , edge_counts
#endif
            );
        }
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
        if constexpr (Split) {
            for (int delta = 16; delta > 0; delta >>= 1) {
                frontier_edges += __shfl_down_sync(0xffffffff, frontier_edges, delta);
                high_edges += __shfl_down_sync(0xffffffff, high_edges, delta);
            }
            if ((threadIdx.x & 31) == 0) {
                if (frontier_edges) atomicAdd(&level_work[0], frontier_edges);
                if (high_edges) atomicAdd(&level_work[1], high_edges);
            }
        }
#endif
#ifdef DFQ_EDGE_PROFILE
        for (int delta = 16; delta > 0; delta >>= 1) {
            p_vertices += __shfl_down_sync(0xffffffff, p_vertices, delta);
            p_edges += __shfl_down_sync(0xffffffff, p_edges, delta);
            p_high += __shfl_down_sync(0xffffffff, p_high, delta);
            p_high_edges += __shfl_down_sync(0xffffffff, p_high_edges, delta);
        }
        if ((threadIdx.x & 31) == 0) {
            if (p_vertices) atomicAdd(&profile_work[5 * (int)iter], p_vertices);
            if (p_edges) atomicAdd(&profile_work[5 * (int)iter + 1], p_edges);
            if (p_high) atomicAdd(&profile_work[5 * (int)iter + 2], p_high);
            if (p_high_edges) atomicAdd(&profile_work[5 * (int)iter + 3], p_high_edges);
        }
#endif
#ifdef DFQ_EDGE_SPLIT
        if constexpr (Split) {
        grid.sync();
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
        bool split_level = *split_count > 0 && level_work[1] > DFQ_EDGE_MIN_EDGES &&
            level_work[1] * 100ULL > level_work[0] * DFQ_EDGE_MIN_PERCENT;
#endif
#ifdef DFQ_EDGE_PROFILE
        if (blockIdx.x == 0 && threadIdx.x == 0) {
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
            profile_work[5 * (int)iter + 4] = split_level;
#else
            profile_work[5 * (int)iter + 4] = *split_count > 0;
#endif
        }
#endif
        for (int item = 0; item < *split_count; ++item) {
            int ftr = split_vertices[item];
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
            if (!split_level) {
#ifdef DFQ_ADAPTIVE_SCAN
                int owner = (size_t)*NUM_NODES <= (size_t)blockDim.x * gridDim.x
                    ? (int)(((size_t)(ftr + 1) * gridDim.x - 1) / *NUM_NODES)
                    : (ftr / blockDim.x) % gridDim.x;
#else
                int owner = (ftr / blockDim.x) % gridDim.x;
#endif
                if (blockIdx.x == owner && threadIdx.x < TILE_SIZ_A)
                    VISIT_tiled(tile_S, node, edge, cost, done, ftr, iter
#ifdef DFQ_EDGE_PROFILE
                        , edge_counts
#endif
                    );
                continue;
            }
#endif
            int start = node[ftr].start;
            int end = start + node[ftr].length;
            int split_block = blockIdx.x;
#ifdef DFQ_EDGE_ROTATE
            split_block = (blockIdx.x + gridDim.x - item % gridDim.x) % gridDim.x;
#endif
#ifdef DFQ_EDGE_PROFILE
            unsigned int processed = 0;
#endif
            for (int i = start + split_block * blockDim.x + threadIdx.x; i < end;
                 i += blockDim.x * gridDim.x) {
                int nid = edge[i];
#ifdef DFQ_EDGE_PROFILE
                ++processed;
#endif
                if (cost[nid] < 0) {
#ifdef DFQ_KNOWN_LEVEL
                    cost[nid] = iter + 1;
#else
                    cost[nid] = cost[ftr] + 1;
#endif
                    *done = false;
                }
            }
#ifdef DFQ_EDGE_PROFILE
            unsigned int warp_edges = __reduce_add_sync(0xffffffff, processed);
            if ((threadIdx.x & 31) == 0)
                atomicAdd(&edge_counts[(int)iter * gridDim.x + blockIdx.x],
                          (unsigned long long)warp_edges);
#endif
        }
#if defined(DFQ_EDGE_FASTPATH) || defined(DFQ_EDGE_LEVEL_ADAPTIVE)
        if (*split_count > 0) grid.sync();
#else
        grid.sync();
#endif
        } else {
            grid.sync();
        }
#else
        grid.sync();
#endif
#ifdef DFQ_EDGE_PROFILE
        if (threadIdx.x == 0 && blockIdx.x == 0)
            level_ns[iter] = edge_profile_now() - level_start;
#endif
    }
}

int main(int argc, char* argv[])
{
    printf("\033[0;1;33m"); cout << argv[1] + 15; printf("\033[0;1m\n");
	ifstream fin;
    int _, *NUM_NODES, NUM_EDGES, SOURCE;
    cudaMallocManaged(&NUM_NODES, sizeof(int));
    fin.open(argv[1]);
    fin >> *NUM_NODES >> NUM_EDGES >> SOURCE;
#ifdef DFQ_BENCH_SOURCE
    if (const char *source_text = getenv("DFQ_SOURCE")) {
        char *end = nullptr;
        errno = 0;
        long selected = strtol(source_text, &end, 10);
        if (errno || end == source_text || *end != '\0' || selected < 0 || selected >= *NUM_NODES) {
            cerr << "Invalid DFQ_SOURCE" << endl;
            return 1;
        }
        SOURCE = (int)selected;
    }
#endif

	Node* node;
	int* edge;
	short* cost;
	int* count;
    cudaMallocManaged(&node, sizeof(Node)*(*NUM_NODES));
    cudaMallocManaged(&edge, sizeof(int)*NUM_EDGES);
    cudaMallocManaged(&cost, sizeof(short)*(*NUM_NODES));
    cudaMallocManaged(&count, sizeof(int));
#ifdef DFQ_EDGE_FASTPATH
    int max_degree = 0;
#endif
    for(int i=0;i<*NUM_NODES;i++) {
        fin >> node[i].start >> node[i].length;
#ifdef DFQ_EDGE_FASTPATH
        max_degree = max(max_degree, node[i].length);
#endif
    }
    for(int i=0;i<NUM_EDGES;i++) fin >> edge[i] >> _;
    fin.close();

    for(string is_exit = ""; is_exit != "y"; )
    {
        do{
            if(is_exit == ""){
                cout << "# Nodes : " << *NUM_NODES << endl;
                cout << "# Edges : " <<  NUM_EDGES << endl;
                cout << "Source  : " <<     SOURCE << endl;
            }
            else{
                cout << "Source  : ";
                cin >> SOURCE;
            }
        } while(SOURCE >= *NUM_NODES || SOURCE < 0);

        for(int i=0;i<*NUM_NODES;i++) cost[i] = (i == SOURCE) ? 0 : -1;

        vector<int> F;
        F.push_back(SOURCE);
        bool *X = (bool*)malloc(sizeof(bool)*(*NUM_NODES));
        for(int i=0;i<*NUM_NODES;i++) X[i] = (i == SOURCE);
        int *C = (int*)malloc(sizeof(int)*(*NUM_NODES));
        for(int i=0;i<*NUM_NODES;i++) C[i] = 0;
        // vector<vector<int>> frontier_every_round;
        // int maxi = 0;
        
        for(;!F.empty();)
        {
            vector<int> F_next;
            // maxi = F.size()>maxi?F.size():maxi;
            // vector<int> tmp;
            for(int i=F.size()-1;i>=0;i--)
            {
                int id = F[i];
                // tmp.push_back(id);
                int start = node[id].start;
                int end = start + node[id].length;
                for (int j = start; j < end; j++) 
                {
                    int nid = edge[j];
                    if (X[nid] == false)
                    {
                        X[nid] = true;
                        C[nid] = C[id] + 1;
                        F_next.push_back(nid);
                    }
                }
                F.pop_back();
            }
            F = F_next;
            // sort(tmp.begin(), tmp.end());
            // frontier_every_round.push_back(tmp);
        }

        int numThreads = 1024;
        bool* done;
        cudaMallocManaged(&done, sizeof(bool));
        (*done) = false;
        (*count) = 0;
        int device = -1;
        cudaGetDevice(&device);
#ifdef DFQ_EDGE_SPLIT
        int *split_vertices, *split_count;
        shuffle_cuda_check(cudaMallocManaged(&split_vertices, sizeof(int) * (size_t)*NUM_NODES), "allocate split vertices");
        shuffle_cuda_check(cudaMallocManaged(&split_count, sizeof(int)), "allocate split count");
#endif
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
        unsigned long long *level_work;
        shuffle_cuda_check(cudaMallocManaged(&level_work, 2 * sizeof(*level_work)), "allocate frontier work");
#endif
#ifdef DFQ_EDGE_PROFILE
        if (*max_element(C, C + *NUM_NODES) >= edge_profile_levels) {
            cerr << "BFS exceeds edge profiler level capacity" << endl;
            return 1;
        }
        unsigned long long *edge_counts, *level_ns, *profile_work;
        shuffle_cuda_check(cudaMallocManaged(&edge_counts, sizeof(*edge_counts) * edge_profile_levels * 82), "allocate edge counts");
        shuffle_cuda_check(cudaMallocManaged(&level_ns, sizeof(*level_ns) * (edge_profile_levels + 1)), "allocate level timing");
        shuffle_cuda_check(cudaMallocManaged(&profile_work, sizeof(*profile_work) * 5 * edge_profile_levels), "allocate frontier profile");
#endif
        void *kernelArgs[] = {&node, &edge, &cost, &done, &NUM_NODES
#ifdef DFQ_EDGE_SPLIT
            , &split_vertices, &split_count
#endif
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
            , &level_work
#endif
#ifdef DFQ_EDGE_PROFILE
            , &edge_counts, &level_ns, &profile_work
#endif
        };
        dim3 num_blocks(82, 1, 1);
        dim3 block_size(numThreads, 1, 1);


        cout << "num of Nodes: " << *NUM_NODES << endl;
        cout << "num_blocks: " << num_blocks.x << endl;
        cout << "block_size: " << numThreads << endl;
#ifdef DFQ_EDGE_FASTPATH
        cout << "- Edge graph path = " << (max_degree < 2048 ? "original" : "adaptive") << endl;
#endif

        cudaMemLocation location{};
        location.type = cudaMemLocationTypeDevice;
        location.id = device;
        int repeats = getenv("DFQ_REPEAT") ? atoi(getenv("DFQ_REPEAT")) : 1;
        bool shuffle = getenv("DFQ_SHUFFLE") && string(getenv("DFQ_SHUFFLE")) == "1";
        Node* original_node = node;
        int* original_edge = edge;
        unique_ptr<ShuffledGraph> shuffled;
        if (shuffle) shuffled.reset(new ShuffledGraph(node, edge, *NUM_NODES, NUM_EDGES, device));
        double total_time = 0; int failed_runs = 0;
        for(int rep = 0; rep < repeats; rep++){
        if (shuffle) {
            shuffled->prepare(rep + 1);
            cout << "- Shuffle seed = " << rep + 1 << ", fingerprint = " << shuffled->fingerprint() << endl;
            node = shuffled->nodes();
            edge = shuffled->edges();
        }
#ifdef DFQ_EDGE_PROFILE
        shuffle_cuda_check(cudaMemset(edge_counts, 0, sizeof(*edge_counts) * edge_profile_levels * 82), "reset edge counts");
        shuffle_cuda_check(cudaMemset(level_ns, 0, sizeof(*level_ns) * (edge_profile_levels + 1)), "reset level timing");
        shuffle_cuda_check(cudaMemset(profile_work, 0, sizeof(*profile_work) * 5 * edge_profile_levels), "reset frontier profile");
#endif
#ifdef DFQ_BENCH_HOST_TIME
        auto host_start = std::chrono::steady_clock::now();
#endif
        if(rep || shuffle){
            int mapped_source = shuffle ? shuffled->mapped(SOURCE) : SOURCE;
            for(int i=0;i<*NUM_NODES;i++) cost[i] = (i == mapped_source) ? 0 : -1;
            (*done) = false;
        }
        if (!shuffle) {
            cudaMemPrefetchAsync(node, sizeof(Node)*(*NUM_NODES), location, 0, NULL);
            cudaMemPrefetchAsync(edge, sizeof(int)*NUM_EDGES, location, 0, NULL);
        }
        shuffle_cuda_check(cudaMemPrefetchAsync(cost, sizeof(short)*(*NUM_NODES), location, 0, NULL), "prefetch cost");
        shuffle_cuda_check(cudaMemPrefetchAsync(done, sizeof(bool), location, 0, NULL), "prefetch done");
        shuffle_cuda_check(cudaMemPrefetchAsync(NUM_NODES, sizeof(int), location, 0, NULL), "prefetch node count");
    
        cudaEvent_t start, stop;
        shuffle_cuda_check(cudaEventCreate(&start), "create start event");
        shuffle_cuda_check(cudaEventCreate(&stop), "create stop event");
        shuffle_cuda_check(cudaEventRecord(start), "record start event");
#ifdef DFQ_EDGE_SPLIT
        void *kernel = (void*)CUDA_BFS_KERNEL_CG_NEW<true>;
#ifdef DFQ_EDGE_FASTPATH
        if (max_degree < 2048) kernel = (void*)CUDA_BFS_KERNEL_CG_NEW<false>;
#endif
#else
        void *kernel = (void*)CUDA_BFS_KERNEL_CG_NEW<false>;
#endif
        cudaError_t launchError = cudaLaunchCooperativeKernel(kernel, num_blocks, block_size, kernelArgs);
        if (launchError != cudaSuccess) {
            cerr << "CUDA cooperative kernel launch failed: " << cudaGetErrorString(launchError) << endl;
            return 1;
        }
        shuffle_cuda_check(cudaEventRecord(stop), "record stop event");
        cudaError_t syncError = cudaEventSynchronize(stop);
        if (syncError != cudaSuccess) {
            cerr << "CUDA kernel execution failed: " << cudaGetErrorString(syncError) << endl;
            return 1;
        }
#ifdef DFQ_BENCH_HOST_TIME
        auto host_end = std::chrono::steady_clock::now();
        double host_time = std::chrono::duration<double, std::milli>(host_end - host_start).count();
#endif
        float time;
        shuffle_cuda_check(cudaEventElapsedTime(&time, start, stop), "measure elapsed time");
        shuffle_cuda_check(cudaEventDestroy(start), "destroy start event");
        shuffle_cuda_check(cudaEventDestroy(stop), "destroy stop event");

        int near_nodes = 0, near_errors = 0, dist = 0;
        for (int i = 0; i<*NUM_NODES; i++)
            if(X[i]){
                near_nodes++;
                int id = shuffle ? shuffled->mapped(i) : i;
                if(cost[id] != C[i]) near_errors++;
                else dist = max(dist, cost[id]);
            } else if (cost[shuffle ? shuffled->mapped(i) : i] != -1) near_errors++;
        cout << "- Dist  = " << dist << endl;
        cout << "- Touch = " << (double)near_nodes / (double)(*NUM_NODES) * 100 << " % (" << near_nodes << " / " << *NUM_NODES << ")" << endl;
        (near_errors) ? printf("- Error = \033[31m%d\033[0;1m\n", near_errors) : printf("- Error = 0\n");
        cout << "- Time  = " << time << "ms" << endl;
#ifdef DFQ_EDGE_PROFILE
        if (level_ns[edge_profile_levels]) {
            cerr << "BFS exceeded edge profiler level capacity" << endl;
            return 1;
        }
        int profile_max_level = *max_element(C, C + *NUM_NODES);
        for (int level = 0; level <= profile_max_level; ++level) {
            cout << "- Profile level = " << level << ", ns = " << level_ns[level] << ", edges =";
            for (int block = 0; block < 82; ++block)
                cout << " " << edge_counts[level * 82 + block];
            cout << endl;
            cout << "- Frontier profile level = " << level << ", vertices = " << profile_work[5 * level]
                 << ", edges = " << profile_work[5 * level + 1] << ", high_vertices = "
                 << profile_work[5 * level + 2] << ", high_edges = " << profile_work[5 * level + 3]
                 << ", split = " << profile_work[5 * level + 4] << endl;
        }
#endif
#ifdef DFQ_BENCH_HOST_TIME
        cout << "- BFS host time = " << host_time << "ms" << endl;
#endif
        total_time += time; if(near_errors) failed_runs++;
        }
#ifdef DFQ_EDGE_SPLIT
        shuffle_cuda_check(cudaFree(split_vertices), "free split vertices");
        shuffle_cuda_check(cudaFree(split_count), "free split count");
#endif
#ifdef DFQ_EDGE_LEVEL_ADAPTIVE
        shuffle_cuda_check(cudaFree(level_work), "free frontier work");
#endif
#ifdef DFQ_EDGE_PROFILE
        shuffle_cuda_check(cudaFree(edge_counts), "free edge counts");
        shuffle_cuda_check(cudaFree(level_ns), "free level timing");
        shuffle_cuda_check(cudaFree(profile_work), "free frontier profile");
#endif
        node = original_node;
        edge = original_edge;
        if(repeats > 1) cout << "- Repeat = " << repeats << ", Avg Time = " << total_time / repeats << "ms, Failed = " << failed_runs << endl;

        if(argv[argc - 1][0] == '$')
        {
            printf("\033[5mExit? [y/n]\033[0;1m ");
            cin >> is_exit;
            printf("\033[1A\033[K");
        }
        else is_exit = "y";
    }

    printf("\033[0m");
    cudaFree(NUM_NODES);
    cudaFree(node);
    cudaFree(edge);
    cudaFree(cost);
    cudaFree(count);
}