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

#define TILE_LOG_A 5
#define TILE_SIZ_A 32
#define FTR_SIZE_A 2048

typedef struct
{
	int start;     // Index of first adjacent node in Ea	
	int length;    // Number of adjacent nodes 
} Node;

#include "../tools/shuffle_graph.cuh"
#ifdef DFQ_WARP_STRIPED_SCAN
#include "../tools/dfq_warp_scan.cuh"
#endif
#ifdef DFQ_BALANCED_SCAN
#include "../tools/dfq_balanced_scan.cuh"
#endif

__device__ inline void VISIT_tiled(thread_group tile, Node *node, int *edge, short *cost, bool *done, int ftr)
{
    int start = node[ftr].start;
    int end = start + node[ftr].length;
    
    for(int i = start+tile.thread_rank(); i < end; i += tile.size()){
        int nid = edge[i];
        if(cost[nid] < 0){
            cost[nid] = cost[ftr] + 1;
            *done = false;
        }
    }
}

__device__ int NODE_i;
#if (defined(DFQ_WARP_STRIPED_SCAN) || defined(DFQ_BALANCED_SCAN) || defined(DFQ_FRONTIER_STATS)) && defined(DFQ_STEAL_BATCH)
#error Scan modes and frontier statistics cannot be combined with DFQ_STEAL_BATCH
#endif
#if defined(DFQ_WARP_STRIPED_SCAN) && defined(DFQ_BALANCED_SCAN)
#error DFQ_WARP_STRIPED_SCAN and DFQ_BALANCED_SCAN are mutually exclusive
#endif
#ifdef DFQ_FRONTIER_STATS
__device__ int frontier_cta_counts[82];
#endif
#if (defined(DFQ_CHUNK_SCHEDULER) || defined(DFQ_STEAL_STATS)) && !defined(DFQ_STEAL_BATCH)
#error DFQ_STEAL_BATCH is required
#endif
#ifdef DFQ_STEAL_BATCH
#if DFQ_STEAL_BATCH < 1 || DFQ_STEAL_BATCH > FTR_SIZE_A
#error Invalid DFQ_STEAL_BATCH
#endif
__device__ int steal_cursor[82];
__device__ int steal_changed;
#ifdef DFQ_STEAL_STATS
__device__ unsigned long long steal_owned;
__device__ unsigned long long steal_remote;
#endif

#ifdef DFQ_CHUNK_SCHEDULER
__device__ int chunk_prefix[83];
__device__ int chunk_next;

__global__ void CUDA_BFS_KERNEL_CG_NEW(Node *node, int *edge, short *cost, bool *done, int *NUM_NODES, int *globalQueue, int *globalQueueSizes)
{
    grid_group grid = this_grid();
    thread_group tile = tiled_partition(grid, TILE_SIZ_A);
    __shared__ int batch;
    for (short iter = 0;; iter++) {
        if (blockIdx.x == 0 && threadIdx.x == 0) steal_changed = 0;
        grid.sync();
        for (int base = 0; base < *NUM_NODES; base += gridDim.x * blockDim.x) {
            if (threadIdx.x == 0) globalQueueSizes[blockIdx.x] = 0;
            __syncthreads();
            int idx = base + blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < *NUM_NODES && cost[idx] == iter && node[idx].length) {
                int slot = atomicAdd(&globalQueueSizes[blockIdx.x], 1);
                globalQueue[(size_t)blockIdx.x * FTR_SIZE_A + slot] = idx;
            }
            grid.sync();
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                chunk_prefix[0] = 0;
                for (int q = 0; q < gridDim.x; ++q)
                    chunk_prefix[q + 1] = chunk_prefix[q] + globalQueueSizes[q];
                chunk_next = 0;
            }
            grid.sync();
            while (true) {
                if (threadIdx.x == 0) batch = atomicAdd(&chunk_next, DFQ_STEAL_BATCH);
                __syncthreads();
                if (batch >= chunk_prefix[gridDim.x]) break;
                bool found = false;
                int end = min(batch + DFQ_STEAL_BATCH, chunk_prefix[gridDim.x]);
                for (int j = batch + (threadIdx.x >> TILE_LOG_A);
                     j < end; j += blockDim.x >> TILE_LOG_A) {
                    int lo = 0, hi = gridDim.x;
                    while (lo + 1 < hi) {
                        int mid = (lo + hi) / 2;
                        if (chunk_prefix[mid] <= j) lo = mid;
                        else hi = mid;
                    }
                    int ftr = globalQueue[(size_t)lo * FTR_SIZE_A + j - chunk_prefix[lo]];
                    for (int i = node[ftr].start + tile.thread_rank();
                         i < node[ftr].start + node[ftr].length; i += tile.size()) {
                        int nid = edge[i];
                        if (atomicCAS(reinterpret_cast<unsigned short*>(&cost[nid]),
                                      0xffff, static_cast<unsigned short>(iter + 1)) == 0xffff) {
                            found = true;
                        }
                    }
                }
                if (__any_sync(0xffffffff, found) && tile.thread_rank() == 0)
                    atomicExch(&steal_changed, 1);
                __syncthreads();
            }
            grid.sync();
        }
        bool changed = steal_changed;
        grid.sync();
        if (!changed) break;
    }
}
#else
__global__ void CUDA_BFS_KERNEL_CG_NEW(Node *node, int *edge, short *cost, bool *done, int *NUM_NODES, int *globalQueue, int *globalQueueSizes)
{
    grid_group grid = this_grid();
    thread_group tile = tiled_partition(grid, TILE_SIZ_A);
    __shared__ int batch;
#ifdef DFQ_STEAL_STATS
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        steal_owned = 0;
        steal_remote = 0;
    }
    grid.sync();
#endif
    for (short iter = 0;; iter++) {
        if (blockIdx.x == 0 && threadIdx.x == 0) steal_changed = 0;
        grid.sync();

        for (int base = 0; base < *NUM_NODES; base += gridDim.x * blockDim.x) {
            if (threadIdx.x == 0) {
                globalQueueSizes[blockIdx.x] = 0;
                steal_cursor[blockIdx.x] = 0;
            }
            __syncthreads();
            int idx = base + blockIdx.x * blockDim.x + threadIdx.x;
            if (idx < *NUM_NODES && cost[idx] == iter && node[idx].length) {
                int slot = atomicAdd(&globalQueueSizes[blockIdx.x], 1);
                globalQueue[(size_t)blockIdx.x * FTR_SIZE_A + slot] = idx;
            }
            grid.sync();

            for (int offset = 0; offset < gridDim.x; offset++) {
                int victim = (blockIdx.x + offset) % gridDim.x;
                if (globalQueueSizes[victim] == 0) continue;
                while (true) {
                    if (threadIdx.x == 0)
                        batch = atomicAdd(&steal_cursor[victim], DFQ_STEAL_BATCH);
                    __syncthreads();
                    if (batch >= globalQueueSizes[victim]) break;
                    int end = min(batch + DFQ_STEAL_BATCH, globalQueueSizes[victim]);
#ifdef DFQ_STEAL_STATS
                    if (threadIdx.x == 0) {
                        if (victim == blockIdx.x) atomicAdd(&steal_owned, end - batch);
                        else atomicAdd(&steal_remote, end - batch);
                    }
#endif
                    bool found = false;
                    for (int j = batch + (threadIdx.x >> TILE_LOG_A);
                         j < end; j += blockDim.x >> TILE_LOG_A) {
                        int ftr = globalQueue[(size_t)victim * FTR_SIZE_A + j];
                        for (int i = node[ftr].start + tile.thread_rank();
                             i < node[ftr].start + node[ftr].length; i += tile.size()) {
                            int nid = edge[i];
                            if (atomicCAS(reinterpret_cast<unsigned short*>(&cost[nid]),
                                          0xffff, static_cast<unsigned short>(iter + 1)) == 0xffff) {
                                found = true;
                            }
                        }
                    }
                    if (__any_sync(0xffffffff, found) && tile.thread_rank() == 0)
                        atomicExch(&steal_changed, 1);
                    __syncthreads();
                }
                __syncthreads();
            }
            grid.sync();
        }
        bool changed = steal_changed;
        grid.sync();
        if (!changed) break;
    }
}
#endif
#else
__global__ void CUDA_BFS_KERNEL_CG_NEW(Node *node, int *edge, short *cost, bool *done, int *NUM_NODES, int *globalQueue, int *globalQueueSizes)
{
    // 每個 CTA 使用不同的 Global Queue
    int *ftr_AQ = globalQueue + (size_t)blockIdx.x * FTR_SIZE_A;

    // 每個 CTA 使用不同的 Global Counter
    int &ftr_size_AQ = globalQueueSizes[blockIdx.x];

    grid_group grid = this_grid();
    thread_group tile_S = tiled_partition(grid, TILE_SIZ_A);
    
    for(short iter = 0; !(*done) || !iter; iter++){
        if(threadIdx.x == 0){
            ftr_size_AQ = 0;
#ifdef DFQ_FRONTIER_STATS
            if (iter == 0) frontier_cta_counts[blockIdx.x] = 0;
#endif
        }
        if(threadIdx.x + blockIdx.x * blockDim.x == 0){
            NODE_i = gridDim.x * blockDim.x;
        }
        grid.sync();
        *done = true;
#ifdef DFQ_BALANCED_SCAN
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
            if(in_range && cost[idx] == iter && node[idx].length){
#ifdef DFQ_FRONTIER_STATS
                if (iter == 2) atomicAdd(&frontier_cta_counts[blockIdx.x], 1);
#endif
                ftr_AQ[atomicAdd(&ftr_size_AQ, 1)] = idx;
            }
            __syncthreads();
            if(ftr_size_AQ >= FTR_SIZE_A - blockDim.x){
                for(int j = threadIdx.x >> TILE_LOG_A; j < ftr_size_AQ; j += blockDim.x >> TILE_LOG_A){
                    VISIT_tiled(tile_S, node, edge, cost, done, ftr_AQ[j]);
                }
                __syncthreads();
                if(threadIdx.x == 0){
                    ftr_size_AQ = 0;
                }
                __syncthreads();
            }
        }
        for(int j = threadIdx.x >> TILE_LOG_A; j < ftr_size_AQ; j += blockDim.x >> TILE_LOG_A){
            VISIT_tiled(tile_S, node, edge, cost, done, ftr_AQ[j]);
        }
        grid.sync();
    }
}
#endif

int main(int argc, char* argv[])
{
    printf("\033[0;1;33m"); cout << argv[1] + 15; printf("\033[0;1m\n");
	ifstream fin;
    int _, *NUM_NODES, NUM_EDGES, SOURCE;
    cudaMallocManaged(&NUM_NODES, sizeof(int));
    fin.open(argv[1]);
    fin >> *NUM_NODES >> NUM_EDGES >> SOURCE;

	Node* node;
	int* edge;
	short* cost;
	int* count;
    cudaMallocManaged(&node, sizeof(Node)*(*NUM_NODES));
    cudaMallocManaged(&edge, sizeof(int)*NUM_EDGES);
    cudaMallocManaged(&cost, sizeof(short)*(*NUM_NODES));
    cudaMallocManaged(&count, sizeof(int));
    for(int i=0;i<*NUM_NODES;i++) fin >> node[i].start >> node[i].length;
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
        dim3 num_blocks(82, 1, 1);
        dim3 block_size(numThreads, 1, 1);

        // Global Memory 配置
        int *globalQueue = nullptr;
        int *globalQueueSizes = nullptr;

        // 每個 CTA 有 2048 個 int
        cudaError_t err1 = cudaMalloc(
            &globalQueue,
            (size_t)num_blocks.x * FTR_SIZE_A * sizeof(int)
        );

        // 每個 CTA 有一個 Counter
        cudaError_t err2 = cudaMalloc(
            &globalQueueSizes,
            (size_t)num_blocks.x * sizeof(int)
        );

        if (err1 != cudaSuccess || err2 != cudaSuccess) {
            cerr << "CUDA allocation failed" << endl;
            return 1;
        }

        // 傳入 Kernel 的參數
        void *kernelArgs[] = {
            &node,
            &edge,
            &cost,
            &done,
            &NUM_NODES,
            &globalQueue,
            &globalQueueSizes
        };

        cout << "num_blocks: " << num_blocks.x << endl;
        cout << "block_size: " << block_size.x << endl;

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
        cudaError_t launchError = cudaLaunchCooperativeKernel((void*)CUDA_BFS_KERNEL_CG_NEW, num_blocks, block_size, kernelArgs);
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
        float time;
        shuffle_cuda_check(cudaEventElapsedTime(&time, start, stop), "measure elapsed time");
        shuffle_cuda_check(cudaEventDestroy(start), "destroy start event");
        shuffle_cuda_check(cudaEventDestroy(stop), "destroy stop event");
#ifdef DFQ_FRONTIER_STATS
        int cta_counts[82];
        shuffle_cuda_check(cudaMemcpyFromSymbol(cta_counts, frontier_cta_counts, sizeof(cta_counts)), "read frontier counts");
        int active_ctas = 0, frontier_total = 0;
        for (int cta_count : cta_counts) {
            active_ctas += cta_count > 0;
            frontier_total += cta_count;
        }
        cout << "- Frontier CTA stats = level 2, active " << active_ctas
             << ", min " << *min_element(begin(cta_counts), end(cta_counts))
             << ", max " << *max_element(begin(cta_counts), end(cta_counts))
             << ", total " << frontier_total << endl;
#endif
#if defined(DFQ_STEAL_STATS) && defined(DFQ_STEAL_BATCH) && !defined(DFQ_CHUNK_SCHEDULER)
        unsigned long long owned = 0, remote = 0;
        shuffle_cuda_check(cudaMemcpyFromSymbol(&owned, steal_owned, sizeof(owned)), "read owned work");
        shuffle_cuda_check(cudaMemcpyFromSymbol(&remote, steal_remote, sizeof(remote)), "read stolen work");
        cout << "- Steal stats = owned " << owned << ", remote " << remote << endl;
#endif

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
        total_time += time; if(near_errors) failed_runs++;
        }
        node = original_node;
        edge = original_edge;
        if(repeats > 1) cout << "- Repeat = " << repeats << ", Avg Time = " << total_time / repeats << "ms, Failed = " << failed_runs << endl;

        cudaFree(globalQueue);
        cudaFree(globalQueueSizes);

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