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

// global-q/stripe-sa/non-sep/lower-bound/

#define FTR_SIZE_S 33554432

#define TILE_LOG_S 5
#define TILE_SIZ_S 32

typedef struct
{
	int start;     // Index of first adjacent node in Ea	
	int length;    // Number of adjacent nodes 
} Node;

#include "../tools/shuffle_graph.cuh"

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

__device__ int ftr_SQ[FTR_SIZE_S];
__device__ int ftr_size_SQ;
__global__ void CUDA_BFS_KERNEL_CG_NEW(Node *node, int *edge, short *cost, bool *done, int *NUM_NODES)
{
    grid_group grid = this_grid();
    thread_group tile_S = tiled_partition(grid, TILE_SIZ_S);
    
    for(short iter = 0; !(*done) || !iter; iter++){
        if(threadIdx.x + blockIdx.x * blockDim.x == 0){
            ftr_size_SQ = 0;
        }
        grid.sync();
        *done = true;
        // stripe scan sa
        for(int idx = threadIdx.x + blockIdx.x * blockDim.x; idx < *NUM_NODES; idx += blockDim.x * gridDim.x){
            if(idx < *NUM_NODES && cost[idx] == iter && node[idx].length){
                ftr_SQ[atomicAdd(&ftr_size_SQ, 1)] = idx ;
            }
        }
        grid.sync();
        for(int j = ((threadIdx.x + blockIdx.x * blockDim.x) >> TILE_LOG_S); j < ftr_size_SQ; j += (blockDim.x * gridDim.x) >> TILE_LOG_S){
            VISIT_tiled(tile_S, node, edge, cost, done, ftr_SQ[j]);
        }
        grid.sync();
    }
}


// The BFS frontier corresponds to all the nodes being processed at the current level.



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
        void *kernelArgs[] = {&node, &edge, &cost, &done, &NUM_NODES};
        dim3 num_blocks(82, 1, 1);
        dim3 block_size(numThreads, 1, 1);


        cout << "num of Nodes: " << *NUM_NODES << endl;
        cout << "num_blocks: " << num_blocks.x << endl;
        cout << "block_size: " << numThreads << endl;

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