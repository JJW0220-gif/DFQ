#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

#ifndef DFQ_A
#define DFQ_A 1
#endif
#ifndef DFQ_F
#define DFQ_F 1
#endif
#ifndef DFQ_K
#define DFQ_K 1
#endif
static_assert((DFQ_A==0||DFQ_A==1)&&(DFQ_F==0||DFQ_F==1)&&(DFQ_K==0||DFQ_K==1));
constexpr int B = 82, T = 1024;
#define FTR_SIZE_A 2048
#define TILE_LOG_A 5
#define TILE_SIZ_A (1 << TILE_LOG_A)
struct Node { int start, length; };

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cooperative_groups.h>
using namespace cooperative_groups;
#if DFQ_A
#define DFQ_ADAPTIVE_SCAN
#endif
#if DFQ_F
// 此分支已包含 DFQ_EDGE_ROTATE 和 DFQ_EDGE_FASTPATH 的實際程式。
#define DFQ_EDGE_SPLIT
#endif
#if DFQ_K
#define DFQ_KNOWN_LEVEL
#endif

// [A] 每個 CTA 的頂點數最多相差一個。
__device__ __forceinline__ void dfq_balanced_scan_bounds(
    size_t vertices, size_t& begin, size_t& end) {
    begin = vertices * blockIdx.x / gridDim.x;
    end = vertices * (blockIdx.x + 1) / gridDim.x;
}

__device__ inline void VISIT_tiled(thread_group tile, Node *node, int *edge, short *cost, bool *done, int ftr, short iter)
{
    int start = node[ftr].start;
    int end = start + node[ftr].length;

    for(int i = start+tile.thread_rank(); i < end; i += tile.size()){
        int nid = edge[i];
        if(cost[nid] < 0){
#ifdef DFQ_KNOWN_LEVEL
            cost[nid] = iter + 1;  // [K1] 一般路徑
#else
            cost[nid] = cost[ftr] + 1;
#endif
            *done = false;
        }
    }
}

__device__ int NODE_i;
template<bool Split>
__global__ void CUDA_BFS_KERNEL_CG_NEW(Node *node, int *edge, short *cost, bool *done, int *NUM_NODES
#ifdef DFQ_EDGE_SPLIT
    , int *split_vertices, int *split_count
#endif
)
{
    __shared__ int ftr_AQ[FTR_SIZE_A], ftr_size_AQ;
    grid_group grid = this_grid();
    thread_group tile_S = tiled_partition(grid, TILE_SIZ_A);

    for(short iter = 0; !(*done) || !iter; iter++){
        if(threadIdx.x == 0){
            ftr_size_AQ = 0;
        }
        if(threadIdx.x + blockIdx.x * blockDim.x == 0){
            NODE_i = gridDim.x * blockDim.x;
#ifdef DFQ_EDGE_SPLIT
            if constexpr (Split) *split_count = 0;
#endif
        }
        grid.sync();
        *done = true;
        // [A] 小圖使用 floor(b*N/B) 到 floor((b+1)*N/B) 的半開區間。
        // 大圖與 Base 一樣，每次前進整個 grid 的執行緒數。
#ifdef DFQ_ADAPTIVE_SCAN
        bool small_graph = (size_t)*NUM_NODES <= (size_t)blockDim.x * gridDim.x;
        size_t partition_begin = blockIdx.x * (size_t)blockDim.x;
        size_t partition_end = *NUM_NODES;
        if(small_graph) dfq_balanced_scan_bounds(*NUM_NODES, partition_begin, partition_end);
        for(size_t base = partition_begin; base < partition_end;
            base += small_graph ? blockDim.x : (size_t)blockDim.x * gridDim.x){
            size_t idx = base + threadIdx.x;
            bool in_range = idx < partition_end;
#else
        for(int base = blockIdx.x * blockDim.x;
            base < *NUM_NODES;
            base += blockDim.x * gridDim.x){

            int idx = base + threadIdx.x;
            bool in_range = idx < *NUM_NODES;
#endif
            bool is_frontier = in_range && cost[idx] == iter && node[idx].length;
#ifdef DFQ_EDGE_SPLIT
            // 辨識 High-Degree Vertex
            if constexpr (Split) {
                // [F1] 同一頂點只走一條路徑，避免重複展開。
                if (is_frontier && node[idx].length >= 2048) {
                    split_vertices[atomicAdd(split_count, 1)] = idx;
                    is_frontier = false;
                }
            }
#endif
            // [DFQ-S] 一般頂點仍使用自己的 CTA shared queue。
            if(is_frontier){
                ftr_AQ[atomicAdd(&ftr_size_AQ, 1)] = idx;
            }
            __syncthreads();
            if(ftr_size_AQ >= FTR_SIZE_A - blockDim.x){
                for(int j = threadIdx.x >> TILE_LOG_A; j < ftr_size_AQ; j += blockDim.x >> TILE_LOG_A){
                    VISIT_tiled(tile_S, node, edge, cost, done, ftr_AQ[j], iter);
                }
                __syncthreads();
                if(threadIdx.x == 0){
                    ftr_size_AQ = 0;
                }
                __syncthreads();
            }
        }
        for(int j = threadIdx.x >> TILE_LOG_A; j < ftr_size_AQ; j += blockDim.x >> TILE_LOG_A){
            VISIT_tiled(tile_S, node, edge, cost, done, ftr_AQ[j], iter);
        }
#ifdef DFQ_EDGE_SPLIT

        // 把工作分給整個 Grid
        if constexpr (Split) {
            // [F2] 等所有 CTA 都寫完當層的 split list 再讀。
            grid.sync();
            for (int item = 0; item < *split_count; ++item) {
                int ftr = split_vertices[item];
                int start = node[ftr].start;
                int end = start + node[ftr].length;
                int split_block = blockIdx.x;
                // [F2] item k 的第一塊工作交給 CTA (k % gridDim.x)。
                split_block = (blockIdx.x + gridDim.x - item % gridDim.x) % gridDim.x;
                for (int i = start + split_block * blockDim.x + threadIdx.x; i < end;
                     i += blockDim.x * gridDim.x) {
                    int nid = edge[i];
                    if (cost[nid] < 0) {
#ifdef DFQ_KNOWN_LEVEL
                        cost[nid] = iter + 1;  // [K2] 切邊路徑
#else
                        cost[nid] = cost[ftr] + 1;
#endif
                        *done = false;
                    }
                }
            }
            // [F3] 只有真正切邊的層才需要第二個 barrier。
            if (*split_count > 0) grid.sync();
        } else {
            grid.sync();
        }
#else
        grid.sync();
#endif
    }
}


// 頂點 ID 重排與舊 ID 到新 ID 的對應，與實驗使用的工具相同。
inline void shuffle_cuda_check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(error) << std::endl;
        std::exit(1);
    }
}

__global__ void shuffle_edges(const Node* old_nodes, const int* old_edges,
                              const Node* new_nodes, int* new_edges,
                              const int* permutation, int vertices) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int stride = gridDim.x * blockDim.x / 32;
    for (int old = warp; old < vertices; old += stride) {
        Node src = old_nodes[old];
        int dest = new_nodes[permutation[old]].start;
        for (int j = lane; j < src.length; j += 32)
            new_edges[dest + j] = permutation[old_edges[src.start + j]];
    }
}

class ShuffledGraph {
    int vertices_;
    const Node* original_nodes_;
    const int* original_edges_;
    Node* nodes_ = nullptr;
    int* edges_ = nullptr;
    int* device_permutation_ = nullptr;
    std::vector<Node> original_host_, new_host_;
    std::vector<int> order_, permutation_;
    std::uint64_t fingerprint_ = 0;

public:
    ShuffledGraph(Node* nodes, int* edges, int vertices, int edge_count, int device)
        : vertices_(vertices), original_nodes_(nodes), original_edges_(edges),
          original_host_(nodes, nodes + vertices), new_host_(vertices),
          order_(vertices), permutation_(vertices) {
        shuffle_cuda_check(cudaMalloc(&nodes_, sizeof(Node) * vertices), "allocate shuffled nodes");
        shuffle_cuda_check(cudaMalloc(&edges_, sizeof(int) * (size_t)std::max(1, edge_count)), "allocate shuffled edges");
        shuffle_cuda_check(cudaMalloc(&device_permutation_, sizeof(int) * vertices), "allocate permutation");
        cudaMemLocation location{};
        location.type = cudaMemLocationTypeDevice;
        location.id = device;
        shuffle_cuda_check(cudaMemPrefetchAsync(nodes, sizeof(Node) * vertices, location, 0, nullptr), "prefetch original nodes");
        shuffle_cuda_check(cudaMemPrefetchAsync(edges, sizeof(int) * (size_t)std::max(1, edge_count), location, 0, nullptr), "prefetch original edges");
    }

    void prepare(unsigned int seed) {
        std::iota(order_.begin(), order_.end(), 0);
        std::mt19937 rng(seed);
        std::shuffle(order_.begin(), order_.end(), rng);
        int offset = 0;
        fingerprint_ = 14695981039346656037ULL;
        for (int id = 0; id < vertices_; ++id) {
            int old = order_[id];
            permutation_[old] = id;
            fingerprint_ = (fingerprint_ ^ static_cast<std::uint32_t>(old)) * 1099511628211ULL;
            new_host_[id] = {offset, original_host_[old].length};
            offset += original_host_[old].length;
        }
        shuffle_cuda_check(cudaMemcpy(nodes_, new_host_.data(), sizeof(Node) * vertices_, cudaMemcpyHostToDevice), "copy shuffled nodes");
        shuffle_cuda_check(cudaMemcpy(device_permutation_, permutation_.data(), sizeof(int) * vertices_, cudaMemcpyHostToDevice), "copy permutation");
        shuffle_edges<<<256, 256>>>(original_nodes_, original_edges_, nodes_, edges_, device_permutation_, vertices_);
        shuffle_cuda_check(cudaGetLastError(), "launch edge shuffle");
        shuffle_cuda_check(cudaDeviceSynchronize(), "shuffle edges");
    }

    Node* nodes() const { return nodes_; }
    int* edges() const { return edges_; }
    int mapped(int old) const { return permutation_[old]; }
    std::uint64_t fingerprint() const { return fingerprint_; }

    ~ShuffledGraph() {
        shuffle_cuda_check(cudaFree(nodes_), "free shuffled nodes");
        shuffle_cuda_check(cudaFree(edges_), "free shuffled edges");
        shuffle_cuda_check(cudaFree(device_permutation_), "free permutation");
    }
};

#endif

// 輸入：N M source，接著 N 組 offset degree，再接著 M 組 destination weight。
struct Graph {
    int n, m, source, max_degree=0;
    vector<Node> node;
    vector<int> edge;
    explicit Graph(const char* path) {
        ifstream in(path);
        if (!(in>>n>>m>>source) || n<=0 || m<0 || source<0 || source>=n ||
            n>INT_MAX-B*T || m>INT_MAX-B*T)
            throw runtime_error("invalid or oversized CSR header");
        node.resize(n);
        edge.resize(m);
        int offset=0;
        for(auto& v:node) {
            if(!(in>>v.start>>v.length)||v.start!=offset||v.length<0||v.length>m-offset)
                throw runtime_error("invalid CSR row");
            offset+=v.length;
            max_degree=max(max_degree,v.length); // [F0] 全圖最大出度，計時區間之外
        }
        if(offset!=m) throw runtime_error("CSR edge count mismatch");
        int weight;
        for(auto& v:edge)
            if(!(in>>v>>weight)||v<0||v>=n) throw runtime_error("invalid destination");
    }
    vector<int> reference() const {
        vector<int> d(n,-1), q{source};
        d[source]=0;
        for(size_t k=0;k<q.size();++k) {
            int u=q[k];
            Node r=node[u];
            for(int j=0;j<r.length;++j) {
                int v=edge[r.start+j];
                if(d[v]<0) { d[v]=d[u]+1; q.push_back(v); }
            }
        }
        return d;
    }
};

// GPU driver. CUDA 13 的 cudaMemPrefetchAsync 介面與原專案相同。
#ifdef __CUDACC__
#define CUDA_OK(expr) shuffle_cuda_check((expr), #expr)
template<class U> struct Managed {
    U* ptr=nullptr;
    explicit Managed(size_t count) {
        if(count) CUDA_OK(cudaMallocManaged(&ptr,count*sizeof(U)));
    }
    Managed(const Managed&)=delete;
    Managed& operator=(const Managed&)=delete;
    ~Managed(){ if(ptr) cudaFree(ptr); }
};

int run(const Graph& g, const vector<int>& ref, int reps, bool permute) {
    int device=0, coop=0;
    CUDA_OK(cudaGetDevice(&device));
    CUDA_OK(cudaDeviceGetAttribute(&coop,cudaDevAttrCooperativeLaunch,device));
    if(!coop) throw runtime_error("GPU must support cooperative launch");
    if(*max_element(ref.begin(),ref.end())>=SHRT_MAX)
        throw runtime_error("BFS too deep for the original short iteration counter");
    Managed<Node> nodes(g.n);
    Managed<int> edges(max(1,g.m)), size(1);
    Managed<short> distances(g.n);
    Managed<bool> flag(1);
    int* NUM_NODES=size.ptr;
    *NUM_NODES=g.n;
    copy(g.node.begin(),g.node.end(),nodes.ptr);
    copy(g.edge.begin(),g.edge.end(),edges.ptr);
    Node* node=nodes.ptr;
    int* edge=edges.ptr;
    short* cost=distances.ptr;
    bool* done=flag.ptr;
    // [F0] 這個 bool 選擇使用或略過切邊的兩個 template 實例。
    void* kernel=(void*)CUDA_BFS_KERNEL_CG_NEW<false>;
#ifdef DFQ_EDGE_SPLIT
    Managed<int> split_list(g.n), list_size(1);
    int* split_vertices=split_list.ptr;
    int* split_count=list_size.ptr;
    if(g.max_degree>=2048) kernel=(void*)CUDA_BFS_KERNEL_CG_NEW<true>;
#endif
    void* args[]={&node,&edge,&cost,&done,&NUM_NODES
#ifdef DFQ_EDGE_SPLIT
        ,&split_vertices,&split_count
#endif
    };
    int perSM=0, smCount=0;
    CUDA_OK(cudaDeviceGetAttribute(&smCount,cudaDevAttrMultiProcessorCount,device));
    CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSM,kernel,T,0));
    if(perSM*smCount<B) throw runtime_error("GPU cannot co-reside all 82 CTAs");
    cudaMemLocation loc{};
    loc.type=cudaMemLocationTypeDevice;
    loc.id=device;
    unique_ptr<ShuffledGraph> shuffled;
    if(permute) shuffled=make_unique<ShuffledGraph>(node,edge,g.n,g.m,device);
    cudaEvent_t start,stop;
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    double total=0;
    int failed=0;
    for(int rep=0;rep<reps;++rep) {
        if(permute){
            shuffled->prepare(rep+1);
            node=shuffled->nodes();
            edge=shuffled->edges();
            cout<<"seed="<<rep+1<<" fingerprint="<<shuffled->fingerprint()<<" ";
        } else {
            CUDA_OK(cudaMemPrefetchAsync(node,g.n*sizeof(Node),loc,0,nullptr));
            if(g.m) CUDA_OK(cudaMemPrefetchAsync(edge,g.m*sizeof(int),loc,0,nullptr));
        }
        fill_n(cost,g.n,short(-1));
        cost[permute ? shuffled->mapped(g.source) : g.source]=0;
        *done=false;
        CUDA_OK(cudaMemPrefetchAsync(cost,g.n*sizeof(short),loc,0,nullptr));
        CUDA_OK(cudaMemPrefetchAsync(done,sizeof(bool),loc,0,nullptr));
        CUDA_OK(cudaMemPrefetchAsync(NUM_NODES,sizeof(int),loc,0,nullptr));
        CUDA_OK(cudaEventRecord(start));
        CUDA_OK(cudaLaunchCooperativeKernel(kernel,dim3(B),dim3(T),args));
        CUDA_OK(cudaEventRecord(stop));
        CUDA_OK(cudaEventSynchronize(stop));
        float ms=0;
        CUDA_OK(cudaEventElapsedTime(&ms,start,stop));
        total+=ms;
        int errors=0;
        for(int u=0;u<g.n;++u)
            errors+=(cost[permute ? shuffled->mapped(u) : u]!=ref[u]);
        failed+=errors>0;
        cout<<"kernel_ms="<<ms<<" errors="<<errors<<"\n";
    }
    CUDA_OK(cudaEventDestroy(start));
    CUDA_OK(cudaEventDestroy(stop));
    cout<<"mean_ms="<<total/reps<<" failed_runs="<<failed<<"\n";
    return failed?1:0;
}
#else
// 獨立的 CPU 分工模型，不用 CUDA。模擬每層掃描與工作分配，不模擬並發時序。
// order[new_id] = old_id。距離以原編號儲存，因此可直接與 CPU BFS 比較。
int run(const Graph& g, const vector<int>& ref, int reps, bool permute) {
    const bool small=DFQ_A && g.n<=B*T;
    const bool split=DFQ_F && g.max_degree>=2048;
    vector<int> order(g.n), d(g.n), seen(g.n), hits(g.m), hubs;
    for(int rep=0;rep<reps;++rep) {
        iota(order.begin(),order.end(),0);
        if(permute) { mt19937 rng(rep+1); shuffle(order.begin(),order.end(),rng); }
        fill(d.begin(),d.end(),-1);
        fill(hits.begin(),hits.end(),0);
        d[g.source]=0;
        bool changed=true;
        for(int level=0;changed;++level) {
            changed=false;
            fill(seen.begin(),seen.end(),0);
            hubs.clear();
            auto visit=[&](int u,int j) {
                if(++hits[j]!=1) throw runtime_error("duplicate edge");
                int v=g.edge[j];
                if(d[v]<0) { d[v]=(DFQ_K?level:d[u])+1; changed=true; }
            };
            for(int b=0;b<B;++b) {
                int lo=small ? int(1LL*g.n*b/B) : b*T;
                int hi=small ? int(1LL*g.n*(b+1)/B) : g.n;
                for(int base=lo;base<hi;base+=small?T:B*T) {
                    for(int id=base;id<min(hi,base+T);++id) {
                        if(++seen[id]!=1) throw runtime_error("duplicate vertex");
                        int u=order[id]; Node r=g.node[u];
                        if(d[u]!=level || !r.length) continue;
                        if(split && r.length>=2048) hubs.push_back(u);
                        else for(int j=0;j<r.length;++j) visit(u,r.start+j);
                    }
                }
            }
            if(find(seen.begin(),seen.end(),0)!=seen.end()) throw runtime_error("missed vertex");
            for(int item=0;item<int(hubs.size());++item) {
                int u=hubs[item]; Node r=g.node[u];
                for(int b=0;b<B;++b) {
                    int rank=(b+B-item%B)%B;
                    for(int base=rank*T;base<r.length;base+=T*B)
                        for(int j=base;j<min(r.length,base+T);++j) visit(u,r.start+j);
                }
            }
        }
        if(d!=ref) throw runtime_error("distance mismatch");
        for(int u=0;u<g.n;++u) {
            Node r=g.node[u];
            for(int j=0;j<r.length;++j)
                if(hits[r.start+j]!=(ref[u]>=0)) throw runtime_error("incorrect edge coverage");
        }
    }
    cout<<"CPU model PASS repeats="<<reps<<" (no GPU timing)\n";
    return 0;
}
#endif

int main(int argc,char** argv) try {
    if(argc<2) { cerr<<"usage: "<<argv[0]<<" graph.txt [graph2.txt ...]\n"; return 2; }
    const char* r=getenv("DFQ_REPEAT");
    const char* p=getenv("DFQ_SHUFFLE");
    size_t pos=0;
    int reps=r?stoi(r,&pos):1;
    if(reps<=0 || (r && r[pos])) throw runtime_error("DFQ_REPEAT must be positive");
    bool permute=p && string(p)=="1";
    int code=0;
    cout<<fixed<<setprecision(6)<<"A="<<DFQ_A<<" F="<<DFQ_F<<" K="<<DFQ_K<<"\n";
    for(int arg=1;arg<argc;++arg) {
        Graph g(argv[arg]);
        cout<<argv[arg]<<" N="<<g.n<<" M="<<g.m<<" source="<<g.source
            <<" max_degree="<<g.max_degree<<" split="<<(DFQ_F && g.max_degree>=2048)<<"\n";
        code|=run(g,g.reference(),reps,permute);
    }
    return code;
} catch(const exception& e) {
    cerr<<"Error: "<<e.what()<<"\n"; return 2;
}

