#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include "baloon/core_prefill.hpp"
// embed port implementation in this translation unit
#include "../../src/prefill_port/chunked_prefill.cpp"
#include "baloon/port_scalar.hpp"
#define CU(x) do{cudaError_t e=(x);if(e){printf("CUDA %d %s:%d %s\n",e,__FILE__,__LINE__,cudaGetErrorString(e));return 1;}}while(0)
static int test_round_bytes(){
    printf("== round_bytes ==\n");int f=0;
    for(uint64_t b=0;b<2048;b+=7){uint64_t r=baloon::core::round_bytes(b);if(r%256!=0)f++;if(r<b+256)f++;}
    if(baloon::core::round_bytes(0)!=256)f++;
    if(baloon::core::round_bytes(1)!=512)f++;
    printf("  %s (%d)\n",f==0?"PASS":"FAIL",f);return f>0?1:0;
}
static int test_maxblob(){
    printf("== MAXBLOB ==\n");int f=0;
    std::vector<uint64_t> v1={100,200,50,300,10};if(baloon::core::MAXBLOB(v1)!=300)f++;
    std::vector<uint64_t> v2={};if(baloon::core::MAXBLOB(v2)!=0)f++;
    printf("  %s (%d)\n",f==0?"PASS":"FAIL",f);return f>0?1:0;
}
static int test_prefill_bytes(){
    printf("== prefill_bytes ==\n");int f=0;
    baloon::core::PrefillConfig c;c.T=64;c.n_layers=4;c.n_embd=2560;c.hc=4;c.attn_dim=10240;c.kv_dim=256;
    c.n_experts=512;c.top_k=10;c.blob_bytes=1382400;c.dq_bytes=819200;
    baloon::core::Prefill p(c);uint64_t bn=p.bytes_needed(),cb=p.counted_bytes();
    if(bn==0)f++;if(bn!=cb+(8ull<<20))f++;
    printf("  bytes_needed=%lu counted=%lu %s\n",(unsigned long)bn,(unsigned long)cb,f==0?"PASS":"FAIL");return f>0?1:0;
}
static int test_prefill_init_run(){
    printf("== prefill_init_run ==\n");int f=0;
    baloon::core::PrefillConfig c;c.T=32;c.n_layers=2;c.n_embd=128;c.hc=2;c.attn_dim=256;c.kv_dim=64;
    c.n_experts=8;c.top_k=2;c.blob_bytes=1024;c.dq_bytes=512;
    baloon::core::Prefill p(c);if(!p.init(nullptr,0))f++;if(!p.initialized())f++;
    baloon::core::PrefillStats st;if(!p.run(64,{},&st))f++;
    if(st.chunks!=2)f++;if(st.tokens!=64)f++;if(st.layer_calls!=4)f++;
    printf("  chunks=%lu tokens=%lu layers=%lu %s\n",(unsigned long)st.chunks,(unsigned long)st.tokens,(unsigned long)st.layer_calls,f==0?"PASS":"FAIL");return f>0?1:0;
}
static int test_bump_fail(){
    printf("== bump_fail ==\n");int f=0;
    baloon::core::PrefillConfig c;c.T=16;c.n_layers=1;c.n_embd=64;c.hc=1;c.attn_dim=64;c.kv_dim=32;
    c.n_experts=4;c.top_k=2;c.blob_bytes=256;c.dq_bytes=128;
    baloon::core::Prefill p(c);uint8_t tiny[256];memset(tiny,0,sizeof(tiny));
    if(p.init(tiny,sizeof(tiny)))f++;
    printf("  %s (%d)\n",f==0?"PASS":"FAIL",f);return f>0?1:0;
}
static int test_group_experts(){
    printf("== group_experts ==\n");int f=0;
    std::vector<uint32_t> experts={2,0,2,1,0};baloon::core::ExpertGrouping g;
    if(!baloon::core::group_experts(experts,4,g))f++;
    if(g.off.size()!=5)f++;else{if(g.off[0]!=0||g.off[1]!=2||g.off[2]!=3||g.off[3]!=5||g.off[4]!=5)f++;}
    if(g.order.size()!=3)f++;else{if(g.order[0]!=0||g.order[1]!=1||g.order[2]!=2)f++;}
    printf("  %s (%d)\n",f==0?"PASS":"FAIL",f);return f>0?1:0;
}
static int test_native_proj(){
    printf("== native_proj ==\n");int f=0;
    float w[6]={1,2,3,4,5,6},x[3]={1,1,1},out[2]={0,0};
    baloon::core::native_proj(w,x,1,2,3,out);
    if(fabsf(out[0]-6.0f)>1e-4f)f++;if(fabsf(out[1]-15.0f)>1e-4f)f++;
    printf("  %s (%d)\n",f==0?"PASS":"FAIL",f);return f>0?1:0;
}
static int test_layer_assignment(){
    printf("== layer_assignment ==\n");int f=0;
    baloon::core::PrefillConfig c;c.T=8;c.n_layers=8;c.n_embd=64;c.hc=1;c.attn_dim=64;c.kv_dim=32;
    c.n_experts=4;c.top_k=2;c.blob_bytes=256;c.dq_bytes=128;
    baloon::core::Prefill p(c);p.init(nullptr,0);baloon::core::PrefillStats st;p.run(8,{},&st);
    if(st.gdn_calls!=6)f++;if(st.qsa_calls!=2)f++;
    printf("  gdn=%lu qsa=%lu %s\n",(unsigned long)st.gdn_calls,(unsigned long)st.qsa_calls,f==0?"PASS":"FAIL");return f>0?1:0;
}
static int test_constants(){
    printf("== constants ==\n");int f=0;
    if(baloon::core::kPrefillStageRing!=8)f++;if(baloon::core::kPrefillDqRing!=2)f++;
    if(baloon::core::kPrefillSlackBytes!=(8ull<<20))f++;
    printf("  %s (%d)\n",f==0?"PASS":"FAIL",f);return f>0?1:0;
}
__global__ void add_kern(float*a,float*b,float*c,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)c[i]=a[i]+b[i];}
static int test_gpu_add(){
    printf("== gpu_add ==\n");int f=0;const int N=256;
    std::vector<float> ha(N,1.0f),hb(N,2.0f),hc(N,0.0f);float*da,*db,*dc;
    CU(cudaMalloc(&da,N*4));CU(cudaMalloc(&db,N*4));CU(cudaMalloc(&dc,N*4));
    CU(cudaMemcpy(da,ha.data(),N*4,cudaMemcpyHostToDevice));CU(cudaMemcpy(db,hb.data(),N*4,cudaMemcpyHostToDevice));
    add_kern<<<1,256>>>(da,db,dc,N);CU(cudaDeviceSynchronize());
    CU(cudaMemcpy(hc.data(),dc,N*4,cudaMemcpyDeviceToHost));
    for(int i=0;i<N;i++)if(fabsf(hc[i]-3.0f)>1e-5f)f++;
    cudaFree(da);cudaFree(db);cudaFree(dc);
    printf("  %s (%d)\n",f==0?"PASS":"FAIL",f);return f>0?1:0;
}
int main(){
    int rc=0;
    rc|=test_round_bytes();rc|=test_maxblob();rc|=test_prefill_bytes();
    rc|=test_prefill_init_run();rc|=test_bump_fail();rc|=test_group_experts();
    rc|=test_native_proj();rc|=test_layer_assignment();rc|=test_constants();rc|=test_gpu_add();
    printf("\n%s\n",rc==0?"ALL U3D2568FBD6 TESTS PASSED":"SOME TESTS FAILED");
    return rc;
}
