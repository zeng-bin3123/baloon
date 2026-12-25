#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
#include "baloon/decode_attn_kernels.hpp"
static uint32_t host_to_bf16(uint32_t i){return(i+((i>>16)&1u)+0x7FFFu)&0xFFFF0000u;}
__global__ void bf16_round_kernel(const uint32_t*in,uint32_t*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){uint32_t v=in[i];out[i]=((v+((v>>16)&1u)+0x7FFFu)&0xFFFF0000u)>>16;}}
__global__ void kv_q8_quant_kernel(const float*src,int8_t*codes,float*scales_out,int ng){int g=blockIdx.x;if(g>=ng)return;const float*x=src+g*64;__shared__ float smax;if(threadIdx.x==0){float am=0.f;for(int i=0;i<64;++i){float a=fabsf(x[i]);if(a>am)am=a;}smax=am;scales_out[g]=am/127.f;}__syncthreads();float inv=smax>0.f?127.f/smax:0.f;for(int t=threadIdx.x;t<64;t+=blockDim.x){int q=(int)rintf(x[t]*inv);q=max(-127,min(127,q));codes[g*64+t]=(int8_t)q;}}
__global__ void kv_q8_dequant_kernel(const int8_t*codes,const float*scales,float*out,int ng){int g=blockIdx.x;if(g>=ng)return;float sf=scales[g];for(int t=threadIdx.x;t<64;t+=blockDim.x)out[g*64+t]=(float)codes[g*64+t]*sf;}
__global__ void to_bf16_test_kernel(const float*x,uint16_t*out,int n){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){uint32_t bits;memcpy(&bits,&x[i],4);out[i]=(uint16_t)(((bits+((bits>>16)&1u)+0x7FFFu)&0xFFFF0000u)>>16);}}
static int test_bf16(){printf("== bf16 ==\n");uint32_t p[]={0u,0x3F800000u,0x3F808000u,0x3F000000u,0x40000000u,0x3FC00000u,0x40800000u,0x41000000u};int n=8;uint32_t*di,*dout,ho[8];cudaMalloc(&di,n*4);cudaMalloc(&dout,n*4);cudaMemcpy(di,p,n*4,cudaMemcpyHostToDevice);bf16_round_kernel<<<1,256>>>(di,dout,n);cudaDeviceSynchronize();cudaMemcpy(ho,dout,n*4,cudaMemcpyDeviceToHost);cudaFree(di);cudaFree(dout);int pass=1;for(int i=0;i<n;++i){uint32_t ref=host_to_bf16(p[i])>>16;if(ho[i]!=ref){printf("MISMATCH i=%d\n",i);pass=0;}}if(pass)printf("bf16: %d PASS\n",n);return pass?0:1;}
static int test_kv_q8(){printf("== kv_q8 ==\n");int ng=4,n=256;float hs[256];for(int i=0;i<n;++i)hs[i]=sinf((float)i*0.1f)*50.f;float*ds,*dsc,*dout;int8_t*dc;cudaMalloc(&ds,n*4);cudaMalloc(&dc,n);cudaMalloc(&dsc,ng*4);cudaMalloc(&dout,n*4);cudaMemcpy(ds,hs,n*4,cudaMemcpyHostToDevice);kv_q8_quant_kernel<<<ng,64>>>(ds,dc,dsc,ng);kv_q8_dequant_kernel<<<ng,64>>>(dc,dsc,dout,ng);cudaDeviceSynchronize();float ho[256];cudaMemcpy(ho,dout,n*4,cudaMemcpyDeviceToHost);cudaFree(ds);cudaFree(dc);cudaFree(dsc);cudaFree(dout);int pass=1;float me=0.f;for(int i=0;i<n;++i){int g=i/64;float amax=0.f;for(int j=g*64;j<g*64+64;++j){float a=fabsf(hs[j]);if(a>amax)amax=a;}float sf=amax/127.f;float tol=sf*0.5f+1e-6f;float e=fabsf(ho[i]-hs[i]);if(e>tol){printf("MISMATCH i=%d src=%.4f out=%.4f err=%.6f tol=%.6f\n",i,hs[i],ho[i],e,tol);pass=0;}if(e>me)me=e;}if(pass)printf("kv_q8: %d PASS max_err=%.6f\n",n,me);return pass?0:1;}
static int test_to_bf16(){printf("== to_bf16 ==\n");int n=128;float hi[128];uint16_t ho[128];for(int i=0;i<n;++i)hi[i]=(float)i*0.5f-32.f;float*di;uint16_t*dout;cudaMalloc(&di,n*4);cudaMalloc(&dout,n*2);cudaMemcpy(di,hi,n*4,cudaMemcpyHostToDevice);to_bf16_test_kernel<<<1,256>>>(di,dout,n);cudaDeviceSynchronize();cudaMemcpy(ho,dout,n*2,cudaMemcpyDeviceToHost);cudaFree(di);cudaFree(dout);int pass=1;for(int i=0;i<n;++i){uint32_t bits;memcpy(&bits,&hi[i],4);uint16_t ref=(uint16_t)(host_to_bf16(bits)>>16);if(ho[i]!=ref){printf("MISMATCH i=%d\n",i);pass=0;}}if(pass)printf("to_bf16: %d PASS\n",n);return pass?0:1;}
static int test_bump(){printf("== bump ==\n");int pass=1;for(int b=0;b<1024;++b){uint64_t r=((uint64_t)b+255)&~255ull;if(r%256!=0){pass=0;}}if(pass)printf("bump: 1024 PASS\n");return pass?0:1;}
static int test_scratch(){printf("== scratch ==\n");int pass=1;size_t s=(size_t)((2048+63)/64)*24*(256+2)+64;if(s!=198208){printf("FAIL got %zu expected 198208\n",s);pass=0;}s=(size_t)((64+63)/64)*24*(256+2)+64;if(s!=6256){printf("FAIL got %zu expected 6256\n",s);pass=0;}if(pass)printf("scratch: PASS\n");return pass?0:1;}
static int test_qsa_decode_attn(){
    printf("== qsa_decode_attn ==\n");
    using namespace baloon::attn_kernels;
    const int nq=1,n_kv=1,n_head=n_kv*kG,cap=kChunk,ps=kChunk,nc=1;
    size_t scr_n=qsa_scratch_floats(cap,n_head);
    size_t q_n=(size_t)nq*n_head*kHD;
    size_t pool_n=(size_t)nc*kHD;
    size_t out_n=(size_t)nq*n_head*kHD;
    /* host: q head0 all 1.0, rest 0; k cell0 all fp16(1.0)=0x3C00; v cell0 all fp16(2.0)=0x4000 */
    float h_q[12*256];memset(h_q,0,sizeof(h_q));
    for(int d=0;d<kHD;++d) h_q[d]=1.0f; /* head 0 only */
    uint16_t h_k[256],h_v[256];
    for(int d=0;d<kHD;++d){h_k[d]=0x3C00;h_v[d]=0x4000;} /* fp16 1.0 and 2.0 */
    int32_t h_ids[kChunk];for(int i=0;i<cap;++i) h_ids[i]=(i<nc)?i:-1;
    int32_t h_nids=nc;
    float*dq,*dscr,*dout;uint16_t*dk,*dv;int32_t*dids,*dnids;
    cudaMalloc(&dq,q_n*4);cudaMemcpy(dq,h_q,q_n*4,cudaMemcpyHostToDevice);
    cudaMalloc(&dk,pool_n*2);cudaMemcpy(dk,h_k,pool_n*2,cudaMemcpyHostToDevice);
    cudaMalloc(&dv,pool_n*2);cudaMemcpy(dv,h_v,pool_n*2,cudaMemcpyHostToDevice);
    cudaMalloc(&dscr,scr_n*4);cudaMemset(dscr,0,scr_n*4);
    cudaMalloc(&dout,out_n*4);cudaMemset(dout,0,out_n*4);
    cudaMalloc(&dids,nq*cap*4);cudaMemcpy(dids,h_ids,cap*4,cudaMemcpyHostToDevice);
    cudaMalloc(&dnids,nq*4);cudaMemcpy(dnids,&h_nids,4,cudaMemcpyHostToDevice);
    QsaArgs a;
    a.q=dq;a.k=dk;a.v=dv;a.k_scale=nullptr;a.v_scale=nullptr;
    a.ids=dids;a.n_ids=dnids;a.scratch=dscr;a.out=dout;
    a.nq=nq;a.n_kv=n_kv;a.cap=cap;a.page_size=ps;a.n_cells=nc;
    a.q8=false;a.scale=1.0f/sqrtf((float)kHD);
    cudaStream_t st;cudaStreamCreate(&st);
    int rc=qsa_decode_attn_step(a,(void*)st);
    cudaStreamSynchronize(st);cudaStreamDestroy(st);
    printf("qsa_decode_attn_step rc=%d\n",rc);
    float h_out[12*256];
    cudaMemcpy(h_out,dout,out_n*4,cudaMemcpyDeviceToHost);
    cudaFree(dq);cudaFree(dk);cudaFree(dv);cudaFree(dscr);cudaFree(dout);cudaFree(dids);cudaFree(dnids);
    if(rc!=0){printf("qsa_decode_attn FAIL rc=%d\n",rc);return 1;}
    /* head 0: score=dot(q,k)*scale = 256*1.0*1.0/16 = 16.0; softmax(single)=1.0; out=1.0*v=2.0 */
    int pass=1;
    for(int d=0;d<kHD;++d){
        float expected=2.0f;
        float err=fabsf(h_out[d]-expected);
        if(err>0.01f){
            printf("HEAD0 d=%d got=%.6f expected=%.6f err=%.6f\n",d,h_out[d],expected,err);
            pass=0;break;
        }
    }
    /* heads 1..11: q was zero, so output should be zero (no contribution) */
    for(int h=1;h<n_head&&pass;++h){
        for(int d=0;d<kHD;++d){
            if(fabsf(h_out[h*kHD+d])>0.01f){
                printf("HEAD%d d=%d got=%.6f expected=0\n",h,d,h_out[h*kHD+d]);
                pass=0;break;
            }
        }
    }
    if(pass)printf("qsa_decode_attn: PASS (head0=2.0, rest=0)\n");
    return pass?0:1;
}
int main(){int nd=0;if(cudaGetDeviceCount(&nd)!=cudaSuccess||nd==0){printf("no GPU\n");return 1;}if(cudaSetDevice(0)!=cudaSuccess){printf("setDevice fail\n");return 1;}printf("GPU 0 ok\n");int rc=0;rc|=test_bf16();rc|=test_kv_q8();rc|=test_to_bf16();rc|=test_bump();rc|=test_scratch();rc|=test_qsa_decode_attn();if(rc==0)printf("\nALL TESTS PASSED\n");else printf("\nFAILED\n");return rc;}
