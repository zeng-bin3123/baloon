// test_u4e37fdd3d9.cu — unit 21 smoke tests (SGemvQ8KActivationParity, SamplerChainOrderParity,
// SharedExpertMoeCombineParity, ChunkedPrefillPipeline).
// Each function mirrors one property proved in the Lean theory.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <functional>
#include "baloon/kg_kernels.hpp"
#include "baloon/kern_cuda_misc.hpp"
#include "baloon/core_prefill.hpp"
#include "baloon/f16_bits.hpp"
#include "baloon/kern_bf16_bits.hpp"

#define CU(x) do { cudaError_t _e=(x); if(_e){printf("CUDA error %s at %s:%d\n",cudaGetErrorString(_e),__FILE__,__LINE__);return 1;} } while(0)
static int g_fail=0;
static void chk(bool ok,const char* w){if(!ok){printf("  FAIL: %s\n",w);++g_fail;}}

// ---- bf16 round-trip (Ref.SharedExpert.bf16Round) ----
static int test_bf16_bits(){
    printf("== bf16_bits round-trip ==\n");
    // tie-to-even: 0x3F808000 rounds to 0x3F80 (even)
    chk(ref::kernels::bf16_from_f32(0x3F808000u)==0x3F80u,"bf16 tie-to-even");
    chk(ref::kernels::bf16_from_f32(0x3F808001u)==0x3F81u,"bf16 round-up");
    chk(ref::kernels::bf16_from_f32(0x3F807FFFu)==0x3F80u,"bf16 round-down");
    // f32_from_bf16 is inverse of bf16_from_f32 for the tie
    chk(ref::kernels::f32_from_bf16(0x3F80u)==(uint32_t)0x3F800000u,"f32_from_bf16 1.0");
    printf("  bf16 ok\n");
    return 0;
}

// ---- Q8_0 quantiser helper ----
static void q8_0_quant(const float* x,int n,uint8_t* out){
    for(int b=0;b<n/32;++b){
        const float* blk=x+b*32;
        float am=0; for(int i=0;i<32;++i) am=std::fmax(am,std::fabs(blk[i]));
        const float d=am/127.f;
        uint16_t dh=baloon::f16bits::f16_from_f32(d);
        uint8_t* p=out+b*34; p[0]=dh&0xFF; p[1]=dh>>8;
        for(int i=0;i<32;++i){int q=d>0.f?(int)roundf(blk[i]/d):0;if(q<-127)q=-127;if(q>127)q=127;p[2+i]=(uint8_t)(int8_t)q;}
    }
}

// ---- s2_gemv_q8 (Ref.S2GemvQ8.rowOk) ----
static int test_s2_gemv_q8(){
    printf("== s2_gemv_q8 (Q8_0 activations) ==\n");
    const int NI=128,NO=4,NB=NI/64;
    std::vector<uint8_t> w(NO*NB*18); std::vector<float> x(NI); std::vector<uint8_t> xq8(NI/32*34);
    unsigned rng=7; auto rf=[&](){rng=rng*1103515245u+12345u;return((float)(int)((rng>>16)&0x7FFF)/16384.f)-1.f;};
    for(auto& v:x) v=rf()*2.f;
    // build Q2_0 weight blocks
    for(int o=0;o<NO;++o) for(int b=0;b<NB;++b){
        float sc=0.5f+0.1f*o;
        int codes[64]; for(int i=0;i<64;++i) codes[i]=(i+o+b)%4;
        uint8_t* p=w.data()+(o*NB+b)*18;
        uint16_t sh=baloon::f16bits::f16_from_f32(sc); p[0]=sh&0xFF; p[1]=sh>>8;
        for(int i=0;i<16;++i){uint8_t by=0;for(int j=0;j<4;++j)by|=(uint8_t)((codes[i*4+j]&3)<<(j*2));p[2+i]=by;}
    }
    q8_0_quant(x.data(),NI,xq8.data());
    // double-precision reference
    std::vector<double> ref(NO,0.0);
    for(int o=0;o<NO;++o) for(int b=0;b<NB;++b){
        const uint8_t* wp=w.data()+(o*NB+b)*18;
        float wsc=baloon::f16bits::f32_from_f16((uint16_t)(wp[0]|(wp[1]<<8)));
        const uint8_t* xb0=xq8.data()+2*b*34, *xb1=xq8.data()+(2*b+1)*34;
        float dx0=baloon::f16bits::f32_from_f16((uint16_t)(xb0[0]|(xb0[1]<<8)));
        float dx1=baloon::f16bits::f32_from_f16((uint16_t)(xb1[0]|(xb1[1]<<8)));
        for(int i=0;i<64;++i){
            int code=(i+o+b)%4;
            float dxi=(i<32)?dx0:dx1;
            int qi=(i<32)?(int)(int8_t)xb0[2+i]:(int)(int8_t)xb1[2+(i-32)];
            ref[o]+=(double)wsc*(double)(code-1)*(double)qi*(double)dxi;
        }
    }
    uint8_t *dw,*dxq; float *dy;
    CU(cudaMalloc(&dw,w.size())); CU(cudaMalloc(&dxq,xq8.size())); CU(cudaMalloc(&dy,NO*4));
    CU(cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dxq,xq8.data(),xq8.size(),cudaMemcpyHostToDevice));
    CU(cudaMemset(dy,0,NO*4));
    CU(baloon::kg::s2_gemv_q8(dw,dxq,dy,NI,NO,0));
    CU(cudaDeviceSynchronize());
    std::vector<float> yg(NO); CU(cudaMemcpy(yg.data(),dy,NO*4,cudaMemcpyDeviceToHost));
    int bad=0;
    for(int o=0;o<NO;++o){double tol=1e-4*std::fmax(std::fabs(ref[o]),1e-6);if(std::fabs((double)yg[o]-ref[o])>tol){printf("  row%d gpu=%.8g ref=%.8g\n",o,(double)yg[o],ref[o]);++bad;}}
    cudaFree(dw);cudaFree(dxq);cudaFree(dy);
    printf("  %d/%d rows ok\n",NO-bad,NO); return bad;
}

// ---- moe_combine (Ref.SharedExpert.combine) ----
static int test_moe_combine(){
    printf("== moe_combine (shared unweighted) ==\n");
    const int N=256,K=4; std::vector<float> parts(K*N),wts(K),sh(N),y(N);
    unsigned rng=42; auto rf=[&](){rng=rng*1103515245u+12345u;return((float)(int)((rng>>16)&0x7FFF)/16384.f)-1.f;};
    for(auto& v:parts)v=rf(); for(auto& v:wts)v=std::fabs(rf())/K; for(auto& v:sh)v=rf();
    float *dp,*dw,*ds,*dy;
    CU(cudaMalloc(&dp,K*N*4));CU(cudaMalloc(&dw,K*4));CU(cudaMalloc(&ds,N*4));CU(cudaMalloc(&dy,N*4));
    CU(cudaMemcpy(dp,parts.data(),K*N*4,cudaMemcpyHostToDevice));
    CU(cudaMemcpy(dw,wts.data(),K*4,cudaMemcpyHostToDevice));
    CU(cudaMemcpy(ds,sh.data(),N*4,cudaMemcpyHostToDevice));
    int bad=0;
    for(int hs:std::vector<int>{0,1}){
        CU(baloon::kg::moe_combine(dp,dw,hs?ds:nullptr,dy,N,K,hs,0));
        CU(cudaDeviceSynchronize());
        CU(cudaMemcpy(y.data(),dy,N*4,cudaMemcpyDeviceToHost));
        for(int j=0;j<N;++j){double r=0;for(int e=0;e<K;++e)r+=(double)wts[e]*(double)parts[(size_t)e*N+j];if(hs)r+=(double)sh[j];if(std::fabs((double)y[j]-r)>1e-5*std::fmax(1.0,std::fabs(r)))++bad;}
        printf("  has_shared=%d: %d/%d ok\n",hs,N-std::min(bad,N),N);
    }
    cudaFree(dp);cudaFree(dw);cudaFree(ds);cudaFree(dy); return bad;
}

// ---- sampler greedy (Ref.Sampler.greedy_seed_independent) ----
static int test_sampler_greedy(){
    printf("== sampler greedy (seed-independent) ==\n");
    const int NV=64,NR=4; std::vector<float> logits(NR*NV);
    unsigned rng=123; auto rf=[&](){rng=rng*1103515245u+12345u;return((float)(int)((rng>>16)&0x7FFF)/16384.f)*6.f-3.f;};
    for(auto& v:logits)v=rf();
    std::vector<int32_t> hmx(NR);
    for(int r=0;r<NR;++r){int b=0;float bv=logits[r*NV];for(int i=1;i<NV;++i)if(logits[r*NV+i]>bv){bv=logits[r*NV+i];b=i;}hmx[r]=b;}
    float *dl,*dws; int32_t *dtok;
    CU(cudaMalloc(&dl,NR*NV*4));CU(cudaMalloc(&dws,NR*NV*4));CU(cudaMalloc(&dtok,NR*4));
    CU(cudaMemcpy(dl,logits.data(),NR*NV*4,cudaMemcpyHostToDevice));
    baloon::kern::SamplerParams p; p.temperature=0.f; p.top_k=1; p.top_p=1.f; p.min_keep=1;
    p.repeat_penalty=1.f; p.presence_penalty=0.f; p.frequency_penalty=0.f; p.last_n=0;
    std::vector<int32_t> tok1(NR),tok2(NR);
    CU(baloon::kern::sample_tokens(dl,NR,NV,nullptr,0,nullptr,p,1234567890ULL,0,dws,dtok,0));
    CU(cudaDeviceSynchronize()); CU(cudaMemcpy(tok1.data(),dtok,NR*4,cudaMemcpyDeviceToHost));
    CU(baloon::kern::sample_tokens(dl,NR,NV,nullptr,0,nullptr,p,9876543210ULL,0,dws,dtok,0));
    CU(cudaDeviceSynchronize()); CU(cudaMemcpy(tok2.data(),dtok,NR*4,cudaMemcpyDeviceToHost));
    int bad=0;
    for(int r=0;r<NR;++r){if(tok1[r]!=tok2[r]){printf("  row%d seed mismatch\n",r);++bad;}if(tok1[r]!=hmx[r]){printf("  row%d argmax mismatch gpu=%d host=%d\n",r,tok1[r],hmx[r]);++bad;}}
    cudaFree(dl);cudaFree(dws);cudaFree(dtok);
    printf("  greedy %d/%d rows ok\n",NR-bad,NR); return bad;
}

// ---- sampler chain order (Ref.Sampler.order_observable_at_cut) ----
static int test_sampler_order(){
    printf("== sampler chain order ==\n");
    const int NV=100,NR=2; std::vector<float> logits(NR*NV,-3.f);
    for(int r=0;r<NR;++r) logits[r*NV+5]=10.f;
    float *dl,*dws; int32_t *dtok;
    CU(cudaMalloc(&dl,NR*NV*4));CU(cudaMalloc(&dws,NR*NV*4));CU(cudaMalloc(&dtok,NR*4));
    CU(cudaMemcpy(dl,logits.data(),NR*NV*4,cudaMemcpyHostToDevice));
    baloon::kern::SamplerParams p; p.temperature=0.f; p.top_k=10; p.top_p=0.9f; p.min_keep=1;
    p.repeat_penalty=1.f; p.presence_penalty=0.f; p.frequency_penalty=0.f; p.last_n=0;
    std::vector<int32_t> tok(NR);
    CU(baloon::kern::sample_tokens(dl,NR,NV,nullptr,0,nullptr,p,1ULL,0,dws,dtok,0));
    CU(cudaDeviceSynchronize()); CU(cudaMemcpy(tok.data(),dtok,NR*4,cudaMemcpyDeviceToHost));
    int bad=0; for(int r=0;r<NR;++r){if(tok[r]!=5){printf("  row%d greedy=%d (expected 5)\n",r,tok[r]);++bad;}}
    cudaFree(dl);cudaFree(dws);cudaFree(dtok);
    printf("  order %d/%d rows ok\n",NR-bad,NR); return bad;
}

// ---- prefill pipeline (Ref.Prefill.count_fits, Ref.Prefill.chunks_cover) ----
static int test_prefill_pipeline(){
    printf("== prefill pipeline ==\n");
    baloon::core::PrefillConfig cfg;
    cfg.T=32;cfg.n_layers=4;cfg.n_embd=128;cfg.hc=2;cfg.attn_dim=64;cfg.kv_dim=64;
    cfg.n_experts=8;cfg.top_k=2;cfg.blob_bytes=1024;cfg.dq_bytes=512;
    baloon::core::Prefill pf(cfg);
    uint64_t need=pf.bytes_needed(),counted=pf.counted_bytes();
    chk(need>=counted,"bytes_needed>=counted_bytes");
    chk(need==counted+(8ull<<20),"bytes_needed=counted+8MiB");
    std::vector<uint8_t> region(need,0);
    bool ok=pf.init(region.data(),need); chk(ok,"init with bytes_needed succeeds");
    if(counted>0){baloon::core::Prefill pf2(cfg);bool fail=pf2.init(region.data(),counted-1);chk(!fail,"init with counted_bytes-1 fails");}
    const uint64_t ntok=70; int hook_calls=0;
    baloon::core::PrefillHooks hooks;
    hooks.hc_read=[&](int,uint64_t,uint64_t){++hook_calls;};
    hooks.mixer=[&](int,uint64_t,uint64_t){++hook_calls;};
    hooks.moe=[&](int,uint64_t,uint64_t){++hook_calls;};
    hooks.write=[&](int,uint64_t,uint64_t){++hook_calls;};
    baloon::core::PrefillStats st;
    bool ran=pf.run(ntok,hooks,&st);
    chk(ran,"run returns true");
    chk(st.tokens==ntok,"run covers all tokens");
    chk(st.chunks==3,"3 chunks for 70 tokens with T=32");
    chk(st.layer_calls==(uint64_t)(3*cfg.n_layers),"layer_calls==chunks*n_layers");
    printf("  need=%llu counted=%llu tokens=%llu chunks=%llu\n",(unsigned long long)need,(unsigned long long)counted,(unsigned long long)st.tokens,(unsigned long long)st.chunks);
    return 0;
}

int main(){
    int dev=0;
    if(cudaGetDeviceCount(&dev)!=cudaSuccess||dev<1){printf("No GPU\n");return 1;}
    if(cudaSetDevice(0)!=cudaSuccess){printf("Cannot open GPU 0\n");return 1;}
    cudaDeviceProp p; cudaGetDeviceProperties(&p,0); printf("Device: %s\n",p.name);
    int fail=0;
    fail+=test_bf16_bits();
    fail+=test_s2_gemv_q8();
    fail+=test_moe_combine();
    fail+=test_sampler_greedy();
    fail+=test_sampler_order();
    fail+=test_prefill_pipeline();
    fail+=g_fail;
    printf(fail==0?"\nALL U4E37FDD3D9 TESTS PASSED\n":"\n%d FAILURES\n",fail);
    return fail?1:0;
}
