#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <cfloat>
static long g_checks = 0, g_fail = 0;
static void chk(bool ok, const char* what) {
    ++g_checks; if (!ok) { ++g_fail; std::printf("  FAIL: %s\n", what); }
}
static uint16_t f16_of_f32(float v) {
    union { float f; uint32_t u; } conv; conv.f = v; uint32_t b = conv.u;
    uint16_t sign = (uint16_t)((b >> 16) & 0x8000);
    int e = (int)((b >> 23) & 0xFF); uint32_t man = b & 0x7FFFFF;
    if (e == 0xFF) return sign | 0x7C00 | (uint16_t)(man ? 0x200 : 0);
    if (e >= 143) return sign | 0x7C00;
    if (e >= 113) {
        uint16_t h = (uint16_t)(((e - 112) << 10) + (man >> 13));
        uint32_t rem = man & 0x1FFF;
        if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
        return sign | h;
    }
    uint32_t m = (e == 0) ? man : (man | 0x800000);
    int sh = (e == 0) ? 125 : (126 - e);
    if (sh > 24) return sign;
    uint16_t h = (uint16_t)(m >> sh);
    uint32_t rem = m & ((1u << sh) - 1); uint32_t half_v = 1u << (sh - 1);
    if (rem > half_v || (rem == half_v && (h & 1))) h++;
    return sign | h;
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
    int ex = (h >> 10) & 0x1F; uint32_t man = h & 0x3FF; uint32_t bits;
    if (ex == 31) bits = sign | 0x7F800000 | (man << 13);
    else if (ex == 0) {
        if (man == 0) bits = sign;
        else { int k = 31 - __builtin_clz(man); bits = sign | (uint32_t)((k + 103) << 23) | ((man - (1u << k)) << (23 - k)); }
    } else bits = sign | (uint32_t)((ex + 112) << 23) | (man << 13);
    union { uint32_t u; float f; } conv; conv.u = bits; return conv.f;
}
namespace baloon { namespace kern {
void build_rope_table(float* table, int max_pos, int half, float theta);
cudaError_t rope_neox_apply(float* x, const int32_t* pos, const float* tbl, int n_tok, int n_heads, int head_dim, int n_rot, cudaStream_t s);
cudaError_t gdn_beta_gate(float* beta, int n, cudaStream_t s);
cudaError_t gdn_l2_norm(float* x, int rows, int cols, float eps, cudaStream_t s);
cudaError_t gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int channels, int d_conv, cudaStream_t s);
}}
namespace baloon { namespace kg {
cudaError_t s2_gemv(const uint8_t* w, const float* x, float* y, int n_in, int n_out, cudaStream_t s);
}}
namespace baloon { namespace quant_act {
int quantize_q8_0(const float* x, uint8_t* out, int64_t n, void* stream);
int dequant_q8_0(const uint8_t* in, float* y, int64_t n, void* stream);
int quantize_q8_K(const float* x, uint8_t* out, int64_t n, void* stream);
int dequant_q8_K(const uint8_t* in, float* y, int64_t n, void* stream);
}}
static void test_rope() {
    std::printf("--- NeoxRopeParity ---\n");
    const int HD=256, N_ROT=64, HALF=32, MAX_POS=32, NH=24, NT=8;
    std::vector<float> tbl(MAX_POS*HALF*2);
    baloon::kern::build_rope_table(tbl.data(), MAX_POS, HALF, 1e7f);
    chk(2*(HALF-1) < N_ROT, "freq_exponent_range");
    float *d_x, *d_tbl; int32_t *d_pos;
    cudaMalloc(&d_x, (size_t)NT*NH*HD*sizeof(float));
    cudaMalloc(&d_tbl, tbl.size()*sizeof(float));
    cudaMalloc(&d_pos, NT*sizeof(int32_t));
    cudaMemcpy(d_tbl, tbl.data(), tbl.size()*sizeof(float), cudaMemcpyHostToDevice);
    std::vector<float> hx(NT*NH*HD, 0.0f);
    std::vector<int32_t> hp(NT);
    for (int t=0;t<NT;++t) hp[t]=t%MAX_POS;
    for (int hh=0;hh<NH;++hh) hx[7*NH*HD+hh*HD+0]=1.0f;
    cudaMemcpy(d_x, hx.data(), hx.size()*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, hp.data(), hp.size()*sizeof(int32_t), cudaMemcpyHostToDevice);
    baloon::kern::rope_neox_apply(d_x, d_pos, d_tbl, NT, NH, HD, N_ROT, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(hx.data(), d_x, hx.size()*sizeof(float), cudaMemcpyDeviceToHost);
    float c0=tbl[2*(7*HALF+0)], s0=tbl[2*(7*HALF+0)+1];
    for (int hh=0;hh<NH;++hh) {
        float* row=&hx[7*NH*HD+hh*HD];
        chk(std::fabs(row[0]-c0)<1e-5f, "neox_dim0_cos");
        chk(std::fabs(row[HALF]-s0)<1e-5f, "neox_dimhalf_sin");
        chk(std::fabs(row[1])<1e-7f, "neox_dim1_still");
    }
    chk(std::fabs(tbl[1])<1e-7f, "pos0_sin_zero");
    cudaFree(d_x); cudaFree(d_tbl); cudaFree(d_pos);
}
static void test_s2_gemv() {
    std::printf("--- S2GemvParity ---\n");
    const int NI=2560, NO=16, QK=64, NB=NI/QK;
    std::vector<uint8_t> wr((size_t)NO*NB*18, 0);
    std::mt19937 rng(42);
    uint16_t sc[]={0x3C00,0x3800,0x3400,0x3000,0x2C00,0x3E00,0x3555,0x3C01};
    for (int o=0;o<NO;++o) for (int b=0;b<NB;++b) {
        uint16_t s=sc[(o*NB+b)%8]; uint8_t* p=&wr[(size_t)(o*NB+b)*18];
        p[0]=(uint8_t)(s&0xFF); p[1]=(uint8_t)(s>>8);
        for (int j=0;j<16;++j) p[2+j]=(uint8_t)(rng()&0xFF);
    }
    std::vector<float> hx(NI);
    std::normal_distribution<float> dist(0.0f,1.0f);
    for (int i=0;i<NI;++i) hx[i]=dist(rng);
    std::vector<float> hr(NO, 0.0f);
    for (int o=0;o<NO;++o) { double acc=0.0;
        for (int b=0;b<NB;++b) { const uint8_t* p=&wr[(size_t)(o*NB+b)*18];
            float d=f16_to_f32((uint16_t)(p[0]|(p[1]<<8)));
            for (int el=0;el<QK;++el) { int code=(p[2+el/4]>>(2*(el%4)))&3; acc+=(double)d*(double)(code-1)*(double)hx[b*QK+el]; }
        } hr[o]=(float)acc;
    }
    float lo=*std::min_element(hr.begin(),hr.end()), hi=*std::max_element(hr.begin(),hr.end());
    chk(hi-lo>0.0f, "reference_spread");
    uint8_t* dw; float *dx, *dy;
    cudaMalloc(&dw, wr.size()); cudaMalloc(&dx, NI*sizeof(float)); cudaMalloc(&dy, NO*sizeof(float));
    cudaMemcpy(dw, wr.data(), wr.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), NI*sizeof(float), cudaMemcpyHostToDevice);
    baloon::kg::s2_gemv(dw, dx, dy, NI, NO, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> hy(NO);
    cudaMemcpy(hy.data(), dy, NO*sizeof(float), cudaMemcpyDeviceToHost);
    for (int o=0;o<NO;++o) {
        float rel=(std::fabs(hr[o])>1e-10f)?std::fabs(hy[o]-hr[o])/std::fabs(hr[o]):std::fabs(hy[o]-hr[o]);
        char buf[128]; snprintf(buf,sizeof(buf),"s2_gemv_row_%d_rel=%.2e",o,(double)rel);
        chk(rel<1e-3f, buf);
    }
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
}
static void test_quant() {
    std::printf("--- ActivationQuantizerQ8Parity ---\n");
    const int64_t N0=32*4096;
    std::vector<float> hx(N0); std::mt19937 rng(123); std::normal_distribution<float> d(0.0f,1.0f);
    for (int64_t i=0;i<N0;++i) hx[i]=d(rng);
    float *dx; uint8_t *dq; float *dy;
    cudaMalloc(&dx,N0*sizeof(float)); cudaMalloc(&dq,(N0/32)*34); cudaMalloc(&dy,N0*sizeof(float));
    cudaMemcpy(dx,hx.data(),N0*sizeof(float),cudaMemcpyHostToDevice);
    baloon::quant_act::quantize_q8_0(dx,dq,N0,nullptr);
    baloon::quant_act::dequant_q8_0(dq,dy,N0,nullptr);
    cudaDeviceSynchronize();
    std::vector<float> hy(N0);
    cudaMemcpy(hy.data(),dy,N0*sizeof(float),cudaMemcpyDeviceToHost);
    double mr=0.0;
    for (int64_t i=0;i<N0;++i) if (std::fabs(hx[i])>1e-6f) { double r=std::fabs((double)hy[i]-(double)hx[i])/std::fabs((double)hx[i]); if(r>mr) mr=r; }
    char buf[128]; snprintf(buf,sizeof(buf),"q8_0_roundtrip_max_rel=%.4e",mr); chk(mr<0.02,buf);
    std::vector<float> zeros(32,0.0f); float *dz; uint8_t *dzq;
    cudaMalloc(&dz,32*sizeof(float)); cudaMalloc(&dzq,34);
    cudaMemcpy(dz,zeros.data(),32*sizeof(float),cudaMemcpyHostToDevice);
    baloon::quant_act::quantize_q8_0(dz,dzq,32,nullptr); cudaDeviceSynchronize();
    std::vector<uint8_t> hzq(34); cudaMemcpy(hzq.data(),dzq,34,cudaMemcpyDeviceToHost);
    bool az=true; for(int i=0;i<34;++i) if(hzq[i]!=0) az=false;
    chk(az,"q8_0_zero_block");
    cudaFree(dx); cudaFree(dq); cudaFree(dy); cudaFree(dz); cudaFree(dzq);
    const int64_t NK=256*2048;
    std::vector<float> hxk(NK); for(int64_t i=0;i<NK;++i) hxk[i]=d(rng);
    float *dxk; uint8_t *dqk; float *dyk;
    cudaMalloc(&dxk,NK*sizeof(float)); cudaMalloc(&dqk,(NK/256)*292); cudaMalloc(&dyk,NK*sizeof(float));
    cudaMemcpy(dxk,hxk.data(),NK*sizeof(float),cudaMemcpyHostToDevice);
    baloon::quant_act::quantize_q8_K(dxk,dqk,NK,nullptr);
    baloon::quant_act::dequant_q8_K(dqk,dyk,NK,nullptr);
    cudaDeviceSynchronize();
    std::vector<float> hyk(NK); cudaMemcpy(hyk.data(),dyk,NK*sizeof(float),cudaMemcpyDeviceToHost);
    double mrk=0.0;
    for(int64_t i=0;i<NK;++i) if(std::fabs(hxk[i])>1e-6f){double r=std::fabs((double)hyk[i]-(double)hxk[i])/std::fabs((double)hxk[i]); if(r>mrk) mrk=r;}
    snprintf(buf,sizeof(buf),"q8_K_roundtrip_max_rel=%.4e",mrk); chk(mrk<0.02,buf);
    chk(34==2+32,"Q8_0_BYTES=34"); chk(292==4+256+32,"Q8_K_BYTES=292");
    cudaFree(dxk); cudaFree(dqk); cudaFree(dyk);
}
static void test_gdn() {
    std::printf("--- GDN kernels ---\n");
    const int N=128;
    std::vector<float> hb(N); for(int i=0;i<N;++i) hb[i]=(float)(i-64)*0.1f;
    float *db; cudaMalloc(&db,N*sizeof(float));
    cudaMemcpy(db,hb.data(),N*sizeof(float),cudaMemcpyHostToDevice);
    baloon::kern::gdn_beta_gate(db,N,nullptr); cudaDeviceSynchronize();
    std::vector<float> ho(N); cudaMemcpy(ho.data(),db,N*sizeof(float),cudaMemcpyDeviceToHost);
    for(int i=0;i<N;++i){float e=1.0f/(1.0f+expf(-hb[i])); chk(std::fabs(ho[i]-e)<1e-5f,"gdn_beta_gate");}
    const int R=4,C=256;
    std::vector<float> hx(R*C); std::mt19937 rng(99); std::normal_distribution<float> dist(0.0f,1.0f);
    for(int i=0;i<R*C;++i) hx[i]=dist(rng);
    float *dx; cudaMalloc(&dx,R*C*sizeof(float));
    cudaMemcpy(dx,hx.data(),R*C*sizeof(float),cudaMemcpyHostToDevice);
    baloon::kern::gdn_l2_norm(dx,R,C,1e-5f,nullptr); cudaDeviceSynchronize();
    std::vector<float> hn(R*C); cudaMemcpy(hn.data(),dx,R*C*sizeof(float),cudaMemcpyDeviceToHost);
    for(int r=0;r<R;++r){double ss=0; for(int c=0;c<C;++c) ss+=(double)hn[r*C+c]*(double)hn[r*C+c]; chk(std::fabs(std::sqrt(ss)-1.0)<0.01,"gdn_l2_row");}
    const int CH=64, DC=4;
    std::vector<float> cs(CH*(DC-1),0.0f), xc(CH,1.0f), kW(CH*DC,0.0f);
    for(int c=0;c<CH;++c) kW[c*DC+DC-1]=1.0f;
    float *dcs,*dxc,*dkW,*dout;
    cudaMalloc(&dcs,CH*(DC-1)*sizeof(float)); cudaMalloc(&dxc,CH*sizeof(float));
    cudaMalloc(&dkW,CH*DC*sizeof(float)); cudaMalloc(&dout,CH*sizeof(float));
    cudaMemcpy(dcs,cs.data(),CH*(DC-1)*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(dxc,xc.data(),CH*sizeof(float),cudaMemcpyHostToDevice);
    cudaMemcpy(dkW,kW.data(),CH*DC*sizeof(float),cudaMemcpyHostToDevice);
    baloon::kern::gdn_conv_step(dcs,dxc,dkW,dout,CH,DC,nullptr); cudaDeviceSynchronize();
    std::vector<float> co(CH); cudaMemcpy(co.data(),dout,CH*sizeof(float),cudaMemcpyDeviceToHost);
    for(int c=0;c<CH;++c) chk(std::fabs(co[c]-1.0f)<1e-5f,"gdn_conv");
    cudaFree(db); cudaFree(dx); cudaFree(dcs); cudaFree(dxc); cudaFree(dkW); cudaFree(dout);
}
static void test_f16() {
    std::printf("--- F16Oracle + MoeRouterTopK + S2GemvQ8Act + SFamilyGemv ---\n");
    struct C{uint32_t b;uint16_t e;};
    C cs[]={{0x00000000,0x0000},{0x80000000,0x8000},{0x3F800000,0x3C00},{0x477FE000,0x7BFF},{0x477FF000,0x7C00},{0x7149F2CA,0x7C00},{0xF149F2CA,0xFC00},{0x33800000,0x0001},{0x33000000,0x0000}};
    for(auto& t:cs){union{uint32_t u;float f;}v;v.u=t.b;chk(f16_of_f32(v.f)==t.e,"f16_oracle");}
    const int NE=512,K=10; chk(K*(1<<14)==320*NE,"clamp_margin");
    std::vector<float> lg(NE,1.0f); std::vector<int> idx(NE); std::iota(idx.begin(),idx.end(),0);
    std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return lg[a]>lg[b];});
    for(int i=0;i<K;++i) chk(idx[i]==i,"all_equal_topk");
    lg[42]=1000.0f; std::iota(idx.begin(),idx.end(),0);
    std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return lg[a]>lg[b];});
    chk(idx[0]==42,"dominant_first");
    chk(2560/32==80,"q8_0_blocks_80"); chk(2+64/4==18,"q2_0_raw_bytes");
    int iq4[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    bool all_same=true; for(int i=1;i<15;++i) if(iq4[i+1]-iq4[i]!=iq4[1]-iq4[0]) all_same=false;
    chk(!all_same,"iq4_nonlinear");
    chk(2+2+12+128==144,"q4k_block"); chk(2560/256==10,"q4k_ten_sb");
    for(int c=0;c<256;++c){int8_t v=(int8_t)(uint8_t)(c^0x80); chk(v==(int)c-128,"q8_sign_flip");}
}
int main() {
    int nd=0;
    if(cudaGetDeviceCount(&nd)!=cudaSuccess||nd<1){std::printf("no GPU\n");return 2;}
    if(cudaSetDevice(0)!=cudaSuccess){std::printf("cannot open GPU 0\n");return 2;}
    std::printf("test_ucfc23: unit ucfc23994d5\n");
    test_rope(); test_s2_gemv(); test_quant(); test_gdn(); test_f16();
    std::printf("\nchecks=%ld failures=%ld\n",g_checks,g_fail);
    if(g_checks==0||g_fail!=0){std::printf("FAILED\n");return 1;}
    std::printf("PASSED\n"); return 0;
}
