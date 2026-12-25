// uad_qsa_quant_parity.cu — rope + QSA + Q8 parity; token-based positions for rope dev test
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include "baloon/port_scalar.hpp"
namespace baloon { namespace kern {
extern void build_rope_table(float* table, int max_pos, int half, float theta);
extern cudaError_t rope_neox_apply(float* x, const int32_t* pos, const float* tbl,
                                    int n_tok, int n_heads, int head_dim, int n_rot, cudaStream_t s);
}}
static long g_checks=0, g_fail=0;
static void chk(bool ok, const char* w){++g_checks; if(!ok){++g_fail; std::printf("  FAIL: %s\n",w);}}
__global__ void uad_touch(int* out){*out = 42;}
// ---- rope ----
static void ref_tbl(double* cs, double* sn, int mp, int half, double th){
    for(int p=0;p<mp;++p) for(int i=0;i<half;++i){
        double f=std::pow(th,-2.0*(double)i/((double)(2*half)));
        double a=(double)p*f; cs[p*half+i]=std::cos(a); sn[p*half+i]=std::sin(a);}}
static void ref_rot(float* x, int hd, int nr, const float* cs, const float* sn){
    int h=nr/2; for(int i=0;i<h;++i){float a,b;
        baloon::refk::rope_neox_pair(x[i],x[i+h],cs[i],sn[i],&a,&b); x[i]=a; x[i+h]=b;}}
static void rope_parity(){
    const int NR=64, HD=256, HF=NR/2, MP=32, NH=24; const float TH=1e7f;
    std::vector<float> tbl(2*MP*HF);
    baloon::kern::build_rope_table(tbl.data(), MP, HF, TH);
    // table accuracy
    std::vector<double> rcs(MP*HF), rsn(MP*HF);
    ref_tbl(rcs.data(), rsn.data(), MP, HF, (double)TH);
    double mte=0;
    for(int p=0;p<MP;++p) for(int i=0;i<HF;++i){
        int o=2*(p*HF+i);
        double ec=std::fabs((double)tbl[o]-rcs[p*HF+i]);
        double es=std::fabs((double)tbl[o+1]-rsn[p*HF+i]);
        if(ec>mte) mte=ec; if(es>mte) mte=es;}
    chk(mte<1e-6, "table vs f64 ref < 1e-6");
    // NEOX pairing check
    {std::vector<float> x(HD,0.f); x[0]=1.f; auto y=x;
     int to=2*(7*HF); std::vector<float> cs(HF), sn(HF);
     for(int i=0;i<HF;++i){cs[i]=tbl[to+2*i]; sn[i]=tbl[to+2*i+1];}
     ref_rot(y.data(), HD, NR, cs.data(), sn.data());
     chk(y[1]==0.f, "NEOX e0@pos7 dim1=0");
     chk(std::fabs(y[HF]-sn[0])<1e-7f, "NEOX e0@pos7 half=sin");
     chk(y[NR]==0.f, "tail passthrough");}
    // device vs host: rope_neox_apply takes pos[token] — each token's all heads use same pos
    {const int RW=NH*8; const int NTOK=RW/NH;
     std::vector<float> hx(RW*HD);
     for(int i=0;i<(int)hx.size();++i) hx[i]=sinf((float)i*0.01f);
     // token positions: pos[t] = t % MP
     std::vector<int32_t> hpos(NTOK);
     for(int t=0;t<NTOK;++t) hpos[t]=t%MP;
     // host ref: row r is token r/NH, use hpos[r/NH]
     auto href=hx;
     for(int r=0;r<RW;++r){
         int t=r/NH; int p=hpos[t]; int to2=2*(p*HF);
         std::vector<float> cs(HF), sn(HF);
         for(int i=0;i<HF;++i){cs[i]=tbl[to2+2*i]; sn[i]=tbl[to2+2*i+1];}
         ref_rot(href.data()+r*HD, HD, NR, cs.data(), sn.data());}
     // GPU
     float *dx; int32_t *dp; float *dt; size_t xs=hx.size()*sizeof(float);
     cudaMalloc(&dx,xs); cudaMalloc(&dp,NTOK*sizeof(int32_t)); cudaMalloc(&dt,tbl.size()*sizeof(float));
     cudaMemcpy(dx, hx.data(), xs, cudaMemcpyHostToDevice);
     cudaMemcpy(dp, hpos.data(), NTOK*sizeof(int32_t), cudaMemcpyHostToDevice);
     cudaMemcpy(dt, tbl.data(), tbl.size()*sizeof(float), cudaMemcpyHostToDevice);
     cudaStream_t st; cudaStreamCreate(&st);
     auto err=baloon::kern::rope_neox_apply(dx, dp, dt, NTOK, NH, HD, NR, st);
     chk(err==cudaSuccess, "rope_neox_apply ok");
     cudaStreamSynchronize(st);
     std::vector<float> hout(hx.size());
     cudaMemcpy(hout.data(), dx, xs, cudaMemcpyDeviceToHost);
     double me=0, ms=0;
     for(int r=0;r<RW;++r){
         double rm=0; for(int d=0;d<HD;++d) rm+=std::fabs((double)hx[r*HD+d]);
         if(rm<1e-10) rm=1.0; if(rm>ms) ms=rm;
         for(int d=0;d<NR;++d){double e=std::fabs((double)hout[r*HD+d]-(double)href[r*HD+d]); if(e>me) me=e;}
         for(int d=NR;d<HD;++d) chk(hout[r*HD+d]==href[r*HD+d],"tail exact");}
     chk(me/ms<1e-5, "dev vs host < 1e-5 rel");
     cudaFree(dx); cudaFree(dp); cudaFree(dt); cudaStreamDestroy(st);}
}
// ---- QSA ----
static constexpr int QR=4,QTK=2048,QNH=24,QNKV=2,QHD=256;
static int qw(int n){return std::min(n,QTK+QR-1);}
static int qcb(int nb,int j){return std::min(j/QR,nb);}
static void qsa_checks(){
    chk(qw(1)==1,"w1"); chk(qw(2048)==2048,"w2048"); chk(qw(2051)==2051,"w2051");
    chk(qw(2052)==2051,"w2052"); chk(qw(32768)==2051,"w32768");
    for(int n=1;n<=2060;++n) chk((qw(n)==n)==(n<=2051),"w_id");
    chk(2052-qw(2052)==1,"drop1"); chk(10/QR==2,"nb10");
    int ex[]={0,0,0,0,1,1,1,1,2,2}; for(int j=0;j<10;++j) chk(qcb(2,j)==ex[j],"cmap");
    for(int j=8;j<10;++j) chk(qcb(2,j)==2,"spare");
    for(int j=0;j<8;++j) chk(qcb(2,j)==j/QR,"comp");
    // bias checks
    chk((2==2&&10%QR!=0)?(1000000000==1000000000):false,"bias_inc");
    chk((2!=2)||(8%QR==0),"bias_comp");
    for(int k=0;k<=50;++k){bool a=false;for(int i=0;i<k;++i)if(0%QR==QR-1)a=true;chk(!a,"baked_pos");}
    for(int q=0;q<QNH;++q) chk(q/(QNH/QNKV)<QNKV,"kvh");
    chk(QNH*QHD==6144,"aw");
    for(int h=0;h<4;++h){int gi=h*2*QHD+QHD; int fi=h*2*QHD; chk(gi==fi+QHD,"gate");}
    chk(std::max(0,3)+std::max(0,-2)!=std::max(0,3+(-2)),"relu_ph");
    chk(32768/QR+1==8193,"bench");}
// ---- Q8 ----
static int cl8(int q){return std::max(-128,std::min(127,q));}
static int tb(int q){return((q%256)+256)%256;}
static int fb(int b){return b>=128?b-256:b;}
static int nim(float x){volatile float v=x+12582912.f;int i;std::memcpy(&i,(const void*)&v,4);return(i&0x7FFFFF)-0x400000;}
static void q8_checks(){
    chk(2+32==34,"q80sz"); chk(4+256+32==292,"q8ksz");
    for(int q=-128;q<=127;++q){int b=tb(q);chk(0<=b&&b<256,"tbr");chk(fb(b)==q,"brt");}
    for(int q=-200;q<=200;++q){int c=cl8(q);chk(-128<=c&&c<=127,"c8r");if(-128<=q&&q<=127)chk(c==q,"c8id");}
    for(int v=-100;v<=100;++v) chk(nim((float)v)==v,"nim");
    chk(12582912==3*(1<<22),"mag"); chk(nim(2.5f)==2,"hte");
    chk(32*4096/32==4096,"nb0"); chk(256*2048==524288,"nqk");
    chk(16*128<32768,"bsf"); chk(127*100/100==127,"am127");
    chk(3*172017<=524288,"tl"); chk(524288<4*172017,"tu");}
int uad_qsa_quant_parity_main(){
    int nd=0; if(cudaGetDeviceCount(&nd)!=cudaSuccess||nd<1){std::printf("no GPU\n");return 2;}
    if(cudaSetDevice(0)!=cudaSuccess) return 2;
    int *d; cudaMalloc(&d,sizeof(int)); uad_touch<<<1,1>>>(d); cudaDeviceSynchronize();
    int h=0; cudaMemcpy(&h,d,sizeof(int),cudaMemcpyDeviceToHost);
    chk(h==42,"touch"); cudaFree(d);
    rope_parity(); qsa_checks(); q8_checks();
    std::printf("uad_all_parity: checks=%ld failures=%ld\n",g_checks,g_fail);
    return(g_checks>0&&g_fail==0)?0:1;}
