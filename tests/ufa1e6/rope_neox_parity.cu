#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
namespace baloon { namespace kern {
void build_rope_table(float* table, int max_pos, int half, float theta);
cudaError_t rope_neox_apply(float* x, const int32_t* pos, const float* tbl,
                            int n_tok, int n_heads, int head_dim, int n_rot, cudaStream_t s);
}}
static const int N_ROT=64, HEAD_DIM=256, HALF=32, MAX_POS=32, N_HEADS=24, N_TOK=8;
static const float THETA=1e7f;
#define CK(c) do{cudaError_t e=(c);if(e){fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
static void host_neox(float*row,const float*tbl,int pos,int half){
  for(int i=0;i<half;++i){int o=2*(pos*half+i);float c=tbl[o],s=tbl[o+1],a=row[i],b=row[i+half];row[i]=a*c-b*s;row[i+half]=a*s+b*c;}
}
static bool test_table(const float*tbl){
  double mx=0;
  for(int p=0;p<MAX_POS;++p)for(int i=0;i<HALF;++i){
    double f=pow((double)THETA,-2.0*(double)i/(double)N_ROT),a=(double)p*f;
    int o=2*(p*HALF+i);double ec=fabs((double)tbl[o]-cos(a)),es=fabs((double)tbl[o+1]-sin(a));
    if(ec>mx)mx=ec;if(es>mx)mx=es;}
  printf("  table vs f64: max_err=%.3e\n",mx);
  if(mx>1e-5){fprintf(stderr,"FAIL table %.3e\n",mx);return false;}return true;
}
static bool test_rot(const float*ht,float*dt){
  const int R=HEAD_DIM,T=N_TOK*N_HEADS;size_t B=(size_t)T*R*4;
  float*hi=(float*)malloc(B);int32_t*hp=(int32_t*)malloc(N_TOK*4);
  for(int t=0;t<N_TOK;++t)hp[t]=t%MAX_POS;srand(42);
  for(size_t j=0;j<(size_t)T*R;++j)hi[j]=((float)rand()/(float)RAND_MAX)*2.f-1.f;
  float*hr=(float*)malloc(B);memcpy(hr,hi,B);
  for(int t=0;t<N_TOK;++t)for(int h=0;h<N_HEADS;++h)host_neox(hr+((size_t)t*N_HEADS+h)*R,ht,hp[t],HALF);
  float*dx;int32_t*dp;CK(cudaMalloc(&dx,B));CK(cudaMalloc(&dp,N_TOK*4));
  CK(cudaMemcpy(dx,hi,B,cudaMemcpyHostToDevice));CK(cudaMemcpy(dp,hp,N_TOK*4,cudaMemcpyHostToDevice));
  CK(baloon::kern::rope_neox_apply(dx,dp,dt,N_TOK,N_HEADS,HEAD_DIM,N_ROT,0));CK(cudaDeviceSynchronize());
  float*ho=(float*)malloc(B);CK(cudaMemcpy(ho,dx,B,cudaMemcpyDeviceToHost));
  double wr=0;for(int r=0;r<T;++r){double sc=0;
    for(int d=0;d<R;++d){double v=fabs((double)hi[(size_t)r*R+d]);if(v>sc)sc=v;}
    if(sc<1e-30)sc=1;for(int d=0;d<R;++d){double e=fabs((double)ho[(size_t)r*R+d]-(double)hr[(size_t)r*R+d])/sc;if(e>wr)wr=e;}}
  printf("  rot vs host: worst_rel=%.3e\n",wr);bool ok=wr<1e-5;
  if(!ok)fprintf(stderr,"FAIL rot %.3e\n",wr);
  cudaFree(dx);cudaFree(dp);free(hi);free(hr);free(ho);free(hp);return ok;
}
static bool test_pairing(const float*ht,float*dt){
  float*hi=(float*)calloc(HEAD_DIM,4);hi[0]=1.f;int32_t pv=7;
  float*dx;int32_t*dp;CK(cudaMalloc(&dx,HEAD_DIM*4));CK(cudaMalloc(&dp,4));
  CK(cudaMemcpy(dx,hi,HEAD_DIM*4,cudaMemcpyHostToDevice));CK(cudaMemcpy(dp,&pv,4,cudaMemcpyHostToDevice));
  CK(baloon::kern::rope_neox_apply(dx,dp,dt,1,1,HEAD_DIM,N_ROT,0));CK(cudaDeviceSynchronize());
  float*ho=(float*)malloc(HEAD_DIM*4);CK(cudaMemcpy(ho,dx,HEAD_DIM*4,cudaMemcpyDeviceToHost));
  int to=2*(7*HALF);float ec=ht[to],es=ht[to+1];bool ok=true;
  if(fabsf(ho[0]-ec)>1e-6f){fprintf(stderr,"FAIL dim0=%.6f exp_cos=%.6f\n",ho[0],ec);ok=false;}
  if(fabsf(ho[HALF]-es)>1e-6f){fprintf(stderr,"FAIL dim%d=%.6f exp_sin=%.6f\n",HALF,ho[HALF],es);ok=false;}
  if(fabsf(ho[1])>1e-6f){fprintf(stderr,"FAIL dim1=%.6f exp 0\n",ho[1]);ok=false;}
  if(fabsf(es)<1e-6f){fprintf(stderr,"FAIL sin@7 too small\n");ok=false;}
  for(int d=N_ROT;d<HEAD_DIM;++d)if(fabsf(ho[d])>1e-6f){fprintf(stderr,"FAIL dim%d=%.6f\n",d,ho[d]);ok=false;break;}
  printf("  pairing: cos=%.4f sin=%.4f dim1=%.4e %s\n",ho[0],ho[HALF],ho[1],ok?"OK":"FAIL");
  cudaFree(dx);cudaFree(dp);free(hi);free(ho);return ok;
}
int main(){
  CK(cudaSetDevice(0));CK(cudaFree(0));
  printf("rope_neox_parity\n");
  size_t tb=MAX_POS*HALF*2*4;float*ht=(float*)malloc(tb);
  baloon::kern::build_rope_table(ht,MAX_POS,HALF,THETA);
  float*dt;CK(cudaMalloc(&dt,tb));CK(cudaMemcpy(dt,ht,tb,cudaMemcpyHostToDevice));
  bool ok=true;
  printf("test1: table\n");ok=test_table(ht)&&ok;
  printf("test2: rotation\n");ok=test_rot(ht,dt)&&ok;
  printf("test3: pairing\n");ok=test_pairing(ht,dt)&&ok;
  cudaFree(dt);free(ht);
  if(!ok){fprintf(stderr,"FAILED\n");return 1;}
  printf("ALL PASSED\n");return 0;
}
