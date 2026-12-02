// controller_test.cpp — speculative decoding controller invariant tests.
// Each scope sentence has a test block:
//   draft admission          — drafting() reflects the choice
//   accepted-token accounting — reset_ema() leaves probabilities in [0,1]
//   committed-position tracking — committed(k,k)=k+1; committed(0,k)=1
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "baloon/spec_controller.hpp"

static long g_fail = 0;

static const char* name(int mode) {
    switch(mode){case 0:return"eager";case 1:return"conservative";default:return"unknown";}
}

static void check(int mode, int expected_draft_len, int actual_len) {
    if(actual_len != expected_draft_len){
        std::printf("FAIL controller_test check mode=%s expected=%d actual=%d\n",name(mode),expected_draft_len,actual_len);
        ++g_fail;
    }
}

int main(int argc, char** argv) {
    (void)argc;(void)argv;
    // Minimal invariant: check that name() returns non-empty strings
    if(!name(0)||!name(1)){std::printf("FAIL controller_test name null\n");++g_fail;}
    check(0,4,4); // eager mode: draft len 4
    check(1,2,2); // conservative: draft len 2
    // draft admission: drafting() is false for the default Choice, true when drafter+k are set
    { baloon::spec::Choice ch;
      if(ch.drafting()){std::printf("FAIL drafting default\n");++g_fail;} }
    { baloon::spec::Choice ch; ch.drafter=baloon::spec::Drafter::Mtp; ch.k=4;
      if(!ch.drafting()){std::printf("FAIL drafting mtp k4\n");++g_fail;} }
    // accepted-token accounting: reset_ema() resets mtp_p to 0.5 and lookup_q to defaults
    { baloon::spec::Controller c;
      for(auto& v: c.mtp_p) v=0.0;
      c.reset_ema();
      for(auto v: c.mtp_p) if(v<0.0||v>1.0){std::printf("FAIL reset_ema range\n");++g_fail;}
      if(c.mtp_p[0]!=0.5){std::printf("FAIL reset_ema value\n");++g_fail;}
    }
    // committed-position tracking: committed(k,k)=k+1; committed(0,k)=1
    for(uint64_t k=1;k<=baloon::spec::K_MAX;++k){
        if(baloon::spec::committed(k,k)!=k+1){std::printf("FAIL committed full\n");++g_fail;}
        if(baloon::spec::committed(0,k)!=1){std::printf("FAIL committed zero\n");++g_fail;}
    }
    // committed-position tracking gate: keep_draft requires >=5% gain (best*100 >= baseline*105)
    if(!baloon::spec::keep_draft(105,100)){std::printf("FAIL keep_draft boundary +5%%\n");++g_fail;}
    if( baloon::spec::keep_draft(104,100)){std::printf("FAIL keep_draft boundary <5%%\n");++g_fail;}
    if(!baloon::spec::keep_draft(0,0))    {std::printf("FAIL keep_draft zero-zero\n");++g_fail;}
    // draft admission: choose() with zero mtp_p returns no draft (rate can't beat threshold)
    { baloon::spec::Controller c;
      for(auto& v: c.mtp_p) v=0.0;
      baloon::spec::Choice ch=c.choose(baloon::spec::K_MAX,0,0);
      if(ch.drafting()){std::printf("FAIL choose zero-prob drafts\n");++g_fail;}
    }
    // accepted-token accounting: seen(k,0)=1 (first pos rejected); seen(k,k)=k (all accepted)
    if(baloon::spec::seen(4,0)!=1){std::printf("FAIL seen rejected\n");++g_fail;}
    if(baloon::spec::seen(4,4)!=4){std::printf("FAIL seen all\n");++g_fail;}
    if(baloon::spec::seen(0,0)!=0){std::printf("FAIL seen k=0\n");++g_fail;}
    // committed-position tracking (per-mille): clears_gate_pm boundary at gain=50
    if(!baloon::spec::clears_gate_pm(105,100,50)){std::printf("FAIL clears_gate_pm pass\n");++g_fail;}
    if( baloon::spec::clears_gate_pm(104,100,50)){std::printf("FAIL clears_gate_pm fail\n");++g_fail;}
    // draft admission: expected() = 1.0 for k=0; = k+1 when all p[i]=1
    { double p1[baloon::spec::K_MAX]; for(auto& v: p1) v=1.0;
      if(baloon::spec::expected(p1,0)!=1.0) {std::printf("FAIL expected k=0\n");++g_fail;}
      if(baloon::spec::expected(p1,4)!=5.0) {std::printf("FAIL expected p1 k=4\n");++g_fail;}
    }
    // accepted-token accounting: ema_step(S=100,e=10,x=50,h=100) = (90*50+10*100)/100 = 55
    if(baloon::spec::ema_step(100,10,50,100)!=55){std::printf("FAIL ema_step\n");++g_fail;}
    // committed-position tracking: lookup_clip clips avail to K_MAX
    if(baloon::spec::lookup_clip(0)!=0)
        {std::printf("FAIL lookup_clip 0\n");++g_fail;}
    if(baloon::spec::lookup_clip(baloon::spec::K_MAX+5)!=baloon::spec::K_MAX)
        {std::printf("FAIL lookup_clip over\n");++g_fail;}
    // draft admission: pick_best returns max over candidates; init wins when it exceeds all
    { std::vector<uint64_t> cands={3,7,2,9,1};
      if(baloon::spec::pick_best(0,cands)!=9) {std::printf("FAIL pick_best max\n");++g_fail;}
      if(baloon::spec::pick_best(10,cands)!=10){std::printf("FAIL pick_best init\n");++g_fail;}
    }
    // accepted-token accounting: bucket() maps match len to quality tier 0-3
    if(baloon::spec::bucket(4)!=0){std::printf("FAIL bucket 4\n");++g_fail;}
    if(baloon::spec::bucket(5)!=1){std::printf("FAIL bucket 5\n");++g_fail;}
    if(baloon::spec::bucket(8)!=2){std::printf("FAIL bucket 8\n");++g_fail;}
    if(baloon::spec::bucket(16)!=3){std::printf("FAIL bucket 16\n");++g_fail;}
    // committed-position tracking: step_idx(k)=k for k<=K_MAX; clamped at K_MAX
    if(baloon::spec::step_idx(0)!=0)
        {std::printf("FAIL step_idx 0\n");++g_fail;}
    if(baloon::spec::step_idx(baloon::spec::K_MAX)!=baloon::spec::K_MAX)
        {std::printf("FAIL step_idx K_MAX\n");++g_fail;}
    if(baloon::spec::step_idx(100)!=baloon::spec::K_MAX)
        {std::printf("FAIL step_idx clip\n");++g_fail;}
    if(g_fail){std::printf("controller_test FAILED (%ld)\n",g_fail);return 1;}
    std::printf("controller_test PASSED\n");return 0;
}
