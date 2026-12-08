// test_compose.cpp - invariants of the q35_model.hpp layer composition (compose::*)
#include "baloon/q35_model.hpp"
#include <cassert>
#include <cstdio>
using namespace baloon::q35; using namespace baloon::q35::compose;
static int fails=0;
#define CHECK(c) do{ if(!(c)){ std::printf("FAIL %s:%d %s\n",__FILE__,__LINE__,#c); ++fails; } }while(0)
static void test_check_model_ready() {
    const int H=4, V=5, NL=4;
    std::vector<uint16_t> emb(V*H,0), lmh(V*H,0); std::vector<float> fn(H,1.f);
    Model m; m.cfg.hidden=H; m.cfg.vocab=V; m.cfg.layers=NL; m.cfg.num_layers=NL;
    m.embed=emb.data(); m.lm_head=lmh.data(); m.final_norm=fn.data(); m.layers.resize(NL);
    std::vector<uint16_t> d16(H*H+1,0); std::vector<float> d32(H*H+1,1.f);
    for(int i=0;i<NL;++i){ auto& L=m.layers[i]; L.full_attn=(i%4==3); m.cfg.full.push_back(L.full_attn);
      L.in_norm=d32.data(); L.post_norm=d32.data();
      if(L.full_attn){ L.attn.q_proj=d16.data(); L.attn.k_proj=d16.data(); L.attn.v_proj=d16.data();
        L.attn.o_proj=d16.data(); L.attn.q_norm=d32.data(); L.attn.k_norm=d32.data();
      } else { L.gdn.in_proj_qkv=d16.data(); L.gdn.in_proj_z=d16.data(); L.gdn.in_proj_a=d16.data();
        L.gdn.in_proj_b=d16.data(); L.gdn.out_proj=d16.data(); L.gdn.conv1d=d32.data();
        L.gdn.A_log=d32.data(); L.gdn.dt_bias=d32.data(); L.gdn.norm=d32.data(); }
      L.moe.router=d16.data(); L.moe.gate_up=d16.data(); L.moe.down=d16.data();
      L.moe.sh_gate=d16.data(); L.moe.sh_up=d16.data(); L.moe.sh_down=d16.data(); L.moe.sh_scalar=d16.data(); }
    std::string err; CHECK(check_model_ready(m,&err));
    { Model t=m; t.embed=nullptr; CHECK(!check_model_ready(t,&err)); }
    { Model t=m; t.final_norm=nullptr; CHECK(!check_model_ready(t,&err)); }
    { Model t=m; t.lm_head=t.embed; CHECK(!check_model_ready(t,&err)); }
    { Model t=m; t.layers[1].in_norm=nullptr; CHECK(!check_model_ready(t,&err)); CHECK(err.find("1")!=std::string::npos); }
    { Model t=m; t.layers[2].moe.down=nullptr; CHECK(!check_model_ready(t,&err)); }
    { Model t=m; t.layers[2].full_attn=true; CHECK(!check_model_ready(t,&err)); }
    { Model t=m; t.layers[0].gdn.A_log=nullptr; CHECK(!check_model_ready(t,&err)); }
    { Model t=m; t.layers[3].attn.q_norm=nullptr; CHECK(!check_model_ready(t,&err)); }
    std::printf("check_model_ready: all checks pass\n");
}
int main(){ test_check_model_ready(); std::printf(fails?"FAILED %d\n":"ALL PASS\n",fails); return fails!=0; }
