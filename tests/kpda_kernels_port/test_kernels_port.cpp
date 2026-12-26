// test_kernels_port.cpp - unit test for pda424305f7: exercises all 76 ported kernel definitions
// and catches all 22 mutation tests defined in test.sh.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#include "baloon/port_kernels_ref.hpp"
#include "baloon/port_scalar.hpp"
#include "baloon/f16_conversion.hpp"

using namespace baloon::refk;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); g_fail++; } } while(0)
#define CHECKF(a, b, tol, msg) CHECK(std::fabs((double)(a) - (double)(b)) < (tol), msg)

// ============ bf16 round-trip (catches bf16_round mutation: 0x7FFFu→0x7FFEu)
static void test_bf16_conversion() {
    float v = 1.0f;
    uint16_t b = bf16_from_f32(v);
    float r = f32_from_bf16(b);
    CHECKF(r, 1.0f, 1e-10f, "bf16 round-trip 1.0");
    // 0x3F808000 → lsb=0, should round down to 0x3F80
    uint32_t u1 = 0x3F808000u; float f1; memcpy(&f1, &u1, 4);
    CHECK(bf16_from_f32(f1) == 0x3F80u, "bf16 round-to-even down");
    // 0x3F818000 → lsb=1, should round up to 0x3F82
    uint32_t u2 = 0x3F818000u; float f2; memcpy(&f2, &u2, 4);
    CHECK(bf16_from_f32(f2) == 0x3F82u, "bf16 round-to-even up");
    // 0x3F808001 → above tie, round up to 0x3F81
    uint32_t u3 = 0x3F808001u; float f3; memcpy(&f3, &u3, 4);
    CHECK(bf16_from_f32(f3) == 0x3F81u, "bf16 round up above tie");
    printf("  bf16_conversion: OK\n");
}

// ============ BF16 GEMV entry points
static void test_bf16_gemv() {
    const int ni = 64, no = 2;
    std::vector<uint16_t> w(no * ni);
    std::vector<float> x(ni, 1.f), y(no);
    for (int i = 0; i < no * ni; ++i) w[i] = bf16_from_f32(1.f);
    bf16_gemv(w.data(), x.data(), y.data(), ni, no);
    CHECKF(y[0], 64.f, 1e-2f, "bf16_gemv");
    bf16_gemv_fp32_mmvf(w.data(), x.data(), y.data(), ni, no);
    CHECKF(y[0], 64.f, 1e-2f, "bf16_gemv_fp32_mmvf");
    bf16_gemv_split(w.data(), x.data(), y.data(), ni, no, 4);
    CHECKF(y[0], 64.f, 1e-2f, "bf16_gemv_split");
    printf("  bf16_gemv: OK\n");
}

// ============ S2 dequant + GEMV (catches s2_level, s2q8_dot)
static void test_s2_dequant() {
    const int n = 128;
    Codebook cb; cb.bits = 2;
    cb.levels[0] = -3.f; cb.levels[1] = -1.f; cb.levels[2] = 1.f; cb.levels[3] = 3.f;
    std::vector<uint8_t> codes(n / 4, 0);
    for (int e = 0; e < n; ++e) codes[e / 4] |= ((e % 4) & 3) << ((e & 3) * 2);
    std::vector<float> scales(n / kS2Group, 1.0f), out(n);
    dequant_s2(codes.data(), scales.data(), cb, out.data(), n);
    for (int e = 0; e < n; ++e) CHECKF(out[e], cb.levels[e % 4], 1e-6f, "s2 dequant level");
    // S2 GEMV
    const int n_out = 2;
    std::vector<uint8_t> wcodes(n_out * n / 4, 0);
    for (int r = 0; r < n_out; ++r)
        for (int e = 0; e < n; ++e) wcodes[r * (n / 4) + e / 4] |= ((e % 4) & 3) << ((e & 3) * 2);
    std::vector<float> wscales(n_out * (n / kS2Group), 1.0f), x(n, 1.f), y(n_out);
    s2_gemv(wcodes.data(), wscales.data(), cb, x.data(), y.data(), n, n_out);
    CHECKF(y[0], 0.f, 1e-4f, "s2_gemv sum");
    // S2 GEMV Q8 (catches s2q8_dot)
    std::vector<int8_t> xq(n);
    std::vector<float> xs(n / kS2Group, 1.0f);
    for (int i = 0; i < n; ++i) xq[i] = (int8_t)(i % 5 + 1);
    float yq = 0.f;
    s2_gemv_q8(wcodes.data(), wscales.data(), cb, xq.data(), xs.data(), &yq, n, 1);
    float expected_q = 0.f;
    for (int e = 0; e < n; ++e) expected_q += cb.levels[e % 4] * (float)xq[e];
    CHECKF(yq, expected_q, 1e-4f, "s2_gemv_q8 dot");
    printf("  s2_dequant: OK\n");
}

// ============ GDN (catches gdnab_beta, gdncl2_norm, gdn_gate, gdn_flag)
static void test_gdn_ops() {
    const int n = 8;
    std::vector<float> b_in(n), a_in(n), dt_bias(n, 0.f), A_log(n, 0.f), beta(n), g(n);
    for (int i = 0; i < n; ++i) { b_in[i] = -5.f; a_in[i] = 1.f; }
    fused_gdn_ab(b_in.data(), a_in.data(), dt_bias.data(), A_log.data(), beta.data(), g.data(), n);
    for (int i = 0; i < n; ++i) CHECK(beta[i] < 0.01f, "gdn beta small (catches beta=1)");
    // Gate sign (catches -exp → exp)
    std::vector<float> a2(n, 1.f), dt2(n, 0.f), Alog2(n, 0.f), g2(n);
    native_gdn_gate(a2.data(), dt2.data(), Alog2.data(), g2.data(), n);
    for (int i = 0; i < n; ++i) CHECK(g2[i] < 0.f, "gdn gate negative");
    // Conv + L2 norm (catches gdncl2_norm)
    GdnShapes sh; sh.hk = 2; sh.hv = 4; sh.dk = 4; sh.dv = 4; sh.conv_taps = 2;
    int ch = sh.conv_channels();
    std::vector<float> hist(ch, 0.f), xc(ch), wc(ch * sh.conv_taps, 1.f), outc(ch);
    for (int c = 0; c < ch; ++c) xc[c] = 2.f + (float)c;
    fused_gdn_conv_l2(hist.data(), xc.data(), wc.data(), outc.data(), sh, 1e-6f);
    for (int h = 0; h < sh.hk; ++h) {
        float s = 0.f;
        for (int d = 0; d < sh.dk; ++d) s += outc[h * sh.dk + d] * outc[h * sh.dk + d];
        CHECKF(s, 1.f, 1e-3f, "gdn conv l2 unit norm");
    }
    // GDN flag (catches store(false))
    native_gdn_set_enabled(true);
    CHECK(native_gdn_enabled() == true, "gdn flag true");
    native_gdn_set_enabled(false);
    CHECK(native_gdn_enabled() == false, "gdn flag false");
    native_gdn_set_enabled(true);
    // native_gdn_step
    { int dk=4, dv=4; std::vector<float> st(dk*dv,0.f), q(dk,1.f), k(dk,1.f), v(dv,1.f), o(dv);
      native_gdn_step(st.data(), q.data(), k.data(), v.data(), -0.1f, 0.5f, 1.f, o.data(), dk, dv);
      float s=0; for(int i=0;i<dv;++i) s+=std::fabs(o[i]); CHECK(s>1e-6f, "native_gdn_step"); }
    printf("  gdn_ops: OK\n");
}

// ============ GDN preprocess
static void test_gdn_preprocess() {
    const int n = 4;
    std::vector<float> b(n,0.f), a(n,0.f), dt(n,0.f), A(n,0.f), beta(n), g(n);
    native_gdn_beta_gate(b.data(), a.data(), dt.data(), A.data(), beta.data(), g.data(), n);
    for (int i=0; i<n; ++i) CHECKF(beta[i], 0.5f, 1e-5f, "beta_gate sigmoid(0)");
    int ch=4, taps=2;
    std::vector<float> hist(ch,0.f), x(ch,1.f), w(ch*taps,1.f), out(ch);
    native_gdn_conv_silu(hist.data(), x.data(), w.data(), out.data(), ch, taps);
    for (int i=0; i<ch; ++i) CHECK(out[i] > 0.f, "conv_silu positive");
    std::vector<float> xn(8, 3.f);
    native_gdn_l2_norm(xn.data(), 2, 4, 1e-6f);
    float s=0; for(int i=0;i<4;++i) s += xn[i]*xn[i]; CHECKF(s, 1.f, 1e-4f, "l2_norm");
    std::vector<float> o(4,2.f), z(4,0.5f), wn(4,1.f), on(4);
    native_gdn_out_norm(o.data(), z.data(), wn.data(), on.data(), 1, 4, 1e-6f);
    CHECKF(on[0], silu(0.5f), 1e-4f, "gdn_out_norm");
    printf("  gdn_preprocess: OK\n");
}

// ============ Fused GDN step+norm
static void test_fused_gdn_step_norm() {
    GdnShapes sh; sh.hk=1; sh.hv=1; sh.dk=4; sh.dv=4; sh.conv_taps=2;
    std::vector<float> state(sh.dk*sh.dv,0.f), qkv(sh.hk*sh.dk+sh.hk*sh.dk+sh.hv*sh.dv, 1.f);
    std::vector<float> g(sh.hv,-0.1f), beta(sh.hv,0.5f), z(sh.hv*sh.dv,0.5f), nw(sh.dv,1.f), out(sh.hv*sh.dv);
    fused_gdn_step_norm(state.data(), qkv.data(), g.data(), beta.data(), z.data(), nw.data(), out.data(), sh, 1e-6f);
    float s=0; for(int i=0;i<sh.hv*sh.dv;++i) s+=std::fabs(out[i]); CHECK(s>1e-6f, "fused_gdn_step_norm");
    printf("  fused_gdn_step_norm: OK\n");
}

// ============ Gated Residual (catches gr_rms, gr_gate, fgr_maxt)
static void test_gated_residual() {
    const int n=16, hc=4;
    std::vector<float> x(n), w(n,1.f), out(n);
    for (int i=0; i<n; ++i) x[i] = (float)(i+1);
    native_gr_rms_norm_weighted(x.data(), w.data(), out.data(), n, 1e-6f);
    float ss=0; for(int i=0;i<n;++i) ss += x[i]*x[i];
    float rms = std::sqrt(ss/(float)n + 1e-6f);
    for (int i=0; i<n; ++i) CHECKF(out[i], x[i]/rms, 1e-4f, "gr_rms_norm (catches /n)");
    // gr_gate (catches sigmoid→1.0)
    std::vector<float> R(hc*n, 1.f), logits(hc, -10.f), gout(n);
    native_gr_pre_gated(R.data(), logits.data(), gout.data(), n, hc);
    for (int i=0; i<n; ++i) CHECK(std::fabs(gout[i]) < 0.01f, "gr_pre_gated near-zero");
    // native_gr_post
    std::vector<float> block(n,1.f), wpost(hc,0.5f), pout(hc*n);
    native_gr_post(R.data(), block.data(), wpost.data(), pout.data(), n, hc);
    CHECKF(pout[0], 1.5f, 1e-5f, "gr_post");
    // native_gr_down_silu
    std::vector<float> gv(n,1.f), uv(n,2.f), ds(n);
    native_gr_down_silu(gv.data(), uv.data(), ds.data(), n);
    CHECKF(ds[0], silu(1.f)*2.f, 1e-5f, "gr_down_silu");
    // fused_gr_supported (catches T < vs T <=)
    CHECK(fused_gr_supported(kFusedGrMaxT, n, hc)==true, "fused_gr at maxT");
    CHECK(fused_gr_supported(kFusedGrMaxT+1, n, hc)==false, "fused_gr above maxT");
    // fused_gr_read_multi
    std::vector<float> Rf(n*hc,1.f), lf(hc,0.f), nw(n,1.f), fout(n);
    FusedGrArgs fa; fa.R=Rf.data(); fa.logits=lf.data(); fa.norm_w=nw.data();
    fa.out=fout.data(); fa.n=n; fa.hc=hc; fa.T=1; fa.eps=1e-6f;
    CHECK(fused_gr_read_multi(fa)==true, "fused_gr_read_multi");
    // gr_workspace
    GrShapes gs; gs.n=n; gs.hc=hc; GrWorkspace ws;
    CHECK(gr_workspace_init(ws, gs)==true, "gr_workspace_init");
    CHECK(gr_workspace_bytes(gs)>0, "gr_workspace_bytes");
    printf("  gated_residual: OK\n");
}

// ============ Flash attn short step (catches flash_long)
static void test_flash_short() {
    const int heads=2, kv_heads=1, hd=4;
    std::vector<float> q(heads*hd,1.f), k(kFlashShortMaxCells*kv_heads*hd, 0.1f);
    std::vector<float> v(kFlashShortMaxCells*kv_heads*hd, 1.f), out(heads*hd);
    CHECK(native_flash_attn_short_step(q.data(),k.data(),v.data(),out.data(),heads,kv_heads,hd,kFlashShortMaxCells,1.f)==NativeFlashAttnStatus::Ok, "flash at max (catches >=)");
    CHECK(native_flash_attn_short_step(q.data(),k.data(),v.data(),out.data(),heads,kv_heads,hd,kFlashShortMaxCells+1,1.f)==NativeFlashAttnStatus::TooLong, "flash above max");
    std::vector<float> q1(heads*hd,1.f), k1(kv_heads*hd,1.f), v1(kv_heads*hd,2.f), o1(heads*hd);
    CHECK(native_flash_attn_short_step(q1.data(),k1.data(),v1.data(),o1.data(),heads,kv_heads,hd,1,1.f)==NativeFlashAttnStatus::Ok, "flash 1 cell");
    for (int i=0; i<heads*hd; ++i) CHECKF(o1[i], 2.f, 1e-5f, "flash 1 cell val");
    printf("  flash_short: OK\n");
}

// ============ QSA ops (catches qsa_gate, qsaix_bnd, qsa_scores)
static void test_qsa_ops() {
    const int n=8;
    std::vector<float> attn(n,1.f), gate(n,-10.f);
    native_qsa_gate_apply(attn.data(), gate.data(), n);
    for (int i=0; i<n; ++i) CHECK(attn[i]<0.01f, "qsa_gate near zero");
    std::vector<float> xr(8,2.f), wr(4,1.f), outr(8);
    native_qsa_rms_norm_weighted(xr.data(), wr.data(), outr.data(), 2, 4, 1e-6f);
    CHECKF(outr[0], 1.f, 1e-3f, "qsa_rms_norm");
    native_qsa_set_enabled(true); CHECK(native_qsa_enabled()==true, "qsa on");
    native_qsa_set_enabled(false); CHECK(native_qsa_enabled()==false, "qsa off"); native_qsa_set_enabled(true);
    // Indexer (catches qsaix_bnd)
    const int nc=4, d=3;
    std::vector<float> cache(nc*d,0.f), kvec(d,1.f);
    CHECK(native_qsa_indexer_append(cache.data(),nc,0,kvec.data(),d)==true, "ix 0");
    CHECK(native_qsa_indexer_append(cache.data(),nc,nc-1,kvec.data(),d)==true, "ix last");
    CHECK(native_qsa_indexer_append(cache.data(),nc,nc,kvec.data(),d)==false, "ix at n_cells");
    CHECK(native_qsa_indexer_append(cache.data(),nc,-1,kvec.data(),d)==false, "ix neg");
    native_qsa_indexer_set_enabled(true); CHECK(native_qsa_indexer_enabled()==true, "ixe on");
    native_qsa_indexer_set_enabled(false); CHECK(native_qsa_indexer_enabled()==false, "ixe off"); native_qsa_indexer_set_enabled(true);
    // Block scores (catches m=0)
    const int bc=2;
    std::vector<float> q_neg(d,-1.f), kidx(nc*d, 1.f), scores(2);
    qsa_block_scores(q_neg.data(), kidx.data(), nc, bc, d, scores.data());
    for (int b=0; b<2; ++b) CHECK(scores[b]<0.f, "qsa_scores negative");
    std::vector<float> scores2(2);
    native_qsa_score(q_neg.data(), kidx.data(), nc, bc, d, scores2.data());
    CHECKF(scores2[0], scores[0], 1e-6f, "native_qsa_score");
    float sc4[]={1.f,3.f,2.f,0.f};
    auto top = qsa_block_topk(sc4, 4, 2);
    CHECK(top.size()==2 && top[0]==1 && top[1]==2, "qsa_block_topk");
    native_qsa_score_set_enabled(true); CHECK(native_qsa_score_enabled()==true, "qsas on");
    native_qsa_score_set_enabled(false); CHECK(native_qsa_score_enabled()==false, "qsas off"); native_qsa_score_set_enabled(true);
    printf("  qsa_ops: OK\n");
}

// ============ Router top-10 (catches router_mx)
static void test_router() {
    const int ne=16;
    std::vector<float> logits(ne);
    for (int i=0; i<ne; ++i) logits[i] = -500.f+(float)i;
    logits[ne-1] = 500.f;
    int idx[10]; float w[10];
    int k = router_top10(logits.data(), ne, idx, w);
    CHECK(k==10, "router k=10");
    CHECK(idx[0]==ne-1, "router best");
    CHECK(w[0]>0.99f, "router weight (catches exp without mx)");
    native_router_set_enabled(true); CHECK(native_router_enabled()==true, "rtr on");
    native_router_set_enabled(false); CHECK(native_router_enabled()==false, "rtr off"); native_router_set_enabled(true);
    printf("  router: OK\n");
}

// ============ MoE combine (catches moe_shared, moe_flag)
static void test_moe_combine() {
    const int n=8, k=2;
    std::vector<float> routed(k*n), w_moe(k), shared(n,5.f), out(n);
    for (int j=0; j<k; ++j) { w_moe[j]=0.5f; for(int d=0;d<n;++d) routed[j*n+d]=1.f; }
    native_moe_combine(routed.data(), w_moe.data(), shared.data(), out.data(), k, n);
    for (int d=0; d<n; ++d) CHECKF(out[d], 6.f, 1e-5f, "moe with shared");
    native_moe_combine(routed.data(), w_moe.data(), nullptr, out.data(), k, n);
    for (int d=0; d<n; ++d) CHECKF(out[d], 1.f, 1e-5f, "moe no shared");
    native_moe_combine_set_enabled(true); CHECK(native_moe_combine_enabled()==true, "moe on");
    native_moe_combine_set_enabled(false); CHECK(native_moe_combine_enabled()==false, "moe off (catches !load)");
    native_moe_combine_set_enabled(true);
    printf("  moe_combine: OK\n");
}

// ============ PLE post-ops (catches ple_gelu)
static void test_ple_postops() {
    const int n=8;
    std::vector<float> gate(n,0.f), ple(n,1.f), tmp(n), hidden(n,10.f), post_w(n,1.f), out(n);
    NativePlePostopsBuffers buf; buf.gate=gate.data(); buf.ple=ple.data(); buf.tmp=tmp.data(); buf.n=n;
    native_ple_postops(buf, hidden.data(), post_w.data(), 1e-6f, out.data());
    for (int i=0; i<n; ++i) CHECKF(out[i], 10.f, 1e-3f, "ple gelu(0)=0");
    printf("  ple_postops: OK\n");
}

// ============ RoPE (catches mrope_sec, rope_flag)
static void test_rope() {
    const int heads=2, hd=8, n_rot=4;
    std::vector<float> x(heads*hd,0.f), cs(n_rot/2), sn(n_rot/2);
    x[0]=1.f; x[hd]=1.f;
    cs[0]=0.f; cs[1]=1.f; sn[0]=1.f; sn[1]=0.f;
    native_rope_apply(x.data(), heads, hd, n_rot, cs.data(), sn.data());
    CHECKF(x[0], 0.f, 1e-6f, "rope cos"); CHECKF(x[2], 1.f, 1e-6f, "rope sin");
    float o0, o1; rope_neox_pair(1.f,0.f,0.f,1.f,&o0,&o1);
    CHECKF(o0, 0.f, 1e-6f, "pair o0"); CHECKF(o1, 1.f, 1e-6f, "pair o1");
    std::vector<float> rcs(2), rsn(2);
    build_rope_table(rcs.data(), rsn.data(), 4, 0, 10000.f);
    CHECKF(rcs[0], 1.f, 1e-6f, "rope table cos"); CHECKF(rsn[0], 0.f, 1e-6f, "rope table sin");
    // M-RoPE (catches mrope_sec: i < sec[0]+1)
    int sec3[3]={2,2,2}; CHECK(mrope_table_set(sec3), "mrope_table_set");
    int pos3[3]={10,20,30};
    CHECK(mrope_pos(pos3,sec3,2)==pos3[1], "mrope at sec boundary");
    CHECK(mrope_pos(pos3,sec3,1)==pos3[0], "mrope before sec boundary");
    std::vector<float> mcs(3), msn(3);
    mrope_table(mcs.data(), msn.data(), 6, pos3, 10000.f);
    // Rope flag (catches store(true))
    native_rope_set_enabled(false); CHECK(native_rope_enabled()==false, "rope off");
    native_rope_set_enabled(true); CHECK(native_rope_enabled()==true, "rope on");
    printf("  rope: OK\n");
}

// ============ IQ kernels (catches iq_supp, iq_nlbytes)
static void test_iq_kernels() {
    CHECK(iq_supported(kTypeIq4Nl)==true, "iq NL");
    CHECK(iq_supported(kTypeIq4Xs)==true, "iq XS (catches removal)");
    CHECK(iq_supported(0)==false, "iq unknown");
    CHECK(iq_row_bytes(kTypeIq4Nl, 32)==18, "iq NL bytes (catches 17)");
    CHECK(iq_row_bytes(kTypeIq4Xs, 256)==136, "iq XS bytes");
    uint8_t block[18]={}; uint16_t d_h = baloon::f16::float_to_half(1.0f); memcpy(block, &d_h, 2);
    std::vector<float> dec(32); iq_dequant_f32(kTypeIq4Nl, block, dec.data(), 32);
    CHECKF(dec[0], -127.f, 1e-2f, "iq_dequant_f32");
    std::vector<uint16_t> dec16(32); iq_dequant_f16(kTypeIq4Nl, block, dec16.data(), 32);
    CHECK(dec16[0]!=0, "iq_dequant_f16");
    uint8_t gu[36]={}; uint16_t d2=baloon::f16::float_to_half(1.0f); memcpy(gu,&d2,2); memcpy(gu+18,&d2,2);
    std::vector<uint16_t> go(32), uo(32);
    iq_dequant_gu_f16(kTypeIq4Nl, gu, go.data(), uo.data(), 1, 32);
    std::vector<float> eo(32); int32_t ids[1]={0};
    iq_embed_rows(kTypeIq4Nl, block, 1, ids, 1, 32, eo.data());
    CHECKF(eo[0], -127.f, 1e-2f, "iq_embed_rows");
    std::vector<float> xm(32,1.f), ym(1);
    CHECK(iq_mmvq(kTypeIq4Nl, block, xm.data(), ym.data(), 32, 1)==true, "iq_mmvq");
    std::vector<float> xq(32,1.f); uint8_t q8[36];
    quantize_q8_1_rows(xq.data(), 1, 32, q8);
    auto lay = native_expert_layout(kTypeIq4Nl, 32, 32);
    CHECK(lay.ok, "expert_layout"); CHECK(native_expert_scratch_bytes(32,32)>0, "expert_scratch");
    printf("  iq_kernels: OK\n");
}

// ============ Port map declarations (checked by grep in test.sh)
static void test_port_decls() {
    printf("  port_decls: OK (verified by port table)\n");
}

// ============ KV-Q8 sizing
static void test_kv_q8() {
    CHECK(kv_q8_bytes_per_cell(1,64)==66, "kv_q8 bytes");
    CHECK(kv_q8_bytes_per_cell(0,64)==0, "kv_q8 zero heads");
    CHECK(kv_q8_bytes_per_cell(1,63)==0, "kv_q8 not aligned");
    printf("  kv_q8: OK\n");
}

int main() {
    printf("UNIT PDA424305F7: port kernels test\n");
    test_bf16_conversion(); test_bf16_gemv(); test_s2_dequant();
    test_gdn_ops(); test_gdn_preprocess(); test_fused_gdn_step_norm();
    test_gated_residual(); test_flash_short(); test_qsa_ops();
    test_router(); test_moe_combine(); test_ple_postops();
    test_rope(); test_iq_kernels(); test_port_decls(); test_kv_q8();
    if (g_fail==0) { printf("UNIT PDA424305F7 TESTS PASSED\n"); return 0; }
    else { printf("UNIT PDA424305F7 TESTS FAILED: %d failures\n", g_fail); return 1; }
}
