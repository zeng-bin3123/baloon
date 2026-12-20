// ref/core/layer.hpp — reference specification of the block composition layer: arena carving, quantized
// planes, activation dispatch, stage selection, PLE, doorbell, timing, and the debug dump layout.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <atomic>

namespace ref {
namespace core {

// ---- types -----------------------------------------------------------------------------------------
struct BlockBuffers;   // 6-region arena for one block step
struct Doorbell;       // mapped-pinned monotone ring
struct GdnBuffers;     // 5-region GDN scratch
struct MoEBuffers;     // 6-region MoE scratch
struct PleRun;         // per-layer embedding state machine
struct QsaBuffers;     // 5-region QSA scratch
struct QsaState;       // 4-region KV state

// ---- buffer bytes / init ---------------------------------------------------------------------------
uint64_t block_buffers_bytes(/* BlockDims */);
bool     block_buffers_init(/* BlockBuffers&, void*, uint64_t, BlockDims */);
uint64_t gdn_buffers_bytes(/* GdnDims */);
bool     gdn_buffers_init(/* GdnBuffers&, void*, uint64_t, GdnDims */);
void     gdn_buffers_zero_state(float* state, uint64_t floats);
uint64_t moe_buffers_bytes(/* MoeDims */);
bool     moe_buffers_init(/* MoEBuffers&, void*, uint64_t, MoeDims */);
uint64_t qsa_buffers_bytes(/* QsaDims */);
bool     qsa_buffers_init(/* QsaBuffers&, void*, uint64_t, QsaDims */);
uint64_t qsa_state_bytes(/* QsaStateDims */);
bool     qsa_state_init(/* QsaState&, void*, uint64_t, QsaStateDims */);
void     qsa_state_zero(/* QsaState& */);

// ---- runtime switches ------------------------------------------------------------------------------
void layer_set_fast_attn(bool);
void layer_set_fast_select(bool);
void layer_set_fused_gdn(bool);
void layer_set_fused_gr(bool);
void layer_set_native_bf16(bool);
void layer_set_native_flash_attn_short(bool);
void layer_set_publish_kernel(bool);
void layer_set_shared_early(bool);
void qsa_set_kv_int8(bool);
bool qsa_kv_int8();
bool layer_shared_early();
bool layer_fused_gr(int stage_prefix, int half, bool supported);
bool layer_verify_compatible(bool native_gdn, bool qsa_indexer);

// ---- block composition -----------------------------------------------------------------------------
void block_layer(/* BlockCall, BlockHooks */);
void block_layer_post(/* BlockCall, BlockHooks, BlockResult */);
void block_layer_pre(/* BlockCall, BlockHooks */);

// ---- GDN / QSA layer entry points ------------------------------------------------------------------
void gdn_layer(/* BlockCall, BlockHooks */);
void qsa_layer(/* BlockCall, BlockHooks */);

// ---- embedding / head -------------------------------------------------------------------------------
bool embed_row(const float* table, int64_t vocab, int64_t n, int64_t token, float* out);
void lm_head(const float* w, const float* x, int64_t vocab, int64_t n, float* logits);
void lm_head_mix(const float* w, const float* resid, const float* mix, int64_t hc, int64_t vocab, int64_t n, float* logits);

// ---- MoE pieces ------------------------------------------------------------------------------------
bool moe_route(const float* logits, int n_expert, int k, int32_t* idx, float* w);
void moe_shared(const float* shared, float gate_logit, int n, float* out);
void moe_combine_parts(const float* parts, const float* w, int k, int n, float* out);
void moe_finish(const float* resid, const float* moe, const float* shared, int n, float* out);
bool moe_layer(/* ... */);

// ---- PLE --------------------------------------------------------------------------------------------
uint64_t ple_run_scratch_bytes(uint64_t n_embd_ple, uint64_t k_tokens);
bool ple_issue_token(PleRun& r, int64_t token);
bool ple_stage_token(PleRun& r, const float* table, int64_t vocab, int64_t n);
bool ple_finish_token(PleRun& r, float* resid, float scale);

// ---- doorbell ---------------------------------------------------------------------------------------
void doorbell_init(Doorbell* d);
void doorbell_reset(Doorbell* d);
void doorbell_free(Doorbell* d);

// ---- stage timing -----------------------------------------------------------------------------------
void stage_timing_enable(bool on);
const char* stage_timing_name(int slot);
void stage_mark_begin(int slot);
void stage_mark_end(int slot);
std::string stage_timing_report();

}  // namespace core
}  // namespace ref

