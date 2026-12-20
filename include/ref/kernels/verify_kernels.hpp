// ref/kernels/verify_kernels.hpp — reference specification of the multi-token verify-window kernels.
#pragma once
#include <cstdint>

namespace ref {
namespace kernels {

constexpr uint32_t kVerifyMaxT = 8;

int add_streams_broadcast(float* R, const float* x, int T, int n, int hc, void* stream);
int broadcast_streams(const float* x, float* R, int T, int n, int hc, void* stream);
int copy_indexed(const float* src, const int32_t* idx, float* dst, int stride, int nrows, void* stream);
int dense_steps(int32_t* steps, int c0, int T, void* stream);
int embedding_gather_dev(const uint8_t* table, const float* scales, const int32_t* ids, float* out,
                         int n, int rows, int dim, int bits, int group_elems, void* stream);
int fetch_blobs(const uint8_t* src, const int32_t* ids, uint8_t* dst, int n, int nblobs, int blob_bytes, void* stream);
int gather_rows(const uint16_t* src, const int32_t* ids, uint16_t* dst, int n, int rows, int row16, void* stream);
int gdn_ab_multi(const float* xin, const float* wab, const float* dt, const float* a,
                 float* gate, float* beta, int T, int D, int hv, void* stream);
int gdn_conv_commit(const float* x, float* hist, const int32_t* n_keep_dev, int T, int C, void* stream);
int gdn_conv_l2_multi(const float* x, const float* hist, const float* w, float* out,
                      int T, int C, int hk, int hv, float eps, void* stream);
int gdn_step_norm_multi(float* state, const float* q, const float* k, const float* v,
                        const float* gate, const float* beta, const float* nw, float* out,
                        int T, int hk, int hv, float scale, float eps,
                        const int32_t* n_keep_dev, int t_out_begin, void* stream);
int ident_hits(const int32_t* ids, int n, int32_t* hits, void* stream);
int map_ids(const int32_t* ids, const int32_t* map, int32_t* out, int n, int nmap, void* stream);
int mtp_select(const int32_t* tok, const float* prob, int n, int32_t* sel, int32_t* tok_out, void* stream);
int rebase_ptrs(uint64_t* ptrs, uint64_t base, uint64_t bytes, int n, void* stream);
int row_top_prob(const float* logits, int32_t* tok, float* prob, int rows, int vocab, void* stream);
int wait_flag_ge(const volatile uint32_t* flag, uint32_t want, uint32_t spins, int32_t* status, void* stream);
int window_ids(int32_t* ids, int32_t* width_out, int n_kv, int window, void* stream);

}  // namespace kernels
}  // namespace ref

