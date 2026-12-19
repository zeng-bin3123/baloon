// qsa_decode_attn.cu - legacy path of the chunked split-K decode attention. The kernels (attn_chunk_kernel,
// attn_merge_kernel) and their entry points live in src/kernels/cuda/qsa_decode_attn.cu, the file the port map names;
// this translation unit compiles that one file so builds that still list src/qsa_decode_attn.cu get the same code.
#include "kernels/cuda/qsa_decode_attn.cu"
