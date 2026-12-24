# Regenerates .einsteinOS/port/u24612d87cf.tsv: every reference definition of unit u24612d87cf and the file of this repo that
# defines it. Self-contained (no intermediate files) so any checkout produces the same table.
import hashlib, sys
G = [  # (reference file, target file, names, per-name target overrides)
 ("include/ref/core/layout.hpp", "include/baloon/core_layout.hpp", "LayerView ModelGeometry check_all check_layer is_qsa_layer", {"is_qsa_layer": "include/baloon/core_layer.hpp"}),
 ("include/ref/core/pinned.hpp", "include/baloon/core_pinned_hw.hpp", "LoadStats PageBacking PinnedArena StreamStats fnv1a64 load_experts load_experts_ranges stream_bandwidth", {}),
 ("include/ref/kernels/cpu/expert.hpp", "include/baloon/kern_cpu_expert.hpp", "ActQ BB BLOB CpuFeatures ExpertScratch ExpertScratchMulti FF H MAXC MAXT NE O_D_CODES O_D_SCALES O_GU_CODES O_GU_SCALES QK QKA ROW_D ROW_GU SC_D SC_GU act_quant_q8_1 act_quant_q8_1_avx2 cpu_features cpu_require_expert_support expert_oracle_q8_0_enabled expert_set_oracle_q8_0 q2_0_gguf_rows_multi q2_0_gguf_rows_multi_avx2 s2_expert_down_rows s2_expert_down_rows_multi s2_expert_gu_rows s2_expert_gu_rows_multi s2_expert_scalar s2_expert_vnni s2_expert_vnni_multi s2_expert_vnni_q", {}),
 ("include/ref/kernels/f16_bits.hpp", "include/baloon/f16_bits.hpp", "REF_HD f16_from_f32 f32_from_f16", {}),
 ("src/core/layout.cpp", "src/core/layout.cpp", "LayerView::name Want1 Want2 check_all check_layer check_one fail", {"Want1": "include/baloon/rt_layout.hpp", "Want2": "include/baloon/rt_layout.hpp"}),
 ("src/core/load_main.cpp", "src/core/load_main.cpp", "main", {}),
 ("src/core/pinned.cu", "src/core/pinned.cu", "MAP_HUGE_2MB PinnedArena::PinnedArena PinnedArena::~PinnedArena clear_error fnv1a64 load_experts load_experts_ranges release reserve stream_bandwidth uniform_bounds", {}),
 ("src/core/weights.cpp", "src/core/weights.cpp", "CHUNK Conv IndexRow Seg WeightTable::find WeightTable::load WeightTable::pool_bytes file_name now_ms read_at", {}),
 ("src/kernels/cpu/expert.cpp", "src/cpu/expert_q2.cpp", "CpuFeatures::reason act_quant_q8_1 block_dot chunk_dot_oracle cpu_features cpu_require_expert_support down_rows_multi expert_multi expert_oracle_q8_0 expert_oracle_q8_0_enabled expert_set_oracle_q8_0 gu_rows_multi h2f hsum_ps kZmm q2_0_gguf_rows_multi q2g_row_multi q2g_rows quantize_oracle_q8_0 row_dot row_dot_multi row_dot_multi_z row_dot_oracle row_dot_z s2_expert_down_rows s2_expert_down_rows_multi s2_expert_gu_rows s2_expert_gu_rows_multi s2_expert_scalar s2_expert_vnni s2_expert_vnni_multi s2_expert_vnni_q scales8 unpack64_q2_0 unpack_q2_0", {}),
 ("src/kernels/cuda/elementwise.cu", "src/kernels/gpu/ew_ops.cu", "THREADS add_inplace add_kernel check_launch copy_from_mapped copy_from_mapped_kernel copy_i32_from_mapped copy_i32_from_mapped_kernel doorbell_publish doorbell_publish_kernel doorbell_ring doorbell_ring_kernel doorbell_wait doorbell_wait_kernel embedding_gather embedding_gather_kernel f32_to_bf16_bulk f32_to_f16_bulk gdn_gate gdn_gate_kernel grid_for rms_norm_weighted rms_norm_weighted_kernel scale_inplace scale_kernel silu_inplace silu_kernel softplus_dev sync_if_needed to_bf16_kernel to_f16_kernel", {}),
 ("src/kernels/cuda/kv_q8.cu", "src/ilu_kv_q8.cu", "check kv_append_q8_kernel kv_append_q8_step kv_gather_q8_kernel kv_gather_q8_step validate", {}),
 ("src/kernels/cuda/ple.cu", "src/kernels/cuda/ple.cu", "THREADS add3_kernel bcast_kernel bf16_bits bf16_float bf16_gemv_kernel block_sum ck conv_kernel gate_kernel gnorm_kernel history_advance_kernel native_bf16 native_postops overlap ple_block ple_block_available ple_block_scratch_bytes ple_history_advance ple_native_postops_enabled ple_set_native_bf16 ple_set_native_postops silu_f to_bf16_kernel", {}),
 ("src/kernels/cuda/quantize_act.cu", "src/ilu_quantize_act.cu", "Q8K_BYTES QK8_0 QK_K dequant_q8_0 dequant_q8_0_kernel dequant_q8_K dequant_q8_K_kernel nearest_int_dev quantize_q8_0 quantize_q8_0_kernel quantize_q8_0_scaled quantize_q8_0_scaled_kernel quantize_q8_K quantize_q8_K_kernel", {}),
 ("src/kernels/ngram.cpp", "include/baloon/ple_ngram_kernels.hpp", "NOMINMAX PleTable PleTable::PleTable PleTable::bytes_read PleTable::close PleTable::collect PleTable::gather PleTable::gather_batch PleTable::io_report PleTable::is_open PleTable::issue PleTable::mode PleTable::open PleTable::read_row PleTable::rows PleTable::set_injected_delay_us PleTable::~PleTable WIN32_LEAN_AND_MEAN g_ple_prefetch iq4nl_code iq4nl_dequant_row kIq4Nl ngram_mixed ngram_rows ple_artifact_consts ple_prefetch_enable ple_prefetch_enabled", {}),
]
QUALIFIED = {("src/core/pinned.cu", "release"): "PinnedArena::release", ("src/core/pinned.cu", "reserve"): "PinnedArena::reserve"}
rows = [f"{ref}\t{n}\t{over.get(n, tgt)}\t{QUALIFIED.get((ref, n), n)}\n" for ref, tgt, names, over in G for n in names.split()]
text = "".join(rows)
assert len(rows) == 219, len(rows)
out = sys.argv[1] if len(sys.argv) > 1 else ".einsteinOS/port/u24612d87cf.tsv"
open(out, "w").write(text)
print(len(rows), "rows,", hashlib.sha256(text.encode()).hexdigest()[:16])
