/-!
# MODULE: layer_composition
SOURCES: include/strata/core/layer.hpp
One GDN or QSA layer and the MoE block composed from parity-tested kernels: the op order of `ref/gdn.py`,
the split of the block at the router (`pre[l]` / `post[l]`), the shared-expert move, the embedding column
dequant, the layer-1 PLE staging, and the buffer layouts every captured graph depends on.

## Source semantics
* GDN order: qkv → conv → SiLU (on the whole 10240-wide conv output, before the split) → l2-norm of q and k
  only → the `1/sqrt(S)` q scale after the norm → beta → gate → recurrent step → output norm·sigmoid(z) → ssm_out.
* `parts` must be this layer's experts: combining layer `l`'s experts with layer `l+1`'s weights is the L100 bug.
* `moe_finish` is exactly `moe_shared` then `moe_combine_parts`; running the shared expert early (end of `pre[l]`)
  leaves the result bitwise unchanged.
* `post[l]` reads `bb.mixed` / `bb.inject` exactly as `pre[l]` left them; launching `pre[l+1]` between them
  overwrites both.
* `half` selects stage prefixes: 1 = stages 0..2, 2 = stages 3..4, 0 = both; halves 1 then 2 are the whole layer.
* The embedding reads one column: code at bit `(i % PER_BYTE) * CODE_BITS` of byte `i / PER_BYTE`, value
  `(code + bias) * scale + offset`, the column's planes starting at `token * n_in / PER_BYTE`.
* The PLE table is 51.2e9 IQ4_NL elements (28.8 GB); a token reads 16 rows of 90 B; staging runs outside any
  capture, because a host gather inside a capture would replay capture-time rows forever.
* `q_full` holds, per head, q in the first half and the gate in the second half of a `2 * head_dim` block.
* The rope table must be at least `max_cells` long; the dump buffer per layer is
  `2 * n_embd + 2 * hc + n_head * head_dim` floats.

## Form template identifiers
gdn_layer → gdnOrder / GdnOp, SiLU/l2_norm split → siluAll / siluQKOnly, moe_layer / moe_combine_parts → combineW,
moe_shared / moe_finish → MoeSt / sharedStep / poolStep / combineStep, block_layer_pre/post → pre / post,
half → halfStages, embed_row → codeAt / dequant, PleRun / ple_stage_token → captureHostGather,
QsaBuffers::q_full → qOffset / gateOffset, BlockBuffers::dump → dumpFloats, QsaState rope table → ropeOk
-/

namespace Strata.LayerComposition

-- § GDN dimensions

/-- `conv_channels = 2*128*16 + 128*48 = 10240` (q | k | v). -/
theorem conv_channels : 2 * 128 * 16 + 128 * 48 = 10240 := by decide

/-- `value_dim = 128 * 48 = 6144`. -/
theorem value_dim : 128 * 48 = 6144 := by decide

/-- q and k are two rows of 16 heads; v has 48 heads. -/
theorem qk_heads_vs_v : 16 + 16 = 32 ∧ 32 < 48 := by decide

/-- The q | k | v runs partition the conv output: 2048 + 2048 + 6144 = 10240. -/
theorem qkv_partition : 128 * 16 + 128 * 16 + 128 * 48 = 10240 := by decide

-- § GDN op order

/-- The ops of `gdn_decode`. -/
inductive GdnOp
  | qkv | conv | silu | l2norm | qscale | beta | gate | step | outNorm | ssmOut
  deriving DecidableEq

/-- The specified order, `ref/gdn.py`'s docstring. -/
def gdnOrder : List GdnOp :=
  [.qkv, .conv, .silu, .l2norm, .qscale, .beta, .gate, .step, .outNorm, .ssmOut]

/-- SiLU comes after the conv and before the l2 norm. -/
theorem silu_after_conv_before_norm :
    gdnOrder.indexOf .conv < gdnOrder.indexOf .silu ∧ gdnOrder.indexOf .silu < gdnOrder.indexOf .l2norm := by
  decide

/-- The `1/sqrt(S)` scale on q is applied after the norm. -/
theorem qscale_after_norm : gdnOrder.indexOf .l2norm < gdnOrder.indexOf .qscale := by decide

/-- The recurrent step precedes the output norm, which precedes `ssm_out`. -/
theorem step_norm_out :
    gdnOrder.indexOf .step < gdnOrder.indexOf .outNorm ∧ gdnOrder.indexOf .outNorm < gdnOrder.indexOf .ssmOut := by
  decide

/-- Every op appears once. -/
theorem gdn_ops_once : gdnOrder.length = 10 ∧ gdnOrder.Nodup := by decide

/-- `S = 128`, so the q scale is `1/sqrt(128)`; `128` is `2^7`. -/
theorem state_size : 128 = 2 ^ 7 := by decide

-- § SiLU on the whole conv output, before the split

/-- Mapping then dropping is dropping then mapping. -/
theorem drop_map' (f : Int → Int) : ∀ (n : Nat) (l : List Int), (l.map f).drop n = (l.drop n).map f
  | 0, _ => rfl
  | _ + 1, [] => rfl
  | n + 1, _ :: l => drop_map' f n l

/-- SiLU applied to the whole output and then split: v (after the first 4096 channels) is activated. -/
theorem silu_whole_then_v (f : Int → Int) (h : List Int) : (h.map f).drop 4096 = (h.drop 4096).map f :=
  drop_map' f 4096 h

/-- The mistaken form: SiLU on q and k only. -/
def siluQKOnly (n : Nat) (f : Int → Int) (h : List Int) : List Int := (h.take n).map f ++ h.drop n

/-- In the mistaken form v is left raw — the same arithmetic on different data. -/
theorem silu_qk_only_leaves_v_raw (n : Nat) (f : Int → Int) (h : List Int) (hl : n ≤ h.length) :
    (siluQKOnly n f h).drop n = h.drop n := by
  unfold siluQKOnly
  have hlen : ((h.take n).map f).length = n := by simp; omega
  have hd := List.drop_left ((h.take n).map f) (h.drop n)
  rw [hlen] at hd
  exact hd

/-- And the two forms really differ (any activation that moves a value shows it). -/
theorem silu_forms_differ : siluQKOnly 1 (· + 1) [1, 2, 3] ≠ [1, 2, 3].map (· + 1) := by decide

-- § the MoE block: `parts` must be this layer's experts

/-- `moe_combine`: `Σ w[j] * parts[j]`. -/
def combineW : List Int → List Int → Int
  | w :: ws, p :: ps => w * p + combineW ws ps
  | _, _ => 0

/-- Layer `l+1`'s weights on layer `l`'s experts (the L100 bug) give a different, finite answer. -/
theorem stale_weights_differ : combineW [1, 0] [5, 7] ≠ combineW [0, 1] [5, 7] := by decide

/-- The MoE state the finishing half touches. -/
structure MoeSt where
  shared : Int
  parts : Int
  out : Int

/-- `moe_shared`: the shared expert into `b.shared`; it needs only `x`. -/
def sharedStep (sh : Int → Int) (s : MoeSt) (x : Int) : MoeSt := { s with shared := sh x }

/-- The pool filling `parts`. -/
def poolStep (s : MoeSt) (p : Int) : MoeSt := { s with parts := p }

/-- `moe_combine_parts`: combine `parts` with the weight and `b.shared`. -/
def combineStep (w : Int) (s : MoeSt) : MoeSt := { s with out := w * s.parts + s.shared }

/-- `moe_finish` = `moe_shared` followed by `moe_combine_parts`. -/
def moeFinish (sh : Int → Int) (w : Int) (s : MoeSt) (x : Int) : MoeSt := combineStep w (sharedStep sh s x)

/-- The definition is exactly the composition. -/
theorem finish_is_shared_then_combine (sh : Int → Int) (w : Int) (s : MoeSt) (x : Int) :
    moeFinish sh w s x = combineStep w (sharedStep sh s x) := rfl

/-- Shared-early (P3): computing the shared expert before the pool instead of after is bitwise identical. -/
theorem shared_early_bitwise (sh : Int → Int) (w : Int) (s : MoeSt) (x p : Int) :
    combineStep w (poolStep (sharedStep sh s x) p) = combineStep w (sharedStep sh (poolStep s p) x) := by
  cases s; rfl

-- § the block split at the router

/-- The two buffers `pre` hands to `post`. -/
structure BB where
  mixed : Int
  inject : Int

/-- `block_layer_pre[l]` leaves layer `l`'s mixed activation and injection. -/
def pre (mix inj : Nat → Int) (l : Nat) (_ : BB) : BB := ⟨mix l, inj l⟩

/-- `block_layer_post` reads them. -/
def post (f : Int → Int → Int) (bb : BB) : Int := f bb.mixed bb.inject

/-- In order, `post[l]` sees layer `l`'s buffers. -/
theorem post_after_pre (mix inj : Nat → Int) (f : Int → Int → Int) (l : Nat) (bb : BB) :
    post f (pre mix inj l bb) = f (mix l) (inj l) := rfl

/-- With `pre[l+1]` launched between them, `post[l]` would read layer `l+1`'s buffers instead. -/
theorem interleaved_pre_overwrites (mix inj : Nat → Int) (f : Int → Int → Int) (l : Nat) (bb : BB) :
    post f (pre mix inj (l + 1) (pre mix inj l bb)) = f (mix (l + 1)) (inj (l + 1)) := rfl

/-- `half`: which stages a capture covers. -/
def halfStages : Nat → List Nat
  | 1 => [0, 1, 2]
  | 2 => [3, 4]
  | _ => [0, 1, 2, 3, 4]

/-- Half 1 (the mixer) then half 2 (FFN front + router) is the whole `pre`. -/
theorem halves_compose : halfStages 1 ++ halfStages 2 = halfStages 0 := rfl

/-- The halves share no stage. -/
theorem halves_disjoint : ∀ s ∈ halfStages 1, s ∉ halfStages 2 := by decide

-- § QSA layers and buffers

/-- `q_full` per head: q at the start of the head's `2 * head_dim` block. -/
def qOffset (headDim h : Nat) : Nat := h * (2 * headDim)

/-- …and the gate in its second half, contiguous, not interleaved. -/
def gateOffset (headDim h : Nat) : Nat := h * (2 * headDim) + headDim

/-- A head's q run ends where its gate run begins. -/
theorem q_then_gate (headDim h : Nat) : qOffset headDim h + headDim = gateOffset headDim h := rfl

/-- A head's gate run ends where the next head's q begins. -/
theorem gate_then_next_q (headDim h : Nat) : gateOffset headDim h + headDim = qOffset headDim (h + 1) := by
  unfold gateOffset qOffset; rw [Nat.add_mul, Nat.one_mul]; omega

/-- `q_full` is `n_head * 2 * head_dim = 24 * 512 = 12288` floats. -/
theorem q_full_size : 24 * 2 * 256 = 12288 := by decide

/-- A rope table shorter than the sequence would be read past: the state requires `len ≥ max_cells`. -/
def ropeOk (tableLen maxCells pos : Nat) : Prop := maxCells ≤ tableLen ∧ pos < maxCells

/-- Every position the sequence can reach has a rope row. -/
theorem rope_in_table (tableLen maxCells pos : Nat) (h : ropeOk tableLen maxCells pos) : pos < tableLen := by
  unfold ropeOk at h; omega

/-- The dump buffer per layer: two halves' `block_out`, two `inject` vectors, the pre-gate attention. -/
def dumpFloats (nEmbd hc nHead headDim : Nat) : Nat := 2 * nEmbd + 2 * hc + nHead * headDim

/-- For this model the dump is 11,272 floats per layer. -/
theorem dump_size : dumpFloats 2560 4 24 256 = 11272 := by decide

/-- The attention half's `block_out` occupies `[0, n_embd)`, the MoE half's `[n_embd, 2 n_embd)`. -/
theorem dump_halves_disjoint (nEmbd i : Nat) (h : i < nEmbd) : i < nEmbd ∧ ¬ (nEmbd ≤ i) := ⟨h, by omega⟩

-- § the embedding as a column dequant

/-- The code of element `i`: `CODE_BITS` wide, least significant first, at bit `(i % PER_BYTE) * CODE_BITS`
of byte `i / PER_BYTE`. -/
def codeAt (byte : Nat → Nat) (bits perByte i : Nat) : Nat :=
  (byte (i / perByte) >>> ((i % perByte) * bits)) % 2 ^ bits

/-- A code always fits its field. -/
theorem code_lt (byte : Nat → Nat) (bits perByte i : Nat) : codeAt byte bits perByte i < 2 ^ bits :=
  Nat.mod_lt _ (Nat.pos_pow_of_pos _ (by decide))

/-- The decoded value: `(code + code_bias) * scale + offset`. -/
def dequant (code bias scale off : Int) : Int := (code + bias) * scale + off

/-- With no offset plane the value is `(code + bias) * scale`. -/
theorem dequant_no_offset (code bias scale : Int) : dequant code bias scale 0 = (code + bias) * scale := by
  simp [dequant]

/-- The column's code plane starts at `token * n_in / PER_BYTE`: element `i` of the column is byte
`i / PER_BYTE` past it (when `PER_BYTE` divides `n_in`). -/
theorem column_byte (pb i t m : Nat) (hpb : 0 < pb) : (i + pb * (t * m)) / pb = i / pb + t * m :=
  Nat.add_mul_div_left i (t * m) hpb

/-- Reading one column instead of a one-hot GEMV saves a factor of the vocabulary, 248,320. -/
theorem one_hot_waste (nEmbd : Nat) (h : 0 < nEmbd) : 248320 * nEmbd / nEmbd = 248320 :=
  Nat.mul_div_cancel _ h

-- § the PLE

/-- `per_layer_token_embd` is 51.2e9 IQ4_NL elements at 4.5 bits: 28.8 GB. -/
theorem ple_table_bytes : 512 * 45 / 80 = 288 := by decide

/-- A token reads sixteen 90-byte rows: 1440 bytes. -/
theorem ple_token_bytes : 16 * 90 = 1440 := by decide

/-- That is ~460,800× less than one token's 663.6 MB of experts. -/
theorem ple_vs_experts : 663552000 / 1440 = 460800 := by decide

/-- A host gather done inside a capture runs once, at capture time. -/
def captureHostGather (gather : Nat → Nat) (tok0 : Nat) : Nat → Nat := fun _ => gather tok0

/-- …and replays the capture-time rows for every later token: why `ple_stage_token` runs outside capture. -/
theorem ple_in_capture_is_stale (gather : Nat → Nat) (tok0 tok : Nat) :
    captureHostGather gather tok0 tok = gather tok0 := rfl

/-- Staged per token by the driver, the rows are the current token's. -/
theorem ple_staged_is_fresh (gather : Nat → Nat) (tok : Nat) : (fun t => gather t) tok = gather tok := rfl

/-- `PleRun::ready` needs a key in at least one form plus the value, norms and conv. -/
def pleReady (table hist emb scratch tok prev keyQ keyBf16 keyNative value norms conv : Bool) : Bool :=
  table && hist && emb && scratch && tok && prev && (keyQ || keyBf16 || keyNative) && value && norms && conv

/-- Without any key form the PLE is skipped (not run on a hole). -/
theorem ple_no_key_skipped (a b c d e f v n k : Bool) :
    pleReady a b c d e f false false false v n k = false := by
  cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> rfl

end Strata.LayerComposition
