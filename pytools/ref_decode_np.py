#!/usr/bin/env python3
# ref_decode_np.py - independent numpy decode of the BF16 Qwen3.5-MoE text path, read straight from the
# safetensors headers (no model code), used to localise where build/generate_cli's logits leave the reference.
# It is a checker, not the e2e runner.
#   ref_decode_np.py --model DIR --prompt-ids 248044 --max-new 4 [--port-logits F] [--dump-layers]
# With --port-logits (generate_cli --logits-out, f32 x vocab per forward position) it compares every position.
import argparse, json, os, struct, sys
import numpy as np

EPS = 1e-6


class St:
    def __init__(self, d):
        self.idx = {}
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".safetensors"):
                continue
            p = os.path.join(d, fn)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for k, v in h.items():
                if k != "__metadata__":
                    self.idx[k] = (mm, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["shape"], v["dtype"])
        self.cache = {}

    def raw(self, k):
        mm, off, nb, shape, dt = self.idx[k]
        assert dt == "BF16", (k, dt)
        return mm[off:off + nb].view(np.uint16).reshape(shape)

    def f32(self, k, keep=True):
        if k in self.cache:
            return self.cache[k]
        a = (self.raw(k).astype(np.uint32) << 16).view(np.float32)
        if keep:
            self.cache[k] = a
        return a

    def rows(self, k, i):  # one slice of a stacked tensor, f32
        return (np.asarray(self.raw(k)[i]).astype(np.uint32) << 16).view(np.float32)


def rms(x, w=None, one_plus=False):
    y = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + EPS)
    if w is not None:
        y = y * ((1.0 + w) if one_plus else w)
    return y.astype(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Ref:
    def __init__(self, d):
        cfg = json.load(open(os.path.join(d, "config.json")))
        self.c = cfg.get("text_config", cfg)
        self.st = St(d)
        p = "model.language_model."
        if not any(k.startswith(p) for k in self.st.idx):
            p = [k for k in self.st.idx if k.endswith("embed_tokens.weight")][0][: -len("embed_tokens.weight")]
        self.p = p
        c = self.c
        self.L = c["num_hidden_layers"]
        self.full = [t == "full_attention" for t in c["layer_types"]]
        self.hd = c["head_dim"]
        self.nq, self.nkv = c["num_attention_heads"], c["num_key_value_heads"]
        self.rot = int(self.hd * c.get("partial_rotary_factor", c.get("rope_parameters", {}).get("partial_rotary_factor", 1.0)))
        theta = c.get("rope_theta", c.get("rope_parameters", {}).get("rope_theta", 1e7))
        self.inv = (1.0 / theta ** (np.arange(0, self.rot, 2, dtype=np.float64) / self.rot))
        self.nk, self.nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.dk, self.dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.K = c["linear_conv_kernel_dim"]
        self.topk = c["num_experts_per_tok"]
        self.conv = {}
        self.S = {}
        self.kc = {}
        self.vc = {}

    def w(self, name):
        return self.st.f32(self.p + name)

    def rope(self, x, pos):  # x [..., hd], neox halves over the first rot dims
        r = self.rot
        ang = pos * self.inv
        cos, sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
        x = x.copy()
        a, b = x[..., : r // 2].copy(), x[..., r // 2: r].copy()
        x[..., : r // 2] = a * cos - b * sin
        x[..., r // 2: r] = b * cos + a * sin
        return x

    def gdn(self, i, h):
        q_ = f"layers.{i}.linear_attn."
        qkv = self.w(q_ + "in_proj_qkv.weight") @ h
        cw = self.w(q_ + "conv1d.weight")[:, 0, :]  # [C, K]
        hist = self.conv.get(i, np.zeros((cw.shape[0], self.K - 1), np.float32))
        win = np.concatenate([hist, qkv[:, None]], axis=1)  # oldest .. newest
        self.conv[i] = win[:, 1:]
        x = silu(np.sum(win * cw, axis=1))
        nk, nv, dk, dv = self.nk, self.nv, self.dk, self.dv
        q = x[: nk * dk].reshape(nk, dk)
        k = x[nk * dk: 2 * nk * dk].reshape(nk, dk)
        v = x[2 * nk * dk:].reshape(nv, dv)
        q = q / np.sqrt(np.sum(q * q, -1, keepdims=True) + EPS) / np.sqrt(dk)
        k = k / np.sqrt(np.sum(k * k, -1, keepdims=True) + EPS)
        rep = nv // nk
        q, k = np.repeat(q, rep, axis=0), np.repeat(k, rep, axis=0)  # value head j uses key head j // rep
        beta = sigmoid(self.w(q_ + "in_proj_b.weight") @ h)
        g = -np.exp(self.w(q_ + "A_log")) * softplus(self.w(q_ + "in_proj_a.weight") @ h + self.w(q_ + "dt_bias"))
        S = self.S.get(i, np.zeros((nv, dk, dv), np.float32))
        S = S * np.exp(g)[:, None, None]
        kv = np.einsum("hk,hkv->hv", k, S)
        S = S + np.einsum("hk,hv->hkv", k, (v - kv) * beta[:, None])
        self.S[i] = S
        o = np.einsum("hk,hkv->hv", q, S)
        z = (self.w(q_ + "in_proj_z.weight") @ h).reshape(nv, dv)
        o = rms(o, self.w(q_ + "norm.weight")) * silu(z)
        return self.w(q_ + "out_proj.weight") @ o.reshape(-1)

    def attn(self, i, h, pos):
        a_ = f"layers.{i}.self_attn."
        hd = self.hd
        qg = (self.w(a_ + "q_proj.weight") @ h).reshape(self.nq, 2 * hd)
        q, gate = qg[:, :hd], qg[:, hd:]
        k = (self.w(a_ + "k_proj.weight") @ h).reshape(self.nkv, hd)
        v = (self.w(a_ + "v_proj.weight") @ h).reshape(self.nkv, hd)
        q = self.rope(rms(q, self.w(a_ + "q_norm.weight"), True), pos)
        k = self.rope(rms(k, self.w(a_ + "k_norm.weight"), True), pos)
        self.kc.setdefault(i, []).append(k)
        self.vc.setdefault(i, []).append(v)
        K, V = np.stack(self.kc[i]), np.stack(self.vc[i])  # [T, nkv, hd]
        g = self.nq // self.nkv
        out = np.empty((self.nq, hd), np.float32)
        for hq in range(self.nq):
            s = K[:, hq // g, :] @ q[hq] / np.sqrt(hd)
            p = np.exp(s - s.max()); p /= p.sum()
            out[hq] = p @ V[:, hq // g, :]
        out = out * sigmoid(gate)
        return self.w(a_ + "o_proj.weight") @ out.reshape(-1)

    def moe(self, i, h):
        m_ = f"layers.{i}.mlp."
        lg = self.w(m_ + "gate.weight") @ h
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        top = np.argsort(-pr)[: self.topk]
        wt = pr[top] / pr[top].sum()
        y = np.zeros_like(h)
        for e, we in zip(top, wt):
            gu = self.st.rows(self.p + m_ + "experts.gate_up_proj", int(e)) @ h
            n = gu.shape[0] // 2
            y += we * (self.st.rows(self.p + m_ + "experts.down_proj", int(e)) @ (silu(gu[:n]) * gu[n:]))
        s = self.w(m_ + "shared_expert.down_proj.weight") @ (
            silu(self.w(m_ + "shared_expert.gate_proj.weight") @ h) * (self.w(m_ + "shared_expert.up_proj.weight") @ h))
        y += sigmoid(self.w(m_ + "shared_expert_gate.weight") @ h)[0] * s
        return y, top

    def step(self, tok, pos, dump=False):
        x = self.w("embed_tokens.weight")[tok].copy()
        for i in range(self.L):
            h = rms(x, self.w(f"layers.{i}.input_layernorm.weight"), True)
            x = x + (self.attn(i, h, pos) if self.full[i] else self.gdn(i, h))
            if dump:
                print(f"  layer {i:2d} {'full' if self.full[i] else 'gdn '} mix |x|={np.linalg.norm(x):.4f} x[:4]={x[:4]}")
            h = rms(x, self.w(f"layers.{i}.post_attention_layernorm.weight"), True)
            y, top = self.moe(i, h)
            x = x + y
            if dump:
                print(f"  layer {i:2d} {'full' if self.full[i] else 'gdn '} moe |x|={np.linalg.norm(x):.4f} x[:4]={x[:4]} top={sorted(top.tolist())}")
        x = rms(x, self.w("norm.weight"), True)
        return self.st.f32("lm_head.weight") @ x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_DIR", "/tmp/model"))
    ap.add_argument("--prompt-ids", default="248044")
    ap.add_argument("--max-new", type=int, default=4)
    ap.add_argument("--port-logits", default="")
    ap.add_argument("--dump-layers", action="store_true")
    a = ap.parse_args()
    r = Ref(a.model)
    V = r.c["vocab_size"]
    port = None
    if a.port_logits:
        port = np.fromfile(a.port_logits, dtype=np.float32)
        port = port[: port.size // V * V].reshape(-1, V)
        print(f"port logits: {port.shape[0]} position(s)")
    seq = [int(t) for t in a.prompt_ids.split(",")]
    n_prompt, ids, bad = len(seq), [], 0
    for pos in range(n_prompt + a.max_new - 1):
        lg = r.step(seq[pos], pos, a.dump_layers)
        top = int(np.argmax(lg))
        if pos >= n_prompt - 1:
            ids.append(top)
            if pos + 1 >= len(seq):
                seq.append(top)
        line = f"pos {pos}: ref argmax={top} logit={lg[top]:.4f} top5={np.argsort(-lg)[:5].tolist()}"
        if port is not None and pos < port.shape[0]:
            pl = port[pos]
            cos = float(lg @ pl / (np.linalg.norm(lg) * np.linalg.norm(pl) + 1e-30))
            ptop = int(np.argmax(pl))
            line += f" | port argmax={ptop} cos={cos:.6f} max|d|={np.max(np.abs(lg - pl)):.4f}"
            bad += ptop != top
        print(line, flush=True)
    print("ref generated:", ids)
    if port is not None:
        print("positions where the port's argmax differs:", bad)
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

