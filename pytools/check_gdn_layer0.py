#!/usr/bin/env python3
"""check_gdn_layer0.py - scalar numpy reference of layer 0's GDN mixer of the hybrid checkpoint, for the e2e prompt.

Prints, at the last prompt position, the RMS of input_layernorm, in_proj_qkv, in_proj_z and linear_attn.norm (the gated
GDN output norm, k_gdn_gated_norm's module), with q scaled by 1/sqrt(128) once (HF) and twice (the port before d7a3e4c7),
so the port's 'hidden:' value of layer0.linear_attn.norm can be told apart from the implementation's.
usage: check_gdn_layer0.py [MODEL_DIR] [ids,comma,separated]
"""
import json, os, sys
import numpy as np

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/tmp/model"
IDS = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else
       "43300,78626,13642,52922,68761,87793,20643,100767,1900,45116,69644,79913,4592,36936,38456,23454").split(",")]
EPS, LKH, LVH, LD = 1e-6, 16, 32, 128


def index():
    with open(os.path.join(MODEL, "model.safetensors.index.json")) as f:
        return json.load(f)["weight_map"]


WM = index()
HDR = {}


def header(fn):
    if fn not in HDR:
        with open(os.path.join(MODEL, fn), "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            HDR[fn] = (json.loads(f.read(n)), 8 + n)
    return HDR[fn]


def tensor(name, rows=None):
    fn = WM[name]
    h, base = header(fn)
    m = h[name]
    assert m["dtype"] == "BF16", (name, m["dtype"])
    shape = m["shape"]
    b0, b1 = m["data_offsets"]
    mm = np.memmap(os.path.join(MODEL, fn), dtype=np.uint16, mode="r", offset=base + b0, shape=((b1 - b0) // 2,))
    a = mm.reshape(shape)
    if rows is not None:
        a = a[rows]
    return (np.asarray(a, dtype=np.uint32) << 16).view(np.float32)


def rms(a):
    return float(np.sqrt(np.mean(np.square(a.astype(np.float64)))))


def silu(x):
    return x / (1.0 + np.exp(-x))


P = "model.language_model.layers.0."
x = tensor("model.language_model.embed_tokens.weight", IDS)                      # [T, 2048]
w_in = tensor(P + "input_layernorm.weight")
xn = x / np.sqrt(np.mean(x * x, -1, keepdims=True) + EPS) * (1.0 + w_in)
qkv = xn @ tensor(P + "linear_attn.in_proj_qkv.weight").T                        # [T, 8192]
z = xn @ tensor(P + "linear_attn.in_proj_z.weight").T                            # [T, 4096]
a = xn @ tensor(P + "linear_attn.in_proj_a.weight").T                            # [T, 32]
b = xn @ tensor(P + "linear_attn.in_proj_b.weight").T
cw = tensor(P + "linear_attn.conv1d.weight").reshape(-1, 4)                      # [8192, 4]
A_log, dtb = tensor(P + "linear_attn.A_log"), tensor(P + "linear_attn.dt_bias")
nw = tensor(P + "linear_attn.norm.weight")
T = len(IDS)
pad = np.concatenate([np.zeros((3, qkv.shape[1]), np.float32), qkv])
conv = silu(sum(pad[j:j + T] * cw[:, j] for j in range(4)))                      # newest input on tap 3
q = conv[:, :LKH * LD].reshape(T, LKH, LD)
k = conv[:, LKH * LD:2 * LKH * LD].reshape(T, LKH, LD)
v = conv[:, 2 * LKH * LD:].reshape(T, LVH, LD)
l2 = lambda t: t / np.sqrt(np.sum(t * t, -1, keepdims=True) + EPS)
q, k = l2(q), l2(k)
g = -np.exp(A_log) * np.log1p(np.exp(a + dtb))                                   # [T, 32]
beta = 1.0 / (1.0 + np.exp(-b))


def gdn(qscale, pair):
    S = np.zeros((LVH, LD, LD), np.float64)
    o = None
    for t in range(T):
        o = np.zeros((LVH, LD))
        for h in range(LVH):
            kh = pair(h)
            S[h] *= np.exp(g[t, h])
            kv = k[t, kh] @ S[h]
            d = (v[t, h] - kv) * beta[t, h]
            S[h] += np.outer(k[t, kh], d)
            o[h] = (q[t, kh] * qscale) @ S[h]
    zz = z[T - 1].reshape(LVH, LD)
    y = o / np.sqrt(np.mean(o * o, -1, keepdims=True) + EPS) * nw * silu(zz)
    return rms(y)


print("layer0.input_layernorm:%.4g layer0.linear_attn.in_proj_qkv:%.4g layer0.linear_attn.in_proj_z:%.4g"
      % (rms(xn[-1]), rms(qkv[-1]), rms(z[-1])))
s = 1.0 / np.sqrt(LD)
print("layer0.linear_attn.norm: q/sqrt(128) once %.4g | twice (pre-d7a3e4c7 port) %.4g | once, key head h%%16 %.4g"
      % (gdn(s, lambda h: h // 2), gdn(s * s, lambda h: h // 2), gdn(s, lambda h: h % LKH)))
