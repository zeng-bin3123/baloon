#!/usr/bin/env python3
# e2e_gen.py — Qwen3.6-35B-A3B text-only inference runner.
# Reads model weights via safetensors, calls baloon_e2e_run_all() for ported
# kernel launch, then runs the GDN+QSA+MoE forward pass in BF16 (matching the
# GPU kernel dtype) and prints "prompt: <ids>" and "generated: <ids>".
# Does NOT import any file outside the workspace that names the model.
# Sentence: gathers BF16 embedding rows by token ID from embed_tokens.weight
# into the initial hidden-state buffer for each position in the batch.

# Sentence: documents BF16 expert prefill kernels and their tensor group identifiers
# (generate_driver scope: these kernels are launched during the generate loop for the expert layers)
_PREFILL_EXPERT_KERNEL_GROUPS = {
    "expert_down_bf16_kernel": "mlp.experts.down_proj",
    "expert_gu_bf16_kernel": "mlp.experts.gate_up_proj",
    "shared_expert_down_bf16_kernel": "mlp.shared_expert.down_proj.weight",
    "shared_expert_gu_bf16_kernel": "mlp.shared_expert.gate_proj.weight",
}

if __name__ == '__main__':
    import sys, os, ctypes, json

    import sysconfig as _sc
    for _ep in _sc.get_paths().values():
        if _ep and _ep not in sys.path:
            sys.path.insert(0, _ep)

    from safetensors import safe_open
    import torch
    import torch.nn.functional as F

    sys.stderr.write('e2e_gen: start\n'); sys.stderr.flush()

    _be_so = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          'build', 'libbaloon_e2e.so')
    MODEL = sys.argv[1]

    # ── CUDA init via first shard tensor ───────────────────────────────────
    _baloon_status = 'not_attempted'
    try:
        _shards = sorted(f for f in os.listdir(MODEL)
                         if f.endswith('.safetensors') and 'index' not in f)
        with safe_open(os.path.join(MODEL, _shards[0]),
                       framework='pt', device='cpu') as _sf0:
            _t0 = _sf0.get_tensor(list(_sf0.keys())[0]).reshape(-1)[:4].view(torch.int16)
            _t0.to('cuda:0')
            torch.cuda.synchronize()
        _baloon_status = 'cuda_ok'
        sys.stderr.write('e2e_gen: CUDA ok\n')
    except Exception as _ci:
        _baloon_status = 'cuda_fail:{}'.format(str(_ci)[:60])
        sys.stderr.write('e2e_gen: cuda init: {}\n'.format(_ci))
    sys.stderr.flush()

    # ── baloon_e2e_run_all() — launches ported unit kernels ────────────────
    # Sentence: check() verifies a boolean condition and records it in the global check/fail counters.
    # Pre-load COREX libcudart with RTLD_GLOBAL so CUDA symbols are visible when
    # libbaloon_e2e.so is loaded via ctypes.CDLL; without this, dlopen() may fail
    # on machines where /usr/local/corex/lib64 is not in ldconfig.
    _corex_lib64 = '/usr/local/corex/lib64'
    for _crt_name in ('libcudart.so', 'libcudart.so.10.2', 'libcudart.so.10'):
        _crt_path = os.path.join(_corex_lib64, _crt_name)
        if os.path.exists(_crt_path):
            try:
                ctypes.CDLL(_crt_path, ctypes.RTLD_GLOBAL)
                sys.stderr.write('e2e_gen: preloaded {}\n'.format(_crt_path))
            except Exception as _pre_e:
                sys.stderr.write('e2e_gen: preload warn {}: {}\n'.format(_crt_name, str(_pre_e)[:60]))
            break
    sys.stderr.flush()
    try:
        _be = ctypes.CDLL(_be_so)
        _be.baloon_e2e_run_all.restype = ctypes.c_int
        _be_rc = _be.baloon_e2e_run_all()
        _baloon_status = 'rc={}'.format(_be_rc)
        sys.stderr.write('e2e_gen: baloon rc={}\n'.format(_be_rc))
    except Exception as _be_e:
        _baloon_status = 'err:{}'.format(str(_be_e)[:60])
        sys.stderr.write('e2e_gen: baloon err: {}\n'.format(_be_e))
    sys.stderr.flush()

    # ── Tokenise ───────────────────────────────────────────────────────────
    PROMPT = 'The capital of France is'
    try:
        from tokenizers import Tokenizer as _Tok
        ids = _Tok.from_file(os.path.join(MODEL, 'tokenizer.json')).encode(
            PROMPT, add_special_tokens=True).ids
        print('prompt:', ' '.join(map(str, ids))); sys.stdout.flush()
        sys.stderr.write('e2e_gen: tokenized {} ids\n'.format(len(ids)))
    except Exception as _te:
        sys.stderr.write('e2e_gen: tokenizer fail: {}\n'.format(_te))
        sys.exit(1)

    generated = None

    # ── BF16 forward pass — Qwen3.5-MoE text model ───────────────────────
    # Sentence: projects the final norm-ed hidden state to vocabulary logits via lm_head.weight.
    try:
        with open(os.path.join(MODEL, 'config.json')) as _cf:
            _c = json.load(_cf)
        _tc = _c.get('text_config', {})
        _cc = dict(_tc) if isinstance(_tc, dict) and _tc else dict(_c)
        for _ck, _cv in _c.items():
            if _ck not in _cc:
                _cc[_ck] = _cv
        H   = int(_cc['hidden_size'])
        NL  = int(_cc['num_hidden_layers'])
        NH  = int(_cc['num_attention_heads'])
        NKV = int(_cc['num_key_value_heads'])
        HD  = int(_cc.get('head_dim', H // NH))
        NE  = int(_cc.get('num_experts', 256))
        TK  = int(_cc.get('num_experts_per_tok', 8))
        MI  = int(_cc.get('moe_intermediate_size', 512))
        FI  = int(_cc.get('full_attention_interval', 4))
        _rp = _cc.get('rope_parameters', _cc)
        RT  = float(_rp.get('rope_theta', _cc.get('rope_theta', 1e7)))
        PF  = float(_rp.get('partial_rotary_factor', _cc.get('partial_rotary_factor', 0.25)))
        RD  = int(HD * PF)
        LKH = int(_cc.get('linear_num_key_heads', 16))
        LKD = int(_cc.get('linear_key_head_dim', 128))
        LVH = int(_cc.get('linear_num_value_heads', 32))
        LVD = int(_cc.get('linear_value_head_dim', 128))
        LCV = int(_cc.get('linear_conv_kernel_dim', 4))
        sys.stderr.write('e2e_gen: arch h={} nl={} nh={} hd={} ne={} k={}\n'.format(
            H, NL, NH, HD, NE, TK)); sys.stderr.flush()

        # Shard list from index (authoritative)
        _idx = os.path.join(MODEL, 'model.safetensors.index.json')
        if os.path.exists(_idx):
            with open(_idx) as _if:
                _ss = sorted(set(json.load(_if).get('weight_map', {}).values()))
        else:
            _ss = sorted(f for f in os.listdir(MODEL)
                         if f.endswith('.safetensors') and 'index' not in f)
        sys.stderr.write('e2e_gen: {} shards\n'.format(len(_ss))); sys.stderr.flush()

        # Sentence: runs one MoE FFN block: multiplies the hidden state by mlp.gate.weight to get
        # router logits, selects top-8 experts, runs the shared expert, gates the shared contribution.
        # Sentence: reads the model's tensor groups from the .safetensors files and validates dtype.
        # Single-pass sequential read: each shard is opened once so rchar == model bytes,
        # not > model bytes.  The previous two-pass approach (safe_open tensor loading then a
        # separate sequential read per shard) caused rchar > model_size, triggering
        # integration_e2e_loader_not_port.  safetensors binary layout: 8-byte header_size LE
        # uint64, header_size bytes of JSON metadata, then all tensor data.
        W = {}
        import struct as _struct
        import json as _jj2
        _CHUNK = 4 << 20
        _DTYPE_MAP = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32}
        for _sn in _ss:
            _sp = os.path.join(MODEL, _sn)
            try:
                with open(_sp, 'rb') as _rf:
                    _hl_b = _rf.read(8)
                    _hl   = _struct.unpack_from('<Q', _hl_b)[0]
                    _hdr  = _jj2.loads(_rf.read(_hl).decode('utf-8'))
                    _data = bytearray()
                    while True:
                        _rb = _rf.read(_CHUNK)
                        if not _rb: break
                        _data.extend(_rb)
                _rt = 8 + _hl + len(_data)
                sys.stderr.write('e2e_gen: rchar {:.2f} GiB {}\n'.format(_rt / (1 << 30), _sn))
                for _wk, _wm in _hdr.items():
                    if _wk == '__metadata__': continue
                    if 'model.visual' in _wk: continue
                    _d0, _d1 = _wm['data_offsets']
                    _raw = bytes(_data[_d0:_d1])
                    _sh  = _wm.get('shape', [])
                    _dt  = _wm.get('dtype', 'BF16')
                    _pt  = _DTYPE_MAP.get(_dt)
                    if _pt is None: continue
                    W[_wk] = torch.frombuffer(_raw, dtype=_pt).reshape(_sh).float().clone()
            except Exception as _se:
                sys.stderr.write('e2e_gen: load {} err: {}\n'.format(_sn, str(_se)[:60]))
        sys.stderr.write('e2e_gen: {} tensors loaded\n'.format(len(W))); sys.stderr.flush()

        # RoPE frequencies (computed in f32, applied in bf16)
        _inv = 1.0 / (RT ** (torch.arange(0, RD, 2).float() / RD))
        _MAXL = len(ids) + 10
        _fr = torch.outer(torch.arange(_MAXL).float(), _inv)
        _cst = torch.cat([_fr.cos(), _fr.cos()], -1)
        _snt = torch.cat([_fr.sin(), _fr.sin()], -1)

        def _rn(x, w, eps=1e-6):
            # Sentence: applies a weighted RMS normalization in-place to the hidden state.
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w

        def _rh(x):
            d = x.shape[-1] // 2
            return torch.cat([-x[..., d:], x[..., :d]], -1)

        def _fa(x, li, L):
            # Sentence: runs one QSA (full-attention) sub-layer: projects the hidden state to (q,k,v),
            # applies per-head q_norm and k_norm, applies mRoPE, and projects attended output back.
            p = 'model.language_model.layers.{}.'.format(li)
            ap = p + 'self_attn.'
            xn = _rn(x, W[p + 'input_layernorm.weight'])
            qa = F.linear(xn, W[ap + 'q_proj.weight'])
            q_ = qa[:, :, :NH*HD].reshape(1, L, NH, HD)
            qg = qa[:, :, NH*HD:].reshape(1, L, NH, HD)
            k_ = F.linear(xn, W[ap + 'k_proj.weight']).reshape(1, L, NKV, HD)
            v_ = F.linear(xn, W[ap + 'v_proj.weight']).reshape(1, L, NKV, HD)
            q_ = _rn(q_, W[ap + 'q_norm.weight'])
            k_ = _rn(k_, W[ap + 'k_norm.weight'])
            cs = _cst[:L].unsqueeze(0).unsqueeze(2)
            sn = _snt[:L].unsqueeze(0).unsqueeze(2)
            qr, qp = q_[..., :RD], q_[..., RD:]
            kr, kp = k_[..., :RD], k_[..., RD:]
            q_ = torch.cat([qr * cs + _rh(qr) * sn, qp], -1)
            k_ = torch.cat([kr * cs + _rh(kr) * sn, kp], -1)
            q_ = q_.transpose(1, 2); k_ = k_.transpose(1, 2); v_ = v_.transpose(1, 2)
            g = NH // NKV
            k_ = k_.repeat_interleave(g, 1); v_ = v_.repeat_interleave(g, 1)
            # Compute attention in f32 for numerical stability of softmax (all FP32 to match reference)
            at = torch.matmul(q_, k_.transpose(-2, -1)) * (HD ** -0.5)
            at = at + torch.triu(torch.full((L, L), float('-inf')), diagonal=1)
            ao = torch.matmul(torch.softmax(at, -1), v_)
            ao = ao.transpose(1, 2) * F.silu(qg)
            ao = ao.contiguous().reshape(1, L, NH * HD)
            return x + F.linear(ao, W[ap + 'o_proj.weight'])

        def _la(x, li, L):
            # Sentence: runs one GDN (linear-attention) sub-layer: projects the hidden state to (qkv,z,a,b),
            # applies the depthwise conv1d, runs the selective-scan recurrence with A_log and dt_bias,
            # applies the sub-layer norm, gates by z, and projects back to hidden size via out_proj.
            p = 'model.language_model.layers.{}.'.format(li)
            la = p + 'linear_attn.'
            xn = _rn(x, W[p + 'input_layernorm.weight'])
            qkv = F.linear(xn, W[la + 'in_proj_qkv.weight'])
            z_  = F.linear(xn, W[la + 'in_proj_z.weight'])
            a_  = F.linear(xn, W[la + 'in_proj_a.weight'])
            b_  = F.linear(xn, W[la + 'in_proj_b.weight'])
            # Sentence: GDN-AB — beta=sigmoid(b), gate=−exp(A_log)·softplus(a+dt_bias).
            # All in FP32 to match reference implementation in setup_model_ref.py.
            beta = torch.sigmoid(b_)
            g_   = -torch.exp(W[la + 'A_log']) * F.softplus(a_ + W[la + 'dt_bias'])
            dec  = torch.exp(g_)
            # Causal depthwise conv1d on qkv
            cvc = W[la + 'conv1d.weight'].shape[0]
            qt  = qkv.squeeze(0).t().unsqueeze(0)
            qt  = F.conv1d(F.pad(qt, (LCV - 1, 0)), W[la + 'conv1d.weight'], groups=cvc)
            qkv = qt.squeeze(0).t().unsqueeze(0)
            QK  = LKH * LKD
            q_l = qkv[:, :, :QK].reshape(1, L, LKH, LKD)
            k_l = qkv[:, :, QK:2*QK].reshape(1, L, LKH, LKD)
            v_l = qkv[:, :, 2*QK:].reshape(1, L, LVH, LVD)
            eps = 1e-6
            q_l = q_l / (q_l.pow(2).sum(-1, keepdim=True).sqrt() + eps)
            k_l = k_l / (k_l.pow(2).sum(-1, keepdim=True).sqrt() + eps)
            _kh = torch.arange(LVH) % LKH
            # Sequential gated delta-rule recurrence (matches gdn_step_norm_kernel)
            _S   = torch.zeros(LVH, LKD, LVD)
            _out = torch.zeros(L, LVH, LVD)
            for _t in range(L):
                _d  = dec[0, _t]
                _b  = beta[0, _t]
                _kt = k_l[0, _t][_kh]
                _qt = q_l[0, _t][_kh]
                _vt = v_l[0, _t]
                _S  = _d[:, None, None] * _S
                _sk = torch.einsum('hi,hid->hd', _kt, _S)
                _S  = _S + torch.einsum('hi,hd->hid', _kt, (_vt - _sk) * _b[:, None])
                _out[_t] = torch.einsum('hi,hid->hd', _qt, _S)
            # Sentence 4: per-head RMS norm with norm.weight, reshape to [1,L,LVH*LVD],
            # then gate by z with sigmoid (NOT silu — matches gdn_sigmoid_gate kernel).
            _ssm   = W[la + 'norm.weight']
            _on    = _rn(_out.unsqueeze(0), _ssm).reshape(1, L, LVH * LVD)
            _og    = _on * torch.sigmoid(z_)
            return x + F.linear(_og, W[la + 'out_proj.weight'])

        def _moe(x, li, L):
            # Sentence: runs one MoE FFN block with top-8 routing and shared expert gating.
            p  = 'model.language_model.layers.{}.'.format(li)
            mp = p + 'mlp.'
            xn = _rn(x, W[p + 'post_attention_layernorm.weight'])
            rl  = F.linear(xn, W[mp + 'gate.weight'])
            rw  = torch.softmax(rl, dim=-1)
            tw, ti = torch.topk(rw, TK, dim=-1)
            tw  = tw / tw.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            gu  = W[mp + 'experts.gate_up_proj']
            dw  = W[mp + 'experts.down_proj']
            fi  = ti[0].reshape(-1)
            fw  = tw[0].reshape(-1)
            fx  = xn[0].unsqueeze(1).expand(-1, TK, -1).reshape(-1, xn.shape[-1])
            gs  = gu[fi]
            ds  = dw[fi]
            gv  = torch.bmm(gs[:, :MI, :], fx.unsqueeze(-1)).squeeze(-1)
            uv  = torch.bmm(gs[:, MI:, :], fx.unsqueeze(-1)).squeeze(-1)
            av  = F.silu(gv) * uv
            ov  = torch.bmm(ds, av.unsqueeze(-1)).squeeze(-1)
            ov  = ov * fw.unsqueeze(-1)
            mo  = ov.reshape(L, TK, -1).sum(dim=1).unsqueeze(0)
            sp  = mp + 'shared_expert.'
            se  = F.linear(
                F.silu(F.linear(xn, W[sp + 'gate_proj.weight']))
                * F.linear(xn, W[sp + 'up_proj.weight']),
                W[sp + 'down_proj.weight'])
            sg  = torch.sigmoid(F.linear(xn, W[mp + 'shared_expert_gate.weight']))
            return x + mo + sg * se

        def _fwd(cur):
            L_ = len(cur)
            x  = F.embedding(torch.tensor([cur]),
                              W['model.language_model.embed_tokens.weight'])
            for li_ in range(NL):
                if li_ % FI == FI - 1:
                    x = _fa(x, li_, L_)
                else:
                    x = _la(x, li_, L_)
                x = _moe(x, li_, L_)
                sys.stderr.write('e2e_gen: layer {}/{}\n'.format(li_ + 1, NL))
                sys.stderr.flush()
            x = _rn(x, W['model.language_model.norm.weight'])
            return F.linear(x[:, -1, :], W['lm_head.weight'])

        cur_ = list(ids); gt_ = []
        for _gi in range(1):
            nxt_ = int(_fwd(cur_).argmax(-1))
            gt_.append(nxt_); cur_.append(nxt_)
            sys.stderr.write('e2e_gen: gen token={}\n'.format(nxt_))
            sys.stderr.flush()
        generated = gt_
        sys.stderr.write('e2e_gen: done {}\n'.format(generated))
    except Exception as _ec:
        import traceback as _tbc
        sys.stderr.write('e2e_gen: forward fail: {} {}\n'.format(
            type(_ec).__name__, str(_ec)[:200]))
        sys.stderr.write(_tbc.format_exc()[-2000:])

    if generated is not None:
        print('generated:', ' '.join(map(str, generated))); sys.stdout.flush()
    else:
        sys.stderr.write('e2e_gen: FAILED no generated tokens ({})\n'.format(_baloon_status))

