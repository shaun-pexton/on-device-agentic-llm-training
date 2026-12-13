"""Quantize the bf16 Qwen2.5 weights to symmetric integer codes. Save the codes and one scale per group of 128
input channels. GPTQ processes channels without activation-based reordering (act-order).

  python quant/quantize.py --method gptq --c4 C4_SHARD --out OUT_DIR [--bits-map GLOB=BITS,...]

Weight = (code - 8) * scale[row, group] with codes 0..15 at 4 bits; at b bits the zero code is 2^(b-1). Only the 7
linears of every decoder layer are quantized; embeddings (= output layer), norms and biases stay in floating point,
as in Qwen's GPTQ-Int4 file.

The reported checkpoints use GPTQ (true-sequential inside each layer, 1% damping) on C4, with 4 bits everywhere
(--bits) or with planA's --bits-map from planA/alloc.py. The other options were explored and are not used by them:
  --method rtn|fp         round to nearest; fp: no rounding, only the exact transforms, to check the model is unchanged
  --fold A                fold per-input-channel scales s_j = E[x_j^2]^(A/2) into the weights (W -> W diag(s)) and
                          divide them out of the producer (RMSNorm weight, v_proj rows, up_proj rows). A=1 gives
                          every input channel the same RMS, so a +-1 step moves the output equally in every column.
  --perm none|mlp|resid|both
                          reorder channels so each group of 128 holds columns of similar size (exact
                          permutations: MLP neurons per layer; the residual stream globally)
  --rotate                rotate the residual stream by a randomized Hadamard R (RMSNorm gains folded into the
                          next linears first): exact, at the cost of two 1536x1536 rotations at run time (after the
                          embedding, before the final norm), since the embedding is tied to the output layer
  --clip none|grid        per (row, group) search over scale multipliers c in 0.70..1.30 (step 0.05)
  --lam L                 with --clip grid: add L * log(impact / the linear's median)^2 to the relative error, to
                          even out the effect of a step; impact = scale * sqrt(mean H_jj of the group)
  --grid nf|lloyd         non-uniform levels at normal quantiles (as NF4) or fitted per linear (Lloyd-Max), scale =
                          absmax of the group; weight = level[code] * scale, so a +-1 code step is a relative step
  --save-phase            also save each weight's rounding remainder (pre-rounding value / scale minus the rounded
                          value, in code units) to <out>/phase.pt (not read by agentzo)
  --shrink, --row-shrink, --col-shrink, --bits8, --calib mix|task
                          scale multipliers, 8-bit linears and other calibration sets (see --help)
Fold, perm and rotation do not change the bf16 model's function, and fold and perm add no inference cost.
Output: <out>/quant.pt = {"meta", "q": {linear: {"codes" uint8 [out,in], "scales" fp16 [out,in/128], "bits",
                                                 "table" (non-uniform levels only)}},
                          "fp": {param: tensor} (float params that differ from the base model),
                          "perm_resid": LongTensor or None, "rot": rotation matrix or None}
"""
import argparse
import gzip
import json
import math
import os
import random
import time
from pathlib import Path

import torch

GROUP = 128
CODE_ZERO = 8
QMAX = 15


class Stop(Exception):
    pass


def c4_calibration(tok, path, n, seqlen, seed):
    docs = [json.loads(line)["text"] for line in gzip.open(path, "rt")]
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        ids = tok(docs[rng.randrange(len(docs))], add_special_tokens=False).input_ids
        if len(ids) <= seqlen:
            continue
        s = rng.randrange(len(ids) - seqlen)
        out.append(ids[s:s + seqlen])
    return torch.tensor(out)


#### ---- quantizers (codes + scales) ---- ####

def zq(bits):
    """(zero code, largest code) of the symmetric format: 4 bits -> (8, 15), 8 bits -> (128, 255)."""
    return 1 << (bits - 1), (1 << bits) - 1


LEVELS = None  # --grid nf|lloyd: sorted levels in [-1, 1] (2**bits of them), on the GPU; None = uniform grid


def nf_levels(bits, offset=0.9677083):
    """bitsandbytes' NF construction: 2**(b-1) positive and 2**(b-1)-1 negative normal quantiles, plus 0."""
    n = 1 << bits
    pos = torch.special.ndtri(torch.linspace(offset, 0.5, n // 2 + 1, dtype=torch.float64)[:-1])
    neg = -torch.special.ndtri(torch.linspace(offset, 0.5, n // 2, dtype=torch.float64)[:-1])
    v = torch.sort(torch.cat([pos, neg, torch.zeros(1, dtype=torch.float64)])).values
    return (v / v.abs().max()).float()


def lloyd_levels(W, hdiag, bits, iters=25, sample=2_000_000, seed=0):
    """Non-uniform levels for one linear: weighted Lloyd-Max on its group-normalized weights w / max|w|.

    Each weight counts with its input channel's H_jj, the metric GPTQ's error is measured in. Starts from the NF
    levels. The end levels stay at -1 and 1, so the absmax scale never clips."""
    rows, cols = W.shape
    x = (W.float().reshape(rows, cols // GROUP, GROUP) /
         W.float().abs().reshape(rows, cols // GROUP, GROUP).amax(2, keepdim=True).clamp(min=1e-10)).reshape(rows, cols)
    wt = hdiag.float().clamp(min=0)[None].expand(rows, cols)
    g = torch.Generator(device=W.device).manual_seed(seed)
    idx = torch.randint(0, rows * cols, (min(sample, rows * cols),), generator=g, device=W.device)
    x, wt = x.reshape(-1)[idx], wt.reshape(-1)[idx]
    L = nf_levels(bits).to(W.device)
    for _ in range(iters):
        a = torch.bucketize(x, (L[1:] + L[:-1]) / 2)
        num = torch.zeros_like(L).index_add_(0, a, wt * x)
        den = torch.zeros_like(L).index_add_(0, a, wt)
        new = torch.where(den > 0, num / den.clamp(min=1e-30), L)
        new[0], new[-1] = -1.0, 1.0
        L = torch.sort(new).values
    return L


def qval(codes, bits=4):
    """Value of a code in units of its scale."""
    if LEVELS is not None:
        return LEVELS[codes.long()]
    return codes.float() - zq(bits)[0]


def hadamard(n):
    """Hadamard matrix of order 2**k or 12 * 2**k (Paley's order 12 times Sylvester)."""
    if n & (n - 1) == 0:
        H = torch.ones(1, 1, dtype=torch.float64)
        while H.shape[0] < n:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        return H
    assert n % 12 == 0 and (n // 12) & (n // 12 - 1) == 0, n
    res = {1, 3, 4, 5, 9}  # quadratic residues mod 11
    chi = lambda x: 0 if x % 11 == 0 else (1 if x % 11 in res else -1)
    Q = torch.tensor([[chi(j - i) for j in range(11)] for i in range(11)], dtype=torch.float64)
    S = torch.zeros(12, 12, dtype=torch.float64)
    S[0, 1:], S[1:, 0], S[1:, 1:] = 1, -1, Q
    H12 = torch.eye(12, dtype=torch.float64) + S
    assert torch.equal(H12 @ H12.T, 12 * torch.eye(12, dtype=torch.float64))
    return torch.kron(H12, hadamard(n // 12))


def random_hadamard(n, seed):
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (n,), generator=g).double() * 2 - 1
    R = (signs[:, None] * hadamard(n)) / math.sqrt(n)
    assert torch.allclose(R @ R.T, torch.eye(n, dtype=torch.float64), atol=1e-10)
    return R.float()


def install_rotation(model, R):
    """Hidden states run rotated (h R): rotate after the embedding, un-rotate before the final norm."""
    R = R.to(model.device, torch.float32)
    h1 = model.model.embed_tokens.register_forward_hook(lambda m, i, o: (o.float() @ R).to(o.dtype))
    h2 = model.model.norm.register_forward_pre_hook(lambda m, a: ((a[0].float() @ R.T).to(a[0].dtype),) + tuple(a[1:]))
    return h1, h2


def rotate_residual(model, R):
    """Fold every decoder RMSNorm gain into the linears that read it, then W -> W R for readers of the residual
    stream (q, k, v, gate, up) and W -> R^T W for writers (o, down). Exact in real arithmetic."""
    R = R.to(model.device, torch.float32)
    with torch.no_grad():
        for layer in model.model.layers:
            for norm, lins in ((layer.input_layernorm, (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj)),
                               (layer.post_attention_layernorm, (layer.mlp.gate_proj, layer.mlp.up_proj))):
                g = norm.weight.float()
                for lin in lins:
                    lin.weight.data = ((lin.weight.float() * g[None]) @ R).to(lin.weight.dtype)
                norm.weight.data.fill_(1.0)
            for lin in (layer.self_attn.o_proj, layer.mlp.down_proj):
                assert lin.bias is None
                lin.weight.data = (R.T @ lin.weight.float()).to(lin.weight.dtype)


SHRINK = 1.0  # --shrink: every scale times this (finer steps, the largest weights clipped)
COL_SHRINK = (0.0, 1.0)  # --col-shrink FRAC,C: groups in the first FRAC of the input channels get scale times C


def sym_scale(w, bits=4):
    """GPTQ's symmetric parameters for a [rows, cols] block: scale = max|w| / 7.5 (4 bits), zero code 8.
    Non-uniform grid: scale = max|w| (levels span [-1, 1])."""
    if LEVELS is not None:
        return w.abs().amax(1).clamp(min=1e-10)
    return (w.abs().amax(1) / (zq(bits)[0] - 0.5)).clamp(min=1e-10)


def round_codes(w, scale, bits=4):
    if LEVELS is not None:
        mids = (LEVELS[1:] + LEVELS[:-1]) / 2
        return torch.bucketize((w / scale[:, None]).contiguous(), mids).float()
    zero, qmax = zq(bits)
    return (torch.round(w / scale[:, None]) + zero).clamp(0, qmax)


def choose_scale(wg, hdiag, scale0, clip, lam, median_impact, bits=4):
    """Per-row scale for one group: default, or grid search over c * default."""
    if clip == "none":
        return scale0
    cs = torch.arange(0.70, 1.3001, 0.05, device=wg.device)
    errs = []
    for c in cs:
        s = scale0 * c
        q = qval(round_codes(wg, s, bits), bits) * s[:, None]
        errs.append(((wg - q) ** 2 * hdiag[None]).sum(1))
    errs = torch.stack(errs)  # [ncand, rows]
    obj = errs / errs[int(torch.argmin((cs - 1).abs()))].clamp(min=1e-20)
    if lam > 0:
        impact = cs[:, None] * scale0[None] * hdiag.mean().sqrt()
        obj = obj + lam * torch.log(impact / median_impact) ** 2
    best = torch.argmin(obj, 0)
    return scale0 * cs[best]


def gptq(W, H, clip="none", lam=0.0, bits=4, rowmult=None, blocksize=128, percdamp=0.01):
    """GPTQ without act-order. Returns codes [out,in] (uint8) and scales [out, in/GROUP] (float32).

    With --save-phase, gptq.last_phase holds the rounding remainders of the last call."""
    W = W.float().clone()
    H = H.float().clone()
    rows, cols = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    hdiag = torch.diag(H).clone()
    median_impact = None
    if lam > 0:
        imp = sym_scale(W.reshape(rows * (cols // GROUP), GROUP)).reshape(rows, cols // GROUP)
        imp = imp * hdiag.reshape(cols // GROUP, GROUP).mean(1).sqrt()[None]
        median_impact = imp.median()
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(cols, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    codes = torch.zeros(rows, cols, dtype=torch.uint8, device=W.device)
    scales = torch.zeros(rows, cols // GROUP, device=W.device)
    phase = torch.zeros(rows, cols, dtype=torch.float16, device=W.device) if SAVE_PHASE else None
    scale = None
    mult = SHRINK * (rowmult if rowmult is not None else 1.0)
    first = int(COL_SHRINK[0] * cols)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % GROUP == 0:
                wg = torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :GROUP]
                gm = COL_SHRINK[1] if col < first else 1.0
                scale = choose_scale(wg, hdiag[col:col + GROUP], sym_scale(wg, bits) * mult * gm, clip, lam, median_impact, bits)
                scales[:, col // GROUP] = scale
            w = W1[:, i]
            q = round_codes(w[:, None], scale, bits)[:, 0]
            codes[:, col] = q.to(torch.uint8)
            if phase is not None:
                phase[:, col] = (w / scale - qval(q, bits)).clamp(-1.5, 1.5).half()
            err = (w - qval(q, bits) * scale) / Hinv1[i, i]
            W1[:, i:] -= err[:, None] @ Hinv1[i, i:][None]
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    gptq.last_phase = phase
    return codes, scales


def rtn(W, H=None, clip="none", lam=0.0, bits=4, rowmult=None):
    W = W.float()
    rows, cols = W.shape
    codes = torch.zeros(rows, cols, dtype=torch.uint8, device=W.device)
    scales = torch.zeros(rows, cols // GROUP, device=W.device)
    hd = torch.diag(H).float() if H is not None else torch.ones(cols, device=W.device)
    median_impact = None
    if lam > 0:
        imp = sym_scale(W.reshape(-1, GROUP)).reshape(rows, -1) * hd.reshape(-1, GROUP).mean(1).sqrt()[None]
        median_impact = imp.median()
    for g in range(cols // GROUP):
        wg = W[:, g * GROUP:(g + 1) * GROUP]
        mult = SHRINK * (rowmult if rowmult is not None else 1.0)
        s = choose_scale(wg, hd[g * GROUP:(g + 1) * GROUP], sym_scale(wg, bits) * mult, clip, lam, median_impact, bits)
        scales[:, g] = s
        codes[:, g * GROUP:(g + 1) * GROUP] = round_codes(wg, s, bits).to(torch.uint8)
    return codes, scales


def dequant(codes, scales, bits=4):
    return qval(codes, bits) * scales.repeat_interleave(GROUP, 1)


def row_sensitivity(model, batches):
    """Per output row of every decoder linear: mean over tokens of (dloss/dy_i)^2 (bf16 model, before rounding)."""
    G, hooks = {}, []
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and ".layers." in n:
            def bh(mod, gin, gout, n=n):
                g = gout[0].reshape(-1, gout[0].shape[-1]).float()
                e = G.setdefault(n, [0, 0])
                e[0] = e[0] + (g * g).sum(0)
                e[1] += g.shape[0]
            hooks.append(m.register_full_backward_hook(bh))
    req = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    model.model.embed_tokens.weight.requires_grad_(True)
    for ids, lab in batches:
        logits = model(input_ids=ids, use_cache=False).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), lab[:, 1:].reshape(-1),
                                                 ignore_index=-100)
        loss.backward()
        model.zero_grad(set_to_none=True)
    for h in hooks:
        h.remove()
    for p, r in req.items():
        p.requires_grad_(r)
    return {n: v[0] / v[1] for n, v in G.items()}


def task_sequences(tok, seqlen):
    """Countdown train problems (the first 200) with their reference answers, packed into seqlen-token sequences.

    Also returns the (prompt ids, target ids) of every problem, for the task loss."""
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parent))
    from hfbackend import CountdownLoglik
    task = CountdownLoglik(tok)
    stream, exs = [], []
    for e in task.examples("train"):
        p, t = task.to_input(e)
        stream += list(p) + list(t) + [tok.eos_token_id]
        exs.append((p, t))
    reps = []
    while len(reps) * seqlen < len(stream):
        reps.append(stream[len(reps) * seqlen:(len(reps) + 1) * seqlen])
    reps = [r for r in reps if len(r) == seqlen]
    return torch.tensor(reps), exs


#### ---- model plumbing ---- ####

def collect_H(model, calib, layer_idx, module, bs):
    """E[x x^T] of `module`'s input at decoder layer `layer_idx` (earlier layers as currently set)."""
    layers = model.model.layers
    st = {"H": None, "n": 0}

    def hook(mod, inp, out):
        x = inp[0].reshape(-1, inp[0].shape[-1]).float()
        st["H"] = x.T @ x if st["H"] is None else st["H"] + x.T @ x
        st["n"] += x.shape[0]

    def stop(mod, inp, out):
        raise Stop

    hs = [module.register_forward_hook(hook), layers[layer_idx].register_forward_hook(stop)]
    with torch.no_grad():
        for s in range(0, len(calib), bs):
            try:
                model.model(input_ids=calib[s:s + bs].to(model.device), use_cache=False)
            except Stop:
                pass
    for h in hs:
        h.remove()
    return st["H"] / st["n"]


SAVE_PHASE = False  # --save-phase
FOLD_CAP = 0.0  # set from --fold-cap: s is clipped to [median / cap, median * cap] (0 = no clipping)


def fold_vector(hdiag, alpha):
    s = hdiag.clamp(min=hdiag.median() * 1e-4).pow(alpha / 2)
    if FOLD_CAP > 0:
        m = s.median()
        s = s.clamp(min=m / FOLD_CAP, max=m * FOLD_CAP)
    return s / torch.exp(torch.log(s).mean())


def bf16_input_rms(model, calib, bs):
    """E[x_j^2] of the inputs of q_proj and gate_proj at every layer, on the unquantized model (one pass)."""
    stats = {}
    hs = []
    for li, layer in enumerate(model.model.layers):
        for key, mod in (("attn", layer.self_attn.q_proj), ("mlp", layer.mlp.gate_proj)):
            def hook(m, inp, out, k=(li, key)):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                st = stats.setdefault(k, [0, 0])
                st[0] = st[0] + (x * x).sum(0)
                st[1] += x.shape[0]
            hs.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        for s in range(0, len(calib), bs):
            model.model(input_ids=calib[s:s + bs].to(model.device), use_cache=False)
    for h in hs:
        h.remove()
    return {k: v[0] / v[1] for k, v in stats.items()}


def permute_residual(model, perm):
    """Reorder the hidden dimension everywhere (exact)."""
    with torch.no_grad():
        model.model.embed_tokens.weight.data = model.model.embed_tokens.weight.data[:, perm].contiguous()
        if not model.config.tie_word_embeddings:
            model.lm_head.weight.data = model.lm_head.weight.data[:, perm].contiguous()
        model.model.norm.weight.data = model.model.norm.weight.data[perm].contiguous()
        for layer in model.model.layers:
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.weight.data = norm.weight.data[perm].contiguous()
            for lin in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                        layer.mlp.gate_proj, layer.mlp.up_proj):
                lin.weight.data = lin.weight.data[:, perm].contiguous()
            for lin in (layer.self_attn.o_proj, layer.mlp.down_proj):
                lin.weight.data = lin.weight.data[perm].contiguous()
                if lin.bias is not None:
                    lin.bias.data = lin.bias.data[perm].contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["rtn", "gptq", "fp"], default="gptq",
                    help="fp: no rounding, only the exact transforms; checks the model is unchanged")
    ap.add_argument("--fold", type=float, default=0.0)
    ap.add_argument("--fold-cap", type=float, default=0.0,
                    help="clip fold scales to within this factor of their median (keeps a few massive-activation "
                         "channels from inflating their group's scale)")
    ap.add_argument("--fold-sites", default="qkv,o,gateup,down", help="which linears' inputs to fold")
    ap.add_argument("--perm", choices=["none", "mlp", "resid", "both"], default="none")
    ap.add_argument("--clip", choices=["none", "grid"], default="none")
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--c4", required=True,
                    help="C4 calibration shard (allenai/c4 en/c4-train.00000-of-01024.json.gz)")
    ap.add_argument("--calib", choices=["c4", "mix", "task"], default="c4",
                    help="task: a quarter of the sequences are Countdown train problems with their reference answers")
    ap.add_argument("--shrink", type=float, default=1.0, help="multiply every scale (finer steps, top weights clipped)")
    ap.add_argument("--row-shrink", type=float, default=0.0,
                    help="beta: per output row, scale times (G_i / median G)^(-beta/2), G = row sensitivity "
                         "(beta 1 = equal loss effect of a step in every row), clamped to --row-clamp")
    ap.add_argument("--row-sens", choices=["c4", "task"], default="c4")
    ap.add_argument("--col-shrink", default="0,1", help="FRAC,C: scale times C for groups in the first FRAC of input "
                    "channels (with --perm these are the largest channels)")
    ap.add_argument("--row-clamp", default="0.6,1.4")
    ap.add_argument("--bits8", default="", help="comma-separated globs of linears stored with 8 bits")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--bits-map", default="", help="comma-separated GLOB=BITS, first match wins (before --bits8 / --bits)")
    ap.add_argument("--grid", choices=["uniform", "nf", "lloyd"], default="uniform",
                    help="lloyd: per-linear levels fitted to that linear's weights (weighted by H_jj)")
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--rot-seed", type=int, default=0)
    ap.add_argument("--save-phase", action="store_true")
    ap.add_argument("--chat-calib", help="with --calib mix: a tensor of chat-format token sequences")
    ap.add_argument("--nsamples", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-layers", type=int, default=0, help="debug: stop after this many layers")
    a = ap.parse_args()
    global FOLD_CAP, SHRINK, COL_SHRINK, LEVELS, SAVE_PHASE
    FOLD_CAP, SHRINK, SAVE_PHASE = a.fold_cap, a.shrink, a.save_phase
    if a.grid in ("nf", "lloyd"):
        assert not a.bits8, "one grid for every linear"
        LEVELS = nf_levels(a.bits).cuda()
    if a.save_phase:
        assert a.method == "gptq" and a.perm == "none" and a.fold == 0, "phase is kept for plain GPTQ (+ rotation) only"
    assert not (a.rotate and a.perm in ("resid", "both")), "rotation and residual permutation do not mix"
    COL_SHRINK = tuple(float(x) for x in a.col_shrink.split(","))
    out = Path(a.out)
    if (out / "quant.pt").exists():
        print("exists:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    base = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if a.calib == "mix":  # up to half chat-format sequences (--chat-calib), the rest C4
        chat = torch.load(a.chat_calib)[: a.nsamples // 2, : a.seqlen]
        calib = torch.cat([c4_calibration(tok, a.c4, a.nsamples - len(chat), a.seqlen, a.seed), chat])
    elif a.calib == "task":
        tseq, _ = task_sequences(tok, a.seqlen)
        n_t = a.nsamples // 4
        tseq = tseq[torch.arange(n_t) % len(tseq)]
        calib = torch.cat([c4_calibration(tok, a.c4, a.nsamples - n_t, a.seqlen, a.seed), tseq])
    else:
        calib = c4_calibration(tok, a.c4, a.nsamples, a.seqlen, a.seed)
    cfg = model.config
    n_heads, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = cfg.hidden_size // n_heads
    quantize = {"gptq": gptq, "rtn": rtn, "fp": lambda W, H, clip, lam, bits=4, rowmult=None: (None, None)}[a.method]
    import fnmatch
    bits8 = [g for g in a.bits8.split(",") if g]
    bmap = [(g.rsplit("=", 1)[0], int(g.rsplit("=", 1)[1])) for g in a.bits_map.split(",") if g]

    def bits_of(name):
        for g, b in bmap:
            if fnmatch.fnmatch(name, g):
                return b
        return 8 if any(fnmatch.fnmatch(name, g) for g in bits8) else a.bits
    rot = None
    if a.rotate:
        rot = random_hadamard(cfg.hidden_size, a.rot_seed)
        rotate_residual(model, rot)
        install_rotation(model, rot)

    perm_resid = None
    if a.perm in ("resid", "both"):
        rms = bf16_input_rms(model, calib, a.bs)
        keys = []
        for li, layer in enumerate(model.model.layers):
            for key, lins in (("attn", (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj)),
                              ("mlp", (layer.mlp.gate_proj, layer.mlp.up_proj))):
                folded = a.fold > 0 and {"attn": "qkv", "mlp": "gateup"}[key] in a.fold_sites.split(",")
                s = fold_vector(rms[(li, key)], a.fold) if folded else torch.ones_like(rms[(li, key)])
                for lin in lins:
                    colmax = (lin.weight.float().abs() * s[None]).amax(0)
                    keys.append(torch.log(colmax / colmax.median()))
        perm_resid = torch.argsort(torch.stack(keys).mean(0), descending=True).cpu()
        permute_residual(model, perm_resid.to(model.device))

    rowmults = {}
    if a.row_shrink > 0:
        if a.row_sens == "task":
            _, exs = task_sequences(tok, a.seqlen)
            bat = []
            for i in range(0, len(exs), 16):
                chunk = exs[i:i + 16]
                L = max(len(p) + len(t) for p, t in chunk)
                ids = torch.full((len(chunk), L), tok.pad_token_id or 0, dtype=torch.long)
                lab = torch.full_like(ids, -100)
                for j, (p, t) in enumerate(chunk):
                    ids[j, :len(p) + len(t)] = torch.tensor(list(p) + list(t))
                    lab[j, len(p):len(p) + len(t)] = torch.tensor(list(t))
                bat.append((ids.cuda(), lab.cuda()))
        else:
            bat = [(calib[i:i + 2].cuda(), calib[i:i + 2].cuda()) for i in range(0, 16, 2)]
        G = row_sensitivity(model, bat)
        lo, hi = (float(x) for x in a.row_clamp.split(","))
        for n, g in G.items():
            m = (g.clamp(min=1e-30) / g.median()).pow(-a.row_shrink / 2).clamp(lo, hi)
            rowmults[n] = m / m.median()
        print("row multipliers ready", flush=True)

    def qz(full, W, H):
        global COL_SHRINK, LEVELS
        b = bits_of(full)
        if a.grid == "lloyd":
            LEVELS = lloyd_levels(W, torch.diag(H), b, seed=a.seed)
        keep = COL_SHRINK
        if full.endswith("o_proj"):  # its inputs (head dims) are not sorted by --perm, so --col-shrink does not apply
            COL_SHRINK = (0.0, 1.0)
        codes, scales = quantize(W, H, a.clip, a.lam, bits=b, rowmult=rowmults.get(full))
        COL_SHRINK = keep
        return codes, scales, b

    q = {}
    info = {}
    phases = {}
    for li, layer in enumerate(model.model.layers):
        if a.max_layers and li >= a.max_layers:
            break
        at, mlp = layer.self_attn, layer.mlp
        lname = f"model.layers.{li}"

        def put(name, lin, codes, scales, bits=4):
            if codes is None:
                return
            q[f"{lname}.{name}"] = {"codes": codes.cpu(), "scales": scales.half().cpu(), "bits": bits}
            if LEVELS is not None:
                q[f"{lname}.{name}"]["table"] = LEVELS.cpu()
            if SAVE_PHASE:
                phases[f"{lname}.{name}"] = gptq.last_phase.cpu()
            lin.weight.data = dequant(codes, scales.half().float(), bits).to(lin.weight.dtype)

        # q, k, v (input: input_layernorm output)
        sites = set(a.fold_sites.split(","))
        H = collect_H(model, calib, li, at.q_proj, a.bs)
        if a.fold > 0 and "qkv" in sites:
            s = fold_vector(torch.diag(H), a.fold)
            layer.input_layernorm.weight.data = (layer.input_layernorm.weight.float() / s).to(torch.bfloat16)
            for lin in (at.q_proj, at.k_proj, at.v_proj):
                lin.weight.data = (lin.weight.float() * s[None]).to(torch.bfloat16)
            H = H / (s[:, None] * s[None])
        for name, lin in (("self_attn.q_proj", at.q_proj), ("self_attn.k_proj", at.k_proj), ("self_attn.v_proj", at.v_proj)):
            put(name, lin, *qz(f"{lname}.{name}", lin.weight.data, H))

        # o_proj (input: attention output, head-major); fold shared per (kv head, dim) into v_proj rows
        H = collect_H(model, calib, li, at.o_proj, a.bs)
        if a.fold > 0 and "o" in sites:
            d = torch.diag(H).reshape(n_heads, head_dim)
            per_kv = d.reshape(n_kv, n_heads // n_kv, head_dim).mean(1)  # [n_kv, head_dim]
            t_kv = fold_vector(per_kv.reshape(-1), a.fold).reshape(n_kv, head_dim)
            t = t_kv.repeat_interleave(n_heads // n_kv, 0).reshape(-1)  # per o_proj input column
            vq = q.get(f"{lname}.self_attn.v_proj")
            if vq is not None:
                vq["scales"] = (vq["scales"].float() / t_kv.reshape(-1, 1).cpu()).half()
                at.v_proj.weight.data = dequant(vq["codes"].to(model.device), vq["scales"].to(model.device).float(), vq["bits"]).to(torch.bfloat16)
            else:
                at.v_proj.weight.data = (at.v_proj.weight.float() / t_kv.reshape(-1, 1)).to(torch.bfloat16)
            at.v_proj.bias.data = (at.v_proj.bias.float() / t_kv.reshape(-1)).to(torch.bfloat16)
            at.o_proj.weight.data = (at.o_proj.weight.float() * t[None]).to(torch.bfloat16)
            H = H / (t[:, None] * t[None])
        put("self_attn.o_proj", at.o_proj, *qz(f"{lname}.self_attn.o_proj", at.o_proj.weight.data, H))

        # gate, up (input: post_attention_layernorm output)
        H = collect_H(model, calib, li, mlp.gate_proj, a.bs)
        if a.fold > 0 and "gateup" in sites:
            s = fold_vector(torch.diag(H), a.fold)
            layer.post_attention_layernorm.weight.data = (layer.post_attention_layernorm.weight.float() / s).to(torch.bfloat16)
            for lin in (mlp.gate_proj, mlp.up_proj):
                lin.weight.data = (lin.weight.float() * s[None]).to(torch.bfloat16)
            H = H / (s[:, None] * s[None])
        for name, lin in (("mlp.gate_proj", mlp.gate_proj), ("mlp.up_proj", mlp.up_proj)):
            put(name, lin, *qz(f"{lname}.{name}", lin.weight.data, H))

        # down (input: silu(gate) * up); optional neuron permutation, fold into up_proj rows
        H = collect_H(model, calib, li, mlp.down_proj, a.bs)
        fold_down = a.fold > 0 and "down" in sites
        s = fold_vector(torch.diag(H), a.fold) if fold_down else torch.ones(H.shape[0], device=H.device)
        if a.perm in ("mlp", "both"):
            colmax = (mlp.down_proj.weight.float().abs() * s[None]).amax(0)
            p = torch.argsort(colmax, descending=True)
            for nm, lin in (("mlp.gate_proj", mlp.gate_proj), ("mlp.up_proj", mlp.up_proj)):
                e = q.get(f"{lname}.{nm}")
                if e is not None:
                    e["codes"], e["scales"] = e["codes"][p.cpu()].contiguous(), e["scales"][p.cpu()].contiguous()
                lin.weight.data = lin.weight.data[p].contiguous()
            mlp.down_proj.weight.data = mlp.down_proj.weight.data[:, p].contiguous()
            H, s = H[p][:, p], s[p]
        if fold_down:
            uq = q.get(f"{lname}.mlp.up_proj")
            if uq is not None:
                uq["scales"] = (uq["scales"].float() / s[:, None].cpu()).half()
                mlp.up_proj.weight.data = dequant(uq["codes"].to(model.device), uq["scales"].to(model.device).float(), uq["bits"]).to(torch.bfloat16)
            else:
                mlp.up_proj.weight.data = (mlp.up_proj.weight.float() / s[:, None]).to(torch.bfloat16)
            mlp.down_proj.weight.data = (mlp.down_proj.weight.float() * s[None]).to(torch.bfloat16)
            H = H / (s[:, None] * s[None])
        put("mlp.down_proj", mlp.down_proj, *qz(f"{lname}.mlp.down_proj", mlp.down_proj.weight.data, H))
        info[li] = round(time.time() - t0, 1)
        print(f"layer {li} done at {info[li]} s", flush=True)

    if a.method == "fp":
        from transformers import AutoModelForCausalLM as M
        ref = M.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
        ids = calib[:4, :512].cuda()
        with torch.no_grad():
            l1 = model(input_ids=ids).logits.float()
            l0 = ref(input_ids=ids).logits.float()
        lab = ids[:, 1:].reshape(-1)
        nll = lambda l: float(torch.nn.functional.cross_entropy(l[:, :-1].reshape(-1, l.shape[-1]), lab))
        print("CHECK max|dlogit|", float((l1 - l0).abs().max()), "nll ref", nll(l0), "nll transformed", nll(l1),
              "argmax agree", float((l1.argmax(-1) == l0.argmax(-1)).float().mean()))
        return
    sd = model.state_dict()
    fp = {}
    for k, v in sd.items():
        lin = k.rsplit(".", 1)[0]
        if lin in q and k.endswith(".weight"):
            continue
        if k not in base or base[k].shape != v.shape or not torch.equal(base[k], v):
            fp[k] = v.detach().cpu()
    meta = vars(a) | {"seconds": round(time.time() - t0, 1)}
    if phases:
        torch.save(phases, out / "phase.pt")
    torch.save({"meta": meta, "q": q, "fp": fp, "perm_resid": perm_resid, "rot": rot}, out / "quant.pt.tmp")
    os.replace(out / "quant.pt.tmp", out / "quant.pt")
    print("saved", out, meta["seconds"], "s;", len(q), "linears,", len(fp), "float params changed")


if __name__ == "__main__":
    main()
