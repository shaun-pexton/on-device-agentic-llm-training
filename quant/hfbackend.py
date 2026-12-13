"""Load a quantize.py output (quant.pt) into a plain Hugging Face model, wrapped as an agentzo likelihood-scoring
Backend. export_bf16.py uses it to save the dequantized checkpoint, and quantize.py uses CountdownLoglik for its
task calibration options.

Each quantized linear keeps its integer codes [out, in] (uint8) and fp16 scales [out, in/128] on the GPU; the
linear's bf16 weight is rebuilt from them whenever the engine writes codes. Groups are the HF linears
("model.layers.3.mlp.down_proj"), so q/k/v and gate/up are separate groups (vLLM fuses them).

Tasks in "loglik" mode only (one forward pass per example): generation through HF is too slow for training.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentzo.qes import QESEngine  # noqa: E402
from agentzo.runtime import Backend  # noqa: E402

GROUP = 128


class HFStore:
    def __init__(self, linears: dict, codes: dict, scales: dict, bits: dict | None = None, tables: dict | None = None):
        self.linears, self.codes, self.sc = linears, codes, scales
        self._bits = bits or {}
        self.tables = tables or {}

    def _refresh(self, name):
        w = code_values(self.codes[name], self.bits(name), self.tables.get(name)) * \
            self.sc[name].float().repeat_interleave(GROUP, 1)
        self.linears[name].weight.data.copy_(w.to(self.linears[name].weight.dtype))

    def names(self):
        return list(self.codes)

    def shape(self, name):
        return list(self.codes[name].shape)

    def index(self, name, rows, cols):
        t = self.codes[name]
        return torch.arange(t.numel(), device=t.device).view(t.shape)[rows[0]:rows[1], cols[0]:cols[1]]

    def mask(self, name, row_mask, col_mask):
        t = self.codes[name]
        out = torch.ones(t.shape, dtype=torch.bool, device=t.device)
        if row_mask is not None:
            out &= row_mask.to(t.device)[:, None]
        if col_mask is not None:
            out &= col_mask.to(t.device)[None, :]
        return out

    def scales(self, name):
        return self.sc[name].float()

    def bits(self, name):
        return self._bits.get(name, 4)

    def read(self, name):
        return self.codes[name]

    def write(self, name, codes):
        self.codes[name].copy_(codes.to(self.codes[name].dtype))
        self._refresh(name)

    def snapshot(self, name):
        return self.codes[name].clone()

    def load(self, name, snap):
        self.codes[name].copy_(snap)
        self._refresh(name)


def code_values(codes, bits, table=None):
    """A code's value in units of its scale: level[code] on a non-uniform grid, else code - 2**(bits-1)."""
    if table is not None:
        return table[codes.long()]
    return codes.float() - float(1 << (bits - 1))


def load_quantized(quant_path, base="Qwen/Qwen2.5-1.5B-Instruct", device="cuda"):
    """HF model whose quantized linears hold the dequantized codes; returns (model, tokenizer, codes, scales).
    Also sets load_quantized.bits / .tables; a rotated quantization gets its two rotation hooks installed."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).to(device).eval()
    codes, scales, bits, tables = {}, {}, {}, {}
    if quant_path:
        blob = torch.load(Path(quant_path) / "quant.pt", map_location="cpu", weights_only=False)
        sd = model.state_dict()
        with torch.no_grad():
            for k, v in blob["fp"].items():
                sd[k].copy_(v.to(sd[k].dtype))
        mods = dict(model.named_modules())
        for name, e in blob["q"].items():
            codes[name] = e["codes"].to(device)
            scales[name] = e["scales"].to(device)
            bits[name] = e.get("bits", 4)
            if e.get("table") is not None:
                tables[name] = e["table"].float().to(device)
            w = code_values(codes[name], bits[name], tables.get(name)) * scales[name].float().repeat_interleave(GROUP, 1)
            mods[name].weight.data.copy_(w.to(torch.bfloat16))
        if blob.get("rot") is not None:
            from quantize import install_rotation
            install_rotation(model, blob["rot"])
    load_quantized.bits, load_quantized.tables = bits, tables
    return model, tok, codes, scales


class HFQuantBackend(Backend):
    def __init__(self, quant_path, base="Qwen/Qwen2.5-1.5B-Instruct", batch_size=32):
        self.model, self.tokenizer, codes, scales = load_quantized(quant_path, base)
        mods = dict(self.model.named_modules())
        self.store = HFStore({n: mods[n] for n in codes}, codes, scales, dict(load_quantized.bits),
                             dict(load_quantized.tables))
        self._engine = QESEngine(self.store)
        self.batch_size = batch_size

    def engine(self, method, **kwargs):
        return getattr(self._engine, method)(**kwargs)

    def run(self, inputs):
        raise NotImplementedError("HFQuantBackend scores likelihoods only")

    @torch.no_grad()
    def loglik(self, requests):
        out, n_tok = [], 0
        pad = self.tokenizer.pad_token_id or 0
        for s in range(0, len(requests), self.batch_size):
            chunk = requests[s:s + self.batch_size]
            seqs = [list(p) + list(t) for p, t in chunk]
            L = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), L), pad, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for i, x in enumerate(seqs):
                ids[i, :len(x)] = torch.tensor(x)
                att[i, :len(x)] = 1
            ids, att = ids.cuda(), att.cuda()
            hidden = self.model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            # the output layer only where a target token is predicted (the full logits would be ~8 GB)
            rows, pos = [], []
            for i, (p, t) in enumerate(chunk):
                rows += [i] * len(t)
                pos += list(range(len(p) - 1, len(p) + len(t) - 1))
            rows_t = torch.tensor(rows, device=ids.device)
            pos_t = torch.tensor(pos, device=ids.device)
            logp = torch.log_softmax(self.model.lm_head(hidden[rows_t, pos_t]).float(), -1)
            tgt_all = ids[rows_t, pos_t + 1]
            lp_all = logp.gather(-1, tgt_all[:, None])[:, 0]
            hit_all = logp.argmax(-1) == tgt_all
            k = 0
            for i, (p, t) in enumerate(chunk):
                lp, hit = lp_all[k:k + len(t)], hit_all[k:k + len(t)]
                k += len(t)
                out.append({"logprob": float(lp.mean()), "match": bool(hit.all())})
            n_tok += sum(len(x) for x in seqs)
        return out, n_tok

    def memory(self):
        return torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()

    def reset_peak(self):
        torch.cuda.reset_peak_memory_stats()

    def device(self):
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        return f"{p.name}, {p.multi_processor_count} SMs, torch {torch.__version__}"


class CountdownLoglik:
    """Countdown as a likelihood task: the reference equation as the assistant's answer.

    Prompt = the original QES system and user messages (chat template) + the response prefix its scorer uses
    ("Let me solve this step by step.\\n<think>"). Target = " {solution} = {target} </think>\\n<answer> {solution}
    </answer>". Reward = mean log-probability per target token; "correct" = greedy decoding would write the
    target exactly. Splits: train = the first 200 problems (agentzo's train split), val = the next 200, test = the
    next 400.
    """

    mode = "loglik"

    def __init__(self, tokenizer, n_train=200, n_val=200, n_test=400):
        import json

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "qes"))
        from countdown.countdown_prompts import RESPONSE_PROMPT, SYSTEM_MESSAGE, USER_TEMPLATE

        data = json.loads((Path(__file__).resolve().parents[1] / "third_party/qes/data/countdown.json").read_text())
        self._splits = {"train": data[:n_train], "val": data[n_train:n_train + n_val],
                        "test": data[n_train + n_val:n_train + n_val + n_test]}
        self.tok = tokenizer
        self.sys, self.user, self.prefix = SYSTEM_MESSAGE, USER_TEMPLATE, RESPONSE_PROMPT
        self._cache = {}

    def examples(self, split):
        return self._splits[split]

    def to_input(self, ex):
        if ex["id"] not in self._cache:
            text = self.tok.apply_chat_template(
                [{"role": "system", "content": self.sys},
                 {"role": "user", "content": self.user.format(numbers=ex["numbers"], target=ex["target"])}],
                add_generation_prompt=True, tokenize=False) + self.prefix
            tgt = f" {ex['solution']} = {ex['target']} </think>\n<answer> {ex['solution']} </answer>"
            self._cache[ex["id"]] = (self.tok(text, add_special_tokens=False).input_ids,
                                     self.tok(tgt, add_special_tokens=False).input_ids)
        return self._cache[ex["id"]]

    def score(self, ex, out):
        return float(out["logprob"]), bool(out["match"])

    def features(self, ex):
        return {"numbers": list(ex["numbers"]), "target": ex["target"], "n_numbers": len(ex["numbers"])}

    def describe(self, ex, out):
        return {"numbers": ex["numbers"], "target": ex["target"], "solution": ex["solution"],
                "logprob_per_token": round(float(out["logprob"]), 3)}
