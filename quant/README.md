# Quantization for forward-only training

These scripts build the Qwen2.5-1.5B-Instruct checkpoints used in the experiments. The 4-bit GPTQ
checkpoints follow Qwen's format (symmetric quantization, groups of 128, no act-order). Both use
Marlin, the GPU kernel vLLM uses to multiply activations by the model's 4-bit weights. The mixed-bit
checkpoint uses agentzo's mixed-bit backend.

| Checkpoint | How | Served by |
|---|---|---|
| public GPTQ-Int4 | Qwen's `Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4`, used as is | vLLM's Marlin kernel |
| our GPTQ | `quantize.py --method gptq --seed 0` with 128 x 2,048 tokens of C4, 4 bits everywhere, exported by `gptq_format.py` | vLLM's Marlin kernel |
| planA (data-chosen mixed-bit) | 6/3/4 bits per weight group chosen by Fisher density, then GPTQ as above; 4.0 bits per weight on average | agentzo's mixed-bit backend |

## Fisher-guided mixed-bit quantization (`planA` in this repository)

A 4-bit weight has 16 levels, so forward-only training moves it in coarse steps. In the Countdown
sweep, reward on held-out problems improved from 4 to 6 bits and was similar at 6 and 8 bits.
Storing all weight codes at 6 bits would use 50% more space than storing them at 4 bits. planA
assigns 6 bits to the groups trained first and uses 3 bits for groups with low Fisher density.

1. Sample the bf16 model's own solutions to the Countdown training problems and keep the correct
   ones (`planA/gen.py`).
2. Back-propagate their log-likelihood, the policy-gradient direction of accuracy, and sum the
   squared gradient per linear layer: the empirical Fisher (`planA/fisher.py`). This runs once,
   before deployment, on a server.
3. Rank vLLM's weight groups (q/k/v, attention output, gate/up, down per layer; 112 groups) by
   Fisher density. The densest groups, about 15% of the weights, get 6 bits; the sparsest, twice as
   many weights, get 3 bits; the rest keep 4 (`planA/alloc.py`). The result is 3.997 bits per weight.
4. Quantize with GPTQ under that bit map, save the dequantized weights as bf16 (`export_bf16.py`) and
   write `azo_quant.json` (`planA/azo_quant.py`), which points the mixed-bit backend at the integer
   codes and sets the starting search: only the 6-bit groups active, sigma and alpha x16.

`planA/alloc.json` and `planA/fisher.json` are the allocation and Fisher densities behind the reported
Countdown checkpoint (`results/allocation.png` draws the former). For LaMP-2, `lamp/samples.py`
replaces step 1 by sampling records from users outside the evaluation set.

```bash
OUT=/path/to/work C4=/path/to/c4-train.00000-of-01024.json.gz quant/planA/build.sh
OUT=/path/to/work/lampq C4=... EVAL_USERS=81305,81554,81253,81723,81399 quant/lamp/build.sh
```

The C4 shard is `en/c4-train.00000-of-01024.json.gz` from the `allenai/c4` dataset on Hugging Face.
A rebuild is not guaranteed to reproduce the reported Countdown checkpoints byte for byte. Their
`model.safetensors` SHA-256 hashes:

| Checkpoint | SHA-256 |
|---|---|
| our GPTQ | `29d808675efd4d142ec6775431e451b15a32228f1713396ac6ff2e89a1593a23` |
| planA | `b81a764bf8b78522e674b869390e49a6050902ca23e0a4c424c5d250923c936c` |

## Files

| File | What |
|---|---|
| `quantize.py` | RTN or GPTQ to integer codes and scales (`quant.pt`). |
| `gptq_format.py` | Export to, and import from, the standard GPTQ-Int4 checkpoint format. The round trip of Qwen's file is byte-identical. |
| `export_bf16.py` | Save a quantized model as a bf16 checkpoint, for the mixed-bit backend. |
| `eval_bf16.py` | Countdown test accuracy of a bf16 checkpoint with vLLM, independent of agentzo's training loop. |
| `hfbackend.py` | Loads `quant.pt` into a Hugging Face model. |
| `planA/` | The Fisher-guided allocation (above). |
| `lamp/` | The LaMP-2 checkpoints: our GPTQ (as above) and planA with the Fisher measured on other users' LaMP-2 records. |
