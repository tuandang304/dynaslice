# DynaSlice

Code for **DynaSlice: Rate–Distortion-Fitted Dynamic Bit-Slicing for Large Language Model Decoding at Low Read Budgets** (T. T. Dang, T. T. Pham, P.-N. Le; manuscript prepared for *Computers, Materials & Continua*).

DynaSlice is a training-free post-training quantization method for batch-1 decoding. Each linear layer is
stored as three 2-bit planes with a tree-structured non-uniform codebook. For every token and input channel,
the decoder reads 0, 2, 4 or 6 bits of the weight column, chosen from the activation magnitude with
rate–distortion thresholds. The 6-bit tier is reserved for the 25% of input channels with the highest calibration importance. A cross-layer
Lagrangian allocator sets the average read budget (2.0–2.5 bits/weight in the paper).

This repository contains the quantizer, the evaluation harness used for every accuracy number in the paper,
our re-implementations of the baselines, and a batch-1 CUDA decode engine for the Jetson Orin Nano. The manuscript reports accuracy against
metered read bits; the Jetson engine and some configs below cover additional experiments that are not part of the manuscript.

## Layout

```
run_experiment.py        quantize + evaluate every (model, seed, method, bit budget) listed in a config
configs/                 one config per experiment in the paper (see table below)
data/per_item/           per-item evaluation outcomes (.jsonl.gz) for reproducing the paper's paired statistical tests
mapq/dynaslice6.py       DynaSlice: codebook, equalization, depth thresholds, multi-slice GPTQ, LUT refit, allocator
mapq/solvers.py          GPTQ / Cholesky solvers shared by DynaSlice and the baselines
mapq/bitplane_kernel.py  reference bit-plane GEMV used by the self-checks
mapq/eval_protocol.py    datasets, held-out test suite, bit metering, and the baseline quantizers
mapq/gen_eval.py         GSM8K (5-shot CoT) and HumanEval (pass@1, sandboxed execution)
mapq/wina_baseline.py    WINA variants
mapq/ckpt.py             save / reload quantized checkpoints with SHA-256
baselines/grinqh_ap.py   GRINQH on Any-Precision LLM nested codebooks
baselines/anyprec_fakequant.py  Any-Precision LLM (authors' code, cloned at run time)
jetson/engine.py         batch-1 decode engine with real packed weights (CUDA graph per token)
jetson/kernels.cu        DynaSlice / TEAL / W4 / FP16 GEMV, prologue (gather, equalize, depth select), RoPE, attention
jetson/e2e.py            Jetson benchmark driver: quantize or fetch, PyTorch reference, kernel checks, tok/s, J/token
```

## Install

Python 3.11–3.13 and one CUDA GPU. The paper's runs used `torch 2.11.0`, `transformers 5.20.2` and
`datasets 4.8.5`.

```bash
pip install -r requirements.txt
```

Datasets (WikiText-2, C4, ARC, HellaSwag, WinoGrande, MMLU, GSM8K, HumanEval) and models are downloaded from
the Hugging Face Hub on first use. Llama models are read from the `unsloth/` mirrors, which need no access
request.

## Run

```bash
python run_experiment.py --config configs/heldout_llama32_1b.json --out outputs/heldout_llama32_1b
```

The run first executes built-in self-checks (bit-exact packing, GEMV against dense reference, solver
residuals), then quantizes and evaluates each case. It writes `outputs/.../summary.json` with one record per
case: read bits (raw and with metadata), stored bits, WikiText-2 and C4 perplexity, KL divergence to FP16,
zero-shot and 5-shot MMLU accuracy, and, for generation configs, GSM8K and HumanEval scores. Item-level
results (`zs_hits`, `shift_hits`, `gsm8k_hits`, `humaneval_hits`, per-sequence NLL and KL) are stored in the
same records for paired tests, and printed as `[hits]` lines.

Method names used in the configs:

| Name | Method |
|---|---|
| `dynaslice_v2_222_lagr` | DynaSlice (paper method) |
| `dynaslice_switch` | DynaSlice quantized once, evaluated at every `switch_targets` read budget |
| `<method>+qhead` | also quantizes the LM head |
| `teal_gptq_w4` | TEAL activation sparsity over 4-bit GPTQ |
| `custom_composite` | TEAL-W4 + our allocator and DRQ-style refinement |
| `wina_gptq_w4`, `wina_rd_gptq_w4`, `wina_rot_gptq_w4` | WINA variants |
| `spax_mobislice`, `spax_rd_eq` | SpAx-style three-tier baseline, and its control with our allocator and equalization |
| `grinqh6`, `grinqh6_matched` | GRINQH, uniform 6-bit codes (faithful; storage-matched to DynaSlice) |
| `grinqh6ap`, `grinqh6ap_matched` | GRINQH on Any-Precision LLM nested non-uniform codebooks |
| `gptq_w4`, `awq_w4`, `w4_gptq_drq`, `gptq_drq_w3` | static GPTQ / AWQ baselines |
| `anyprec_s3` | Any-Precision LLM, seed 3 bits, evaluated at `anyprec_bits` |
| `fp16` | unquantized reference |

## Configs and paper experiments

| Config | Experiment |
|---|---|
| `heldout_llama32_1b`, `heldout_qwen25_1p5b` | held-out perplexity / KL and accuracy tables (DynaSlice, TEAL, SpAx-style, W4/W3 baselines) |
| `heldout_wina` | WINA variants (the manuscript tables show WINA-gate) |
| `heldout_w4_baselines` | GPTQ-W4 and AWQ-W4 rows |
| `heldout_spax_rd_eq` | SpAx-style control with our allocator and equalization |
| `heldout_grinqh`, `heldout_grinqh_anyprec` | GRINQH comparison (uniform and nested codebooks) |
| `heldout_anyprec_pilot` | Any-Precision LLM pilot (not in the manuscript) |
| `heldout_3b`, `heldout_llama31_8b` | held-out results on larger models |
| `heldout_lm_head` | quantized LM head (not in the manuscript) |
| `heldout_switching` | single-checkpoint operating-point switching (not in the manuscript) |
| `gen_*` | open-ended generation (GSM8K, HumanEval) |
| `dev_ablation` | component ablation on the development splits |
| `dev_pareto`, `dev_scaling` | operating points and model scaling on the development splits (used to freeze the method) |

All held-out and generation configs use calibration seeds 0, 1, 2. Each seed draws 64 × 512 WikiText-2
training tokens; every method's per-layer quantizer sees the same 4,096 of them. Generation uses the same 300 GSM8K test items for every seed (`gen_data_seed`).
The held-out loader asserts by SHA-256 that no test item appears in the development splits.

Set `"save_checkpoints": true` to store the packed planes, scales, codebooks, permutations and thresholds of
every DynaSlice / GRINQH case under `<out>/ckpt/` with a `.sha256` file; `mapq.ckpt.rebuild_layer` restores a
layer bit-exactly.

## GPU memory

1B–1.5B models run on a 16 GB GPU (the paper used T4s; the multiple-choice batch drops to 2 below 18 GB).
3B models need about 24 GB; Llama-3.1-8B needs about 40 GB.

## Notes on baselines

All baselines except Any-Precision LLM are our re-implementations, following the papers; differences from the
authors' code are documented in the docstrings. GRINQH publishes no code: `mapq/eval_protocol.py`
(`quantize_grinqh6_layer`, `select_grinqh_distribution`) and `baselines/grinqh_ap.py` list every choice the
paper does not specify. Any-Precision LLM (SNU-ARC/any-precision-llm, MIT) is cloned at a pinned commit at run
time and is not redistributed here.

## Jetson end-to-end decode

These measurements are not part of the manuscript.

`jetson/e2e.py run --config <config.json>` runs on an NVIDIA Jetson Orin Nano (8 GB, `jetson_clocks` locked).
For each (model, method, seed) it quantizes the model with the same frozen `mapq` code (block streaming from a
disk-backed FP16 store, so the solver fits in 8 GB; set `PYTORCH_NO_CUDA_MEMORY_CACHING=1` for DynaSlice), or
fetches a body quantized off-device and verifies it by SHA-256 and a probe output. It then builds a PyTorch
reference decode, checks every projection kernel against it on a real decode step, compares logits under
teacher forcing and free-running greedy decoding, and times 32 greedy tokens at KV depth 512 (7 repeats,
median) with whole-board power from `tegrastats` (`VDD_IN`). Config keys used in the paper: `kv_depth: 512`,
`timed_tokens: 32`, `repeats: 7`, `energy_seconds: 5`, `n_calib: 64`, `calib_seq_len: 512`, `group_size: 128`.

## License

MIT, see `LICENSE`.

## Citation

```bibtex
@article{dynaslice,
  title  = {DynaSlice: Rate--Distortion-Fitted Dynamic Bit-Slicing for Large Language Model Decoding at Low Read Budgets},
  author = {Dang, Thanh Tuan and Pham, Thanh Tri and Le, Phu-Nguyen},
  year   = {2026}
}
```
