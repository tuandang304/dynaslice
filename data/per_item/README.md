# Per-Item Evaluation Outcomes (`data/per_item/`)

This directory contains the per-item evaluation outcomes used for the paired statistical tests in the DynaSlice paper, compressed as deterministic gzipped JSON Lines (`.jsonl.gz`). Every hit vector has been verified against its logged summary accuracy (within rounding tolerance `< 0.01` pp).

## Files and Paper Table Mapping

| File | Rows | Paper tables / sections |
|---|---:|---|
| `heldout_llama32_1b.jsonl.gz` | 61 | Tables 1–2 (`tab:ppl`, `tab:acc`), Table 4 (`tab:extra`), Table 7 (`tab:switch`), Section `sec:ablation` (`DynaSlice-Uni`) |
| `heldout_qwen25_1p5b.jsonl.gz` | 76 | Tables 1–2 (`tab:ppl`, `tab:acc`), Table 4 (`tab:extra`), Table 7 (`tab:switch`), Section `sec:extra` (`spax_rd_eq`), Section `sec:lmhead` (seed 0), Section `sec:ablation` (`DynaSlice-Uni`) |
| `heldout_3b_8b.jsonl.gz` | 39 | Table 5 (`tab:scale`: Llama-3.1-8B, Qwen2.5-3B, Llama-3.2-3B) |
| `grinqh.jsonl.gz` | 30 | Table 3 (`tab:grinqh`: uniform GRINQH, GRINQH-AP, and same-run DynaSlice references) |
| `generation.jsonl.gz` | 70 | Table 6 (`tab:gen`: Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-3B, Llama-3.1-8B) |
| `llamacpp.jsonl.gz` | 7 | Tables 1–2 (`tab:ppl`, `tab:acc`: llama.cpp `Q4_K_M`, `Q2_K`, `IQ2_XS`, plus `F16_verify` item-alignment check) |

SHA-256 checksums and row counts are recorded in `MANIFEST.json`.

## Record Schema

Each line in each `.jsonl.gz` file is one JSON object corresponding to a single `(model, method, target_bits, seed, run_id)` evaluation:

```json
{
  "model": "Llama-3.2-1B",
  "method": "dynaslice_v2_222_lagr",
  "paper_label": "DynaSlice @2.50",
  "paper_tables": ["tab:ppl", "tab:acc", "tab:extra"],
  "target_bits": 2.5,
  "seed": 0,
  "eval_split": "test",
  "run_id": "5fc6ab16-e801-4dec-9519-68b96ec34e40",
  "commit": "f615d2d",
  "gpu": "NVIDIA L4",
  "metrics": {
    "wt2_ppl": 11.00,
    "c4_ppl": 15.83,
    "kl_nats_per_tok": 0.137,
    "zeroshot_acc": 50.55,
    "mmlu_5shot_acc": 26.83,
    "read_bits": 2.663,
    "stored_bits": 4.641
  },
  "per_item": {
    "zs_hits": "10110...",
    "zs_task_hits": {
      "arc_easy": "101...",
      "arc_challenge": "010...",
      "winogrande": "110...",
      "hellaswag": "011..."
    },
    "shift_hits": "00101..."
  }
}
```

- `metrics` stores the run's summary scalars:
  - Held-out / GRINQH / llama.cpp: `wt2_ppl`, `c4_ppl`, `kl_nats_per_tok` (`null` for llama.cpp), `zeroshot_acc`, `mmlu_5shot_acc`, `read_bits`, `stored_bits`, plus `task_breakdown` and `task_read_bits` when logged.
  - Generation: `read_bits`, `gsm8k_eff_bits`, `humaneval_eff_bits`, `stored_bits`, `gsm8k_acc`, `gsm8k_strict_acc`, `humaneval_pass1`, `gen_mean_acc`, `gsm8k_rep4_rate`, `humaneval_rep4_rate`.
- `per_item` stores exact per-item binary outcome strings (`"1"` = correct/passed, `"0"` = incorrect/failed) and, where recorded, per-sequence floating-point NLL/KL lists:
  - Held-out / llama.cpp: `zs_hits` (length 2,000), `shift_hits` (length 995), and `zs_task_hits` (four 500-char strings) when stored.
  - GRINQH: the same multiple-choice hit strings, plus `wt2_seq_nll`, `ood_seq_nll`, and `kl_seq` for the runs that logged per-sequence losses (Qwen2.5-1.5B uniform & GRINQH-AP, Llama-3.2-1B GRINQH-AP and same-run DynaSlice reference).
  - Generation: `gsm8k_hits` (length 300), `gsm8k_strict_hits` (length 300), and `humaneval_hits` (length 164).
- Optional `note` distinguishes secondary/reference runs (e.g., the 3-seed E3 rerun of `DynaSlice @2.25` reported in Tables 1–2 vs. the single main-run seed 0, or the same-run DynaSlice references used for GRINQH).

## Item Ordering and Test-Suite Hash

### Held-out multiple-choice suite (`test_suite_hash = fc49e55f616cfd96`)

Constructed deterministically in `mapq/eval_protocol.py` (`load_heldout_test_suite`). Zero overlap with development splits is asserted via SHA-256 (`val_hashes & test_hashes == empty`). The test-suite hash `fc49e55f616cfd96` is the first 16 hex digits of `SHA-256("|".join(sorted(test_hashes)))`, covering 2,971 distinct item hashes across 2,995 scored items (24 duplicate strings within the public test splits).

1. **`zs_hits` (2,000 items, indices `0..1999`)** — concatenation of four 500-item tasks in exact order:
   - **`[0:500]` `arc_easy`**: `allenai/ai2_arc` (`ARC-Easy`, `split="test"`), first 500 valid items not in `validation[:450]`.
   - **`[500:1000]` `arc_challenge`**: `allenai/ai2_arc` (`ARC-Challenge`, `split="test"`), first 500 valid items not in `validation[:450]`.
   - **`[1000:1500]` `winogrande`**: `allenai/winogrande` (`winogrande_xl`, `split="validation"`), scanning from index `450` onward, first 500 items containing `_` with a non-empty suffix and not in `validation[:450]`.
   - **`[1500:2000]` `hellaswag`**: `Rowan/hellaswag` (`split="validation"`), scanning from index `450` onward, first 500 items not in `validation[:450]`.
   *(Note: `winogrande` precedes `hellaswag` in `zs_hits`.)*

2. **`shift_hits` (995 items, indices `0..994`)** — 5-shot STEM MMLU (`cais/mmlu`, `split="test"`, 5-shot header from `split="dev"`, skipping any item appearing in `split="validation"`, up to 100 items per subject) in exact subject order:
   1. `high_school_mathematics`
   2. `high_school_physics`
   3. `college_mathematics`
   4. `high_school_computer_science`
   5. `college_physics`
   6. `college_computer_science`
   7. `elementary_mathematics`
   8. `conceptual_physics`
   9. `astronomy`
   10. `machine_learning`

3. **Per-sequence perplexity/KL lists** (present in `grinqh.jsonl.gz` for Qwen2.5-1.5B uniform/AP and Llama-3.2-1B AP):
   - `wt2_seq_nll`: per-chunk NLL on non-overlapping 512-token chunks of `Salesforce/wikitext` (`wikitext-2-raw-v1`, `split="test"`).
   - `ood_seq_nll`: per-chunk NLL on 64 non-overlapping 512-token chunks of C4 validation (`allenai/c4`).
   - `kl_seq`: per-chunk token-averaged KL divergence to FP16 on 8×512-token chunks.

### Open-ended generation suite (`generation.jsonl.gz`)

Constructed deterministically in `mapq/gen_eval.py` (`load_open_ended_datasets`, `gen_data_seed = 0`):

- **`gsm8k_hits` and `gsm8k_strict_hits` (300 items, indices `0..299`)**: `openai/gsm8k` (`main`, `split="test"`). Indices are selected via `idxs = list(range(len(gsm_te))); random.Random(0).shuffle(idxs); sel = sorted(idxs[:300])`, evaluated with the fixed 5-shot CoT prefix from `train[0:5]` under greedy decoding (`max_new_tokens=256`).
- **`humaneval_hits` (164 items, indices `0..163`)**: `openai/openai_humaneval` (`split="test"`), in dataset order `HumanEval/0` through `HumanEval/163`, greedy decoding (`max_new_tokens=256`), executed in an isolated Python subprocess.

## Quick Verification Example

```python
import gzip, json
import numpy as np

with gzip.open("data/per_item/heldout_llama32_1b.jsonl.gz", "rt", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

ds = [r for r in rows if r["method"] == "dynaslice_v2_222_lagr" and r["target_bits"] == 2.5 and "note" not in r]
teal = [r for r in rows if r["method"] == "teal_gptq_w4" and r["target_bits"] == 2.5]

a = np.array([[c == "1" for c in r["per_item"]["zs_hits"]] for r in ds], dtype=float)
b = np.array([[c == "1" for c in r["per_item"]["zs_hits"]] for r in teal], dtype=float)
print(f"Llama-3.2-1B ZS: DynaSlice={a.mean()*100:.2f}% vs TEAL-W4={b.mean()*100:.2f}% (delta={(a.mean()-b.mean())*100:+.2f} pp)")
```

## Paper Rows Without Stored Per-Item Outputs

No data has been fabricated or reconstructed. The following rows reported in the paper do not have stored per-item outputs in the original run artifacts:

1. **Any-Precision LLM (3-bit read, 4-bit read) and QTIP-2 (no fine-tuning), seed 0** — Table 4 (`tab:extra`), both Llama-3.2-1B and Qwen2.5-1.5B (6 rows, run `d8cebc0c`). As noted in the Table 4 caption, seed-0 item-level outputs were not saved; seeds 1 and 2 (`92cc0e83`) are included in `heldout_llama32_1b.jsonl.gz` and `heldout_qwen25_1p5b.jsonl.gz`.
2. **Quantized LM head (`+qhead`)** — Section `sec:lmhead`:
   - Llama-3.2-1B, seeds 0, 1, 2 (runs `553d6ba1`, `bbe51131`).
   - Qwen2.5-1.5B, seeds 1 and 2 (runs `bbe51131`, `ac23efa7`). *(Qwen2.5-1.5B seed 0 from run `65ced491` is included in `heldout_qwen25_1p5b.jsonl.gz`.)*
3. **SpAx-style control with allocator and equalization (`spax_rd_eq`) on Llama-3.2-1B** — Section `sec:extra`, seeds 0, 1, 2 (run `5942a614`). *(Qwen2.5-1.5B seeds 0–2 from run `0744bba2` are included in `heldout_qwen25_1p5b.jsonl.gz`.)*
4. **Run-time budget switching (`dynaslice_switch` and separately calibrated budgets)** — Table 7 (`tab:switch`):
   - Llama-3.2-1B, seed 0 (run `e1c10e0b`; seeds 1–2 from `d363be41` are included).
   - Qwen2.5-1.5B, separately calibrated `@2.00` and `@2.25` seed 0 from run `cf92b3b5` (all `dynaslice_switch` seeds 0–2 from `74d1f66c`/`5530d0a0` and separately calibrated `@2.75`/`@3.00` seed 0 and all budgets seeds 1–2 are included).
5. **Uniform GRINQH on Llama-3.2-1B per-sequence NLL/KL** — Table 3 (`tab:grinqh`, runs `1fbeb271`, `f28a10dd`): per-item multiple-choice hits (`zs_hits`, `shift_hits`) are included, while per-sequence NLL/KL lists (`wt2_seq_nll`, `ood_seq_nll`, `kl_seq`) were not stored in those earlier runs (as noted in Section `sec:grinqh`).
6. **Llama-3.1-8B GRINQH matched, seed 2 HumanEval repetition scalar** — Table 6 (`tab:gen`, run `4bf39c50`): all per-item hit vectors (`gsm8k_hits`, `gsm8k_strict_hits`, `humaneval_hits`) are included; only the scalar `humaneval_rep4_rate` was not logged (as noted in Table 6 footnote).
7. **Development-split tables (`tab:ablation`, `tab:dev`) and Jetson speed/energy-only llama.cpp rows (3B/8B in `tab:e2e`, `tab:jetson`)**: not held-out accuracy evaluations; no per-item accuracy vectors were stored.
