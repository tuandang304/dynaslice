"""Open-Ended Generation Evaluation Suite (GSM8K 5-Shot CoT + HumanEval pass@1 + Degeneration Metrics).

Designed to rigorously verify that dynamic 2.0-2.5 bit quantization does not suffer
long-horizon generation collapse, repetition loops, or reasoning/coding breakdown.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import os
import random
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import StoppingCriteria, StoppingCriteriaList


GSM8K_STOP_STRINGS = ("\n\nQuestion:", "\nQuestion:", "\nQ:", "\n\nQ:")
HUMANEVAL_STOP_STRINGS = (
    "\nclass ",
    "\ndef ",
    "\n#",
    "\nif __name__",
    "\nprint(",
    "\nassert ",
    "\n\"\"\"",
    "\n'''",
)


def extract_gsm8k_gold(answer_text: str) -> Optional[float]:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_text)
    if not m:
        return None
    try:
        return float(m.group(1).replace(",", ""))
    except ValueError:
        return None


def extract_gsm8k_pred(text: str) -> Tuple[Optional[float], Optional[float], bool]:
    """Return (flexible_pred, strict_pred, has_hash_format) matching lm-eval GSM8K parsing."""
    strict_m = re.search(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    strict_val: Optional[float] = None
    has_fmt = False
    if strict_m:
        has_fmt = True
        try:
            strict_val = float(strict_m.group(1).replace(",", ""))
        except ValueError:
            strict_val = None

    if strict_val is not None:
        return strict_val, strict_val, True

    # Flexible fallback: last valid numeric token in generated completion
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    flex_val: Optional[float] = None
    for tok in reversed(nums):
        cleaned = tok.replace(",", "")
        try:
            flex_val = float(cleaned)
            break
        except ValueError:
            continue
    return flex_val, None, has_fmt


def truncate_at_stops(text: str, stop_strings: Sequence[str]) -> str:
    best_idx = len(text)
    for st in stop_strings:
        pos = text.find(st)
        if pos != -1 and pos < best_idx:
            best_idx = pos
    return text[:best_idx]


def is_repetitive_generation(text: str, tok_ids: Sequence[int]) -> bool:
    """Detect severe long-horizon repetition degeneration (4-gram collapse or repeated tail loop)."""
    if len(tok_ids) >= 32:
        ngrams = [tuple(tok_ids[i : i + 4]) for i in range(len(tok_ids) - 3)]
        if len(ngrams) > 0 and (len(set(ngrams)) / float(len(ngrams))) < 0.35:
            return True
    s = text.strip()
    if len(s) >= 64:
        tail = s[-20:]
        if len(tail.strip()) >= 8 and s.count(tail) >= 3:
            return True
    return False


def _exec_humaneval_single(args: Tuple[str, str, str, str, float]) -> Tuple[bool, bool]:
    """Execute one HumanEval unit test in an isolated child Python subprocess with hard timeout."""
    prompt, completion, test_code, entry_point, timeout_s = args
    full_fn = prompt + completion
    syntax_ok = True
    try:
        ast.parse(full_fn)
    except SyntaxError:
        syntax_ok = False

    script = f"{full_fn}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONHASHSEED": "0"}
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            env=env,
        )
        return (proc.returncode == 0), syntax_ok
    except Exception:
        return False, syntax_ok


class _BatchStopCriteria(StoppingCriteria):
    """Stop batched greedy decoding early once every item hits EOS or a task stop string."""

    def __init__(
        self,
        prompt_len: int,
        tokenizer: Any,
        stop_strings: Tuple[str, ...],
        eos_id: Optional[int],
        check_every: int = 8,
    ):
        super().__init__()
        self.prompt_len = int(prompt_len)
        self.tokenizer = tokenizer
        self.stop_strings = stop_strings
        self.eos_id = eos_id
        self.check_every = max(1, int(check_every))
        self.done_flags: Optional[List[bool]] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len <= 0 or (gen_len % self.check_every != 0):
            return False
        bs = int(input_ids.shape[0])
        if self.done_flags is None or len(self.done_flags) != bs:
            self.done_flags = [False] * bs
        for i in range(bs):
            if self.done_flags[i]:
                continue
            gen_ids = input_ids[i, self.prompt_len :]
            if self.eos_id is not None and bool((gen_ids == self.eos_id).any().item()):
                self.done_flags[i] = True
                continue
            txt = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
            for st in self.stop_strings:
                if st in txt:
                    self.done_flags[i] = True
                    break
        return all(self.done_flags)


@torch.no_grad()
def batched_greedy_generate(
    model: nn.Module,
    tokenizer: Any,
    prompts: List[str],
    stop_strings: Tuple[str, ...],
    max_new_tokens: int = 256,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
) -> Tuple[List[str], List[List[int]]]:
    """Fast length-sorted left-padded batched greedy decoding with early stopping."""
    if device is None:
        device = next(model.parameters()).device

    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    indexed = [(i, p, len(tokenizer(p, add_special_tokens=True).input_ids)) for i, p in enumerate(prompts)]
    indexed.sort(key=lambda t: t[2])

    out_texts = [""] * len(prompts)
    out_toks: List[List[int]] = [[] for _ in range(len(prompts))]

    try:
        for b0 in range(0, len(indexed), batch_size):
            batch = indexed[b0 : b0 + batch_size]
            b_prompts = [t[1] for t in batch]
            enc = tokenizer(b_prompts, return_tensors="pt", padding=True, add_special_tokens=True)
            inp_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            p_len = int(inp_ids.shape[1])

            stop_crit = StoppingCriteriaList([
                _BatchStopCriteria(p_len, tokenizer, stop_strings, eos_id=eos_id, check_every=8)
            ])
            gen_out = model.generate(
                input_ids=inp_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                stopping_criteria=stop_crit,
            )

            for r_i, (orig_idx, _, _) in enumerate(batch):
                new_ids = gen_out[r_i, p_len:].tolist()
                # Strip trailing EOS/pad tokens
                clean_ids: List[int] = []
                for tid in new_ids:
                    if eos_id is not None and tid == eos_id:
                        break
                    if pad_id is not None and tid == pad_id and len(clean_ids) > 0:
                        break
                    clean_ids.append(int(tid))
                raw_text = tokenizer.decode(clean_ids, skip_special_tokens=True)
                trunc_text = truncate_at_stops(raw_text, stop_strings)
                # Keep token count matching truncated completion
                trunc_ids = tokenizer(trunc_text, add_special_tokens=False).input_ids if trunc_text else []
                out_texts[orig_idx] = trunc_text
                out_toks[orig_idx] = trunc_ids
    finally:
        tokenizer.padding_side = orig_padding_side

    return out_texts, out_toks


def load_open_ended_datasets(
    n_gsm8k: int = 500,
    n_humaneval: int = 164,
    n_fewshot_gsm8k: int = 5,
    seed: int = 0,
) -> Dict[str, Any]:
    """Load strictly held-out GSM8K test + HumanEval test with fixed train-only 5-shot CoT prefix."""
    from datasets import load_dataset

    gsm_tr = load_dataset("openai/gsm8k", "main", split="train")
    gsm_te = load_dataset("openai/gsm8k", "main", split="test")

    fewshot_prefix = ""
    for i in range(n_fewshot_gsm8k):
        q_i = gsm_tr[i]["question"].strip()
        a_i = gsm_tr[i]["answer"].strip()
        fewshot_prefix += f"Question: {q_i}\nAnswer: {a_i}\n\n"

    all_gsm_idxs = list(range(len(gsm_te)))
    if n_gsm8k > 0 and n_gsm8k < len(all_gsm_idxs):
        rng = random.Random(seed)
        rng.shuffle(all_gsm_idxs)
        sel_gsm_idxs = sorted(all_gsm_idxs[:n_gsm8k])
    else:
        sel_gsm_idxs = all_gsm_idxs

    gsm_items = []
    for idx in sel_gsm_idxs:
        row = gsm_te[idx]
        gold = extract_gsm8k_gold(row["answer"])
        if gold is None:
            continue
        gsm_items.append({
            "idx": int(idx),
            "prompt": fewshot_prefix + f"Question: {row['question'].strip()}\nAnswer:",
            "gold": gold,
        })

    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_items = []
    lim_he = len(he_ds) if n_humaneval <= 0 else min(n_humaneval, len(he_ds))
    for i in range(lim_he):
        row = he_ds[i]
        he_items.append({
            "task_id": row["task_id"],
            "prompt": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        })

    return {
        "gsm8k_items": gsm_items,
        "humaneval_items": he_items,
    }


@torch.no_grad()
def evaluate_open_ended_suite(
    model: nn.Module,
    tokenizer: Any,
    gen_bundle: Dict[str, Any],
    device: torch.device,
    group_size: int = 128,
    max_new_tokens_gsm8k: int = 256,
    max_new_tokens_humaneval: int = 256,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate a quantized or FP16 model on open-ended GSM8K & HumanEval with real bit metering."""
    from mapq.dynaslice6 import DynaSlice6Linear
    from mapq.eval_protocol import _read_and_reset_bit_meters

    model.eval()
    for mod in model.modules():
        if hasattr(mod, "total_tokens_metered"):
            mod.total_tokens_metered = 0
            mod.total_weight_bits_read = 0.0
            if hasattr(mod, "_gpu_bits_read"):
                mod._gpu_bits_read = None
        if isinstance(mod, DynaSlice6Linear) or type(mod).__name__ == "GrinqhAPLinear":
            mod.enable_eval_cache(True)  # this branch's DynaSlice6Linear has the fixed 5.4 GB headroom

    # 1. GSM8K 5-shot CoT open-ended generation
    gsm_items = gen_bundle["gsm8k_items"]
    gsm_prompts = [it["prompt"] for it in gsm_items]
    gsm_texts, gsm_toks = batched_greedy_generate(
        model,
        tokenizer,
        gsm_prompts,
        stop_strings=GSM8K_STOP_STRINGS,
        max_new_tokens=max_new_tokens_gsm8k,
        batch_size=batch_size,
        device=device,
    )
    eff_gsm, raw_gsm, stored_bits, meta_bits, total_quant_params = _read_and_reset_bit_meters(model, group_size)

    gsm_flex_ok = 0
    gsm_strict_ok = 0
    gsm_fmt_ok = 0
    gsm_rep_cnt = 0
    gsm_hits: List[str] = []
    gsm_strict_hits: List[str] = []
    for it, txt, tids in zip(gsm_items, gsm_texts, gsm_toks):
        flex_v, strict_v, has_fmt = extract_gsm8k_pred(txt)
        f_hit = (flex_v is not None) and (abs(flex_v - it["gold"]) < 1e-4)
        s_hit = (strict_v is not None) and (abs(strict_v - it["gold"]) < 1e-4)
        gsm_flex_ok += int(f_hit)
        gsm_strict_ok += int(s_hit)
        gsm_fmt_ok += int(has_fmt)
        gsm_rep_cnt += int(is_repetitive_generation(txt, tids))
        gsm_hits.append("1" if f_hit else "0")
        gsm_strict_hits.append("1" if s_hit else "0")

    n_gsm = max(len(gsm_items), 1)
    gsm_acc = round(100.0 * gsm_flex_ok / float(n_gsm), 2)
    gsm_strict_acc = round(100.0 * gsm_strict_ok / float(n_gsm), 2)
    gsm_fmt_rate = round(100.0 * gsm_fmt_ok / float(n_gsm), 2)
    gsm_rep_rate = round(100.0 * gsm_rep_cnt / float(n_gsm), 2)
    gsm_avg_toks = round(sum(len(t) for t in gsm_toks) / float(n_gsm), 1)

    # 2. HumanEval zero-shot code generation + isolated real Python unit-test execution
    he_items = gen_bundle["humaneval_items"]
    he_prompts = [it["prompt"] for it in he_items]
    he_texts, he_toks = batched_greedy_generate(
        model,
        tokenizer,
        he_prompts,
        stop_strings=HUMANEVAL_STOP_STRINGS,
        max_new_tokens=max_new_tokens_humaneval,
        batch_size=batch_size,
        device=device,
    )
    eff_he, raw_he, _, _, _ = _read_and_reset_bit_meters(model, group_size)

    exec_jobs = [
        (it["prompt"], txt, it["test"], it["entry_point"], 3.0)
        for it, txt in zip(he_items, he_texts)
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        exec_results = list(ex.map(_exec_humaneval_single, exec_jobs))

    he_pass = 0
    he_syn = 0
    he_rep = 0
    he_hits: List[str] = []
    for (passed, syn_ok), txt, tids in zip(exec_results, he_texts, he_toks):
        he_pass += int(passed)
        he_syn += int(syn_ok)
        he_rep += int(is_repetitive_generation(txt, tids))
        he_hits.append("1" if passed else "0")

    n_he = max(len(he_items), 1)
    he_pass1 = round(100.0 * he_pass / float(n_he), 2)
    he_syntax_rate = round(100.0 * he_syn / float(n_he), 2)
    he_rep_rate = round(100.0 * he_rep / float(n_he), 2)
    he_avg_toks = round(sum(len(t) for t in he_toks) / float(n_he), 1)

    for mod in model.modules():
        if isinstance(mod, DynaSlice6Linear) or type(mod).__name__ == "GrinqhAPLinear":
            mod.clear_eval_cache()

    gen_mean_acc = round(0.5 * (gsm_acc + he_pass1), 2)
    eff_mean = round(0.5 * (eff_gsm + eff_he), 3)

    return {
        "gsm8k_n": len(gsm_items),
        "gsm8k_acc": gsm_acc,
        "gsm8k_strict_acc": gsm_strict_acc,
        "gsm8k_format_ok": gsm_fmt_rate,
        "gsm8k_rep4_rate": gsm_rep_rate,
        "gsm8k_avg_toks": gsm_avg_toks,
        "gsm8k_eff_bits": round(eff_gsm, 3),
        "gsm8k_raw_bits": round(raw_gsm, 3),
        "gsm8k_hits": "".join(gsm_hits),
        "gsm8k_strict_hits": "".join(gsm_strict_hits),
        "humaneval_n": len(he_items),
        "humaneval_pass1": he_pass1,
        "humaneval_syntax_ok": he_syntax_rate,
        "humaneval_rep4_rate": he_rep_rate,
        "humaneval_avg_toks": he_avg_toks,
        "humaneval_eff_bits": round(eff_he, 3),
        "humaneval_raw_bits": round(raw_he, 3),
        "humaneval_hits": "".join(he_hits),
        "gen_mean_acc": gen_mean_acc,
        "eff_bits": eff_mean,
        "stored_bits": round(stored_bits, 3),
        "meta_bits": round(meta_bits, 4),
        "total_quant_params": int(total_quant_params),
    }


def run_gen_step0_asserts() -> Dict[str, int]:
    """Verify GSM8K parser, stop truncation, repetition detector, and isolated HumanEval execution."""
    f1, s1, fmt1 = extract_gsm8k_pred("First 3+4=7. #### 1,234\n\nQuestion: next")
    assert f1 == 1234.0 and s1 == 1234.0 and fmt1, f"GSM8K parse failed: {(f1, s1, fmt1)}"
    f2, s2, fmt2 = extract_gsm8k_pred("So the answer is -42.5 dollars.")
    assert f2 == -42.5 and s2 is None and not fmt2, f"GSM8K fallback failed: {(f2, s2, fmt2)}"

    tr = truncate_at_stops("    return x + 1\n\ndef extra():\n    pass", HUMANEVAL_STOP_STRINGS)
    assert tr == "    return x + 1\n", f"Truncate failed: {tr!r}"

    assert is_repetitive_generation("abc " * 40, [1, 2, 3, 4] * 12), "Repetition detector failed"
    assert not is_repetitive_generation("def f(x): return x + 1", list(range(40))), "False positive repetition"

    ok_pass, ok_syn = _exec_humaneval_single((
        "def add(a: int, b: int) -> int:\n",
        "    return a + b\n",
        "def check(candidate):\n    assert candidate(2, 3) == 5\n",
        "add",
        3.0,
    ))
    assert ok_pass and ok_syn, "HumanEval passing test failed"

    bad_pass, _ = _exec_humaneval_single((
        "def inf_loop():\n",
        "    while True:\n        pass\n",
        "def check(candidate):\n    candidate()\n",
        "inf_loop",
        0.4,
    ))
    assert not bad_pass, "HumanEval timeout guard failed"
    return {"gen_step0_ok": 1}
