"""Fixed Run Entry Point for SLM/LLM Edge Quantization Experiments (DynaSlice-6b-v2 vs Baselines & FP16)."""

import gc
import importlib.util
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # fragmentation caused T4 OOM
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple


def ensure_dependencies() -> None:
    """Quiet library output; install dependencies with `pip install -r requirements.txt` beforehand."""
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def parse_args() -> Any:
    import argparse

    ap = argparse.ArgumentParser(description="Quantize and evaluate DynaSlice and baselines from a JSON config.")
    ap.add_argument("--config", default=os.environ.get("MAPQ_CONFIG", "config.json"), help="experiment config (see configs/)")
    ap.add_argument("--out", default="outputs", help="directory for summary.json and checkpoints")
    return ap.parse_args()


def main() -> None:
    t_start = time.time()
    current_stage = "setup"
    try:
        from mapq import progress

        args = parse_args()
        cfg_path = Path(args.config)
        cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

        models_to_run: List[str] = cfg["models"]
        methods_to_run: List[str] = cfg["methods"]
        target_bits_list: List[float] = cfg.get("target_bits_list", [cfg.get("target_bits", 2.50)])
        seeds_to_run: List[int] = [int(s) for s in cfg.get("seeds", [cfg.get("seed", 0)])]
        seed0_only_methods = set(cfg.get("seed0_only_methods", []))
        extra_method_runs: List[Dict[str, Any]] = cfg.get("extra_method_runs", [])
        eval_split: str = cfg.get("eval_split", "val")
        max_zs_per_task = int(cfg.get("max_zs_per_task", 500 if eval_split == "test" else 100))
        max_mmlu_per_subj = int(cfg.get("max_mmlu_per_subj", 100))
        mmlu_subjects = cfg.get("mmlu_subjects", None)
        unbiased_probe_method: str = cfg.get("unbiased_probe_method", "")
        # Stage 6: 4-bit static methods whose rate does not depend on target_bits
        FIXED_W4_METHODS = {"w4_gptq_drq", "gptq_w4", "awq_w4"}
        # Any-Precision LLM: rate chosen at read time from cfg["anyprec_bits"], not by target_bits
        ANYPREC_SEED = {"anyprec_s2": 2, "anyprec_s3": 3}
        anyprec_bits: List[int] = [int(b) for b in cfg.get("anyprec_bits", [2, 3, 4])]

        def anyprec_points(m_name: str) -> List[int]:
            return [b for b in anyprec_bits if ANYPREC_SEED[m_name] <= b <= 4]

        # Build exact evaluation schedule per model: list of (seed, target_bits, method_name)
        def build_schedule() -> List[Tuple[int, float, str]]:
            sched: List[Tuple[int, float, str]] = []
            seen = set()
            for s_idx, cur_seed in enumerate(seeds_to_run):
                for b_idx, b_t in enumerate(target_bits_list):
                    for m_name in methods_to_run:
                        if m_name.split("+")[0] == "fp16" and (s_idx > 0 or b_idx > 0):
                            continue
                        if (m_name.split("+")[0] in FIXED_W4_METHODS or m_name in ANYPREC_SEED) and b_idx > 0:
                            continue
                        if m_name in seed0_only_methods and s_idx > 0:
                            continue
                        key = (cur_seed, round(float(b_t), 4), m_name)
                        if key not in seen:
                            seen.add(key)
                            sched.append((cur_seed, float(b_t), m_name))
            for ex in extra_method_runs:
                ex_m = str(ex["method"])
                ex_b = float(ex["target_bits"])
                for ex_s in ex.get("seeds", [seeds_to_run[0]]):
                    key = (int(ex_s), round(ex_b, 4), ex_m)
                    if key not in seen:
                        seen.add(key)
                        sched.append((int(ex_s), ex_b, ex_m))
            return sched

        schedule_per_model = build_schedule()
        switch_targets: List[float] = [float(t) for t in cfg.get("switch_targets", [])]
        n_points = sum(
            len(switch_targets) if m == "dynaslice_switch" else (len(anyprec_points(m)) if m in ANYPREC_SEED else 1)
            for _, _, m in schedule_per_model
        )
        # Generation (GSM8K + HumanEval) runs on the same quantized model right after its MC suite
        gen_methods = set(cfg.get("gen_methods", []))
        gen_bits = [float(b) for b in cfg.get("gen_bits", [cfg.get("target_bits", 2.50)])]

        def _wants_gen(m_name: str, b_t: float) -> bool:
            return m_name in gen_methods and any(abs(b_t - gb) < 1e-6 for gb in gen_bits)

        n_gen = sum(1 for _, b_t, m in schedule_per_model if _wants_gen(m, b_t))
        total_evals = len(models_to_run) * (n_points + n_gen)

        progress.plan([
            {"phase": "setup", "of": 1, "unit": "init"},
            {"phase": "self_check", "of": 9, "unit": "asserts"},
            {"phase": "benchmark", "of": total_evals, "unit": "runs"},
        ])

        run = progress.progress(phase="setup")
        with run.phase("setup", total=1, unit="init") as p_setup:
            ensure_dependencies()
            import torch
            import transformers
            import datasets
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from mapq.solvers import run_all_step0_asserts
            from mapq.dynaslice6 import run_dynaslice6_step0_asserts
            from mapq.eval_protocol import (
                quantize_lm_head,
                set_dynaslice_operating_point,
                evaluate_model_suite,
                load_heldout_test_datasets,
                load_locked_datasets,
                quantize_model_with_method,
            )

            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0

            env_info = {
                "commit": get_git_commit(),
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "cuda": torch.version.cuda if torch.cuda.is_available() else "none",
                "gpu": gpu_name,
                "gpu_count": gpu_count,
                "transformers": transformers.__version__,
                "datasets": datasets.__version__,
                "eval_split": eval_split,
            }
            print(f"[env] {json.dumps(env_info, ensure_ascii=False)}", flush=True)
            print(f"[config] {json.dumps(cfg, ensure_ascii=False)}", flush=True)
            p_setup.step(1)
            run.flush()

        current_stage = "self_check"
        with run.phase("self_check", total=9, unit="asserts") as p_chk:
            assert_metrics = run_all_step0_asserts(device)
            assert_metrics.update(run_dynaslice6_step0_asserts(device))
            from baselines.grinqh_ap import self_check as grinqh_ap_self_check
            assert_metrics.update(grinqh_ap_self_check())
            if gen_methods:
                from mapq.gen_eval import run_gen_step0_asserts
                assert_metrics.update(run_gen_step0_asserts())
            p_chk.step(9, step0_assert_ok=1)
            run.flush()
            print(f"[self_check] {json.dumps(assert_metrics, ensure_ascii=False)}", flush=True)

        current_stage = "benchmark"
        all_rows: List[Dict[str, Any]] = []
        primary_method = cfg["primary_method"]
        primary_bits = float(cfg.get("target_bits", 2.50))

        def _load_bundle(tok: Any, seed_val: int) -> Dict[str, Any]:
            if eval_split == "test":
                return load_heldout_test_datasets(
                    tok,
                    seed=seed_val,
                    n_calib=int(cfg.get("n_calib", 64)),
                    calib_seq_len=int(cfg.get("seq_len", 512)),
                    eval_seq_len=int(cfg.get("eval_seq_len", 2048)),
                    n_c4_seqs=int(cfg.get("n_c4_seqs", 64)),
                    max_zs_per_task=max_zs_per_task,
                    max_mmlu_per_subj=max_mmlu_per_subj,
                    mmlu_subjects=mmlu_subjects,
                )
            return load_locked_datasets(
                tok,
                seed=seed_val,
                n_calib=int(cfg.get("n_calib", 64)),
                seq_len=int(cfg.get("seq_len", 512)),
                n_val_seqs=int(cfg.get("n_val_seqs", 40)),
                max_zs_per_task=max_zs_per_task,
                mmlu_subjects=mmlu_subjects,
            )

        gen_bundle = None
        if gen_methods:
            from mapq.gen_eval import evaluate_open_ended_suite, load_open_ended_datasets
            gen_bundle = load_open_ended_datasets(
                n_gsm8k=int(cfg.get("n_gsm8k", 300)),
                n_humaneval=int(cfg.get("n_humaneval", 164)),
                n_fewshot_gsm8k=int(cfg.get("n_fewshot_gsm8k", 5)),
                seed=int(cfg.get("gen_data_seed", 0)),
            )
            print(f"[gen_datasets] gsm8k_n={len(gen_bundle['gsm8k_items'])} humaneval_n={len(gen_bundle['humaneval_items'])} "
                  f"data_seed={int(cfg.get('gen_data_seed', 0))}", flush=True)
        out_dir = Path(args.out)
        ckpt_manifest: List[Dict[str, Any]] = []

        done_count = 0
        with run.phase("benchmark", total=total_evals, unit="runs") as p_bench:
            for model_id in models_to_run:
                short_model = model_id.split("/")[-1]
                tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token

                bundles_by_seed: Dict[int, Dict[str, Any]] = {}
                ds_bundle_s0 = _load_bundle(tokenizer, seeds_to_run[0])
                if cfg.get("smoke_max_wt2_seqs"):  # smoke runs only: never set in a reported run
                    ds_bundle_s0["wt2_val_seqs"] = ds_bundle_s0["wt2_val_seqs"][: int(cfg["smoke_max_wt2_seqs"])]
                bundles_by_seed[seeds_to_run[0]] = ds_bundle_s0

                # Load FP16 model directly on GPU once to cache HF files & collect FP16 reference logits for per-token KL
                ref_model_gpu = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    dtype=torch.float16,
                    trust_remote_code=True,
                ).to(device)
                ref_model_gpu.eval()

                n_params = sum(p.numel() for p in ref_model_gpu.parameters())
                n_tensors = len(list(ref_model_gpu.state_dict().keys()))
                print(
                    f"[model] name={model_id} split={eval_split} params={n_params} tensors={n_tensors} "
                    f"calib_hash={ds_bundle_s0['calib_hash']} zs_n={len(ds_bundle_s0['zeroshot_items'])} "
                    f"shift_n={len(ds_bundle_s0['shift_items'])}",
                    flush=True,
                )

                ref_logits_list = []
                kl_v = ds_bundle_s0["kl_seqs"].to(device)
                with torch.no_grad():
                    for r_i in range(kl_v.shape[0]):
                        l_out = ref_model_gpu(kl_v[r_i : r_i + 1], use_cache=False).logits[:, :-1, :].detach().cpu()
                        ref_logits_list.append(l_out)
                fp16_ref_logits = torch.cat(ref_logits_list, dim=0)
                del ref_model_gpu, ref_logits_list
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                for cur_seed, b_target, method_name in schedule_per_model:
                    if cur_seed not in bundles_by_seed:
                        # Reuse the test sets from s0; regenerate ONLY calibration sequences for the new seed!
                        b_new = dict(ds_bundle_s0)
                        b_cal = _load_bundle(tokenizer, cur_seed) if eval_split != "test" else None
                        if eval_split == "test":
                            from datasets import load_dataset
                            import hashlib
                            wt2_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
                            train_text = "\n\n".join([t for t in wt2_train["text"] if len(t.strip()) > 0])
                            train_ids = tokenizer(train_text, return_tensors="pt").input_ids[0]
                            g_s = torch.Generator().manual_seed(cur_seed)
                            c_len = int(cfg.get("seq_len", 512))
                            n_c = int(cfg.get("n_calib", 64))
                            starts = torch.randint(0, train_ids.shape[0] - c_len - 1, (n_c,), generator=g_s)
                            c_seqs = torch.stack([train_ids[s : s + c_len] for s in starts], dim=0)
                            b_new["calib_seqs"] = c_seqs
                            b_new["calib_hash"] = hashlib.sha256(c_seqs.numpy().tobytes()).hexdigest()[:16]
                        else:
                            b_new = b_cal
                        bundles_by_seed[cur_seed] = b_new
                        print(f"[seed] model={short_model} seed={cur_seed} calib_hash={b_new['calib_hash']}", flush=True)

                    ds_bundle = bundles_by_seed[cur_seed]
                    t_m0 = time.time()
                    try:
                        work_model = AutoModelForCausalLM.from_pretrained(
                            model_id,
                            dtype=torch.float16,
                            trust_remote_code=True,
                            local_files_only=True,
                        ).to(device)
                    except Exception:
                        work_model = AutoModelForCausalLM.from_pretrained(
                            model_id,
                            dtype=torch.float16,
                            trust_remote_code=True,
                        ).to(device)
                    work_model.eval()

                    def _q_prog(blk_done: int, blk_tot: int, m_name: str, _sm: str = short_model) -> None:
                        if blk_done % 4 == 0 or blk_done == blk_tot:
                            print(f"[quant] model={_sm} method={m_name} block={blk_done}/{blk_tot}", flush=True)

                    use_probe = (
                        bool(unbiased_probe_method)
                        and (method_name == unbiased_probe_method)
                        and (cur_seed == seeds_to_run[0])
                        and (abs(b_target - primary_bits) < 1e-3)
                        and ("heldout_probe_seqs" in ds_bundle)
                    )
                    # "<method>+qhead" also quantizes lm_head (Jetson quantized-head mode);
                    # "dynaslice_switch" quantizes DynaSlice once at b_target, then evaluates every
                    # cfg["switch_targets"] read rate by rescaling its thresholds (single checkpoint).
                    base_method = method_name.split("+")[0]
                    quant_method = "dynaslice_v2_222_lagr" if base_method == "dynaslice_switch" else base_method
                    q_info = quantize_model_with_method(
                        work_model,
                        ds_bundle["calib_seqs"],
                        method=quant_method,
                        target_bits=float(b_target),
                        device=device,
                        group_size=int(cfg.get("group_size", 128)),
                        allowed_depths_override=cfg.get("allowed_depths"),
                        progress_cb=_q_prog,
                        heldout_probe_seqs=(ds_bundle["heldout_probe_seqs"] if use_probe else None),
                    )
                    if "dynaslice_telemetry" in q_info:
                        print(
                            f"[telemetry] model={short_model} method={method_name} seed={cur_seed} "
                            f"{json.dumps(q_info['dynaslice_telemetry'], ensure_ascii=False)}",
                            flush=True,
                        )
                    if "unbiased_layer_coding_gain" in q_info:
                        recs = q_info["unbiased_layer_coding_gain"]
                        mean_g = sum(r["G_ho"] for r in recs) / max(len(recs), 1)
                        mean_db = sum(r["emp_gain_db_ho"] for r in recs) / max(len(recs), 1)
                        print(
                            f"[unbiased_cg_b8] model={short_model} layers={len(recs)} "
                            f"mean_G_ho={mean_g:.4f} mean_emp_gain_db_ho={mean_db:+.3f} dB",
                            flush=True,
                        )

                    if method_name.endswith("+qhead"):
                        q_info.update(quantize_lm_head(
                            work_model, ds_bundle["calib_seqs"], quant_method, float(b_target), device,
                            group_size=int(cfg.get("group_size", 128)),
                        ))
                        print(f"[qhead] model={short_model} method={method_name} head={type(work_model.lm_head).__name__} {q_info['head_calib_time_s']}s", flush=True)
                    if base_method == "dynaslice_switch":
                        eval_points = [(t, {}) for t in switch_targets]
                    elif base_method in ANYPREC_SEED:
                        eval_points = [(float(b), {"anyprec_bits": b}) for b in anyprec_points(base_method)]
                    else:
                        eval_points = [(float(b_target), None)]

                    for op_bits, op_info in eval_points:
                        if cfg.get("skip_mc"):  # generation-only configs
                            continue
                        if op_info is not None and "anyprec_bits" in op_info:
                            from baselines.anyprec_fakequant import set_anyprec_bits
                            op_info.update(set_anyprec_bits(work_model, op_info["anyprec_bits"]))
                        elif op_info is not None:
                            if abs(op_bits - float(b_target)) < 1e-6:
                                for mod_ds in work_model.modules():
                                    if hasattr(mod_ds, "_base_thresholds"):
                                        mod_ds.hull_thresholds = tuple(mod_ds._base_thresholds)
                                op_info.update({"threshold_scale": 1.0, "calib_read_bits": None})
                            else:
                                op_info.update(set_dynaslice_operating_point(
                                    work_model, ds_bundle["calib_seqs"], op_bits, device,
                                    group_size=int(cfg.get("group_size", 128)),
                                ))
                            print(f"[switch] model={short_model} seed={cur_seed} source={b_target:.2f}b target={op_bits:.2f}b {json.dumps(op_info)}", flush=True)
                        metrics = evaluate_model_suite(
                            work_model,
                            tokenizer,
                            ds_bundle,
                            fp16_ref_logits=fp16_ref_logits,
                            device=device,
                            group_size=int(cfg.get("group_size", 128)),
                        )
                        elapsed_m = round(time.time() - t_m0, 2)
                        peak_mem_gb = (
                            round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 2)
                            if torch.cuda.is_available()
                            else 0.0
                        )

                        eff_target_rec = 16.0 if base_method == "fp16" else (4.0 if base_method in FIXED_W4_METHODS else float(op_bits))
                        row_rec: Dict[str, Any] = {
                            "model": short_model,
                            "method": method_name,
                            "seed": cur_seed,
                            "source_bits": (float(b_target) if op_info is not None else None),
                            "op_info": op_info,
                            "eval_split": eval_split,
                            "target_bits": eff_target_rec,
                            "eff_bits": metrics["eff_bits"],
                            "raw_weight_bits": metrics["raw_weight_bits"],
                            "meta_bits": metrics["meta_bits"],
                            "stored_bits": metrics["stored_bits"],
                            "task_bits": metrics["task_bits"],
                            "wt2_val_ppl": metrics["wt2_val_ppl"],
                            "ood_val_ppl": metrics["ood_val_ppl"],
                            "kl_div_fp16": metrics["kl_div_fp16"],
                            "kl_nats_per_tok": metrics["kl_nats_per_tok"],
                            "zeroshot_val_acc": metrics["zeroshot_val_acc"],
                            "shift_val_acc": metrics["shift_val_acc"],
                            "combined_acc": metrics["combined_acc"],
                            "dram_mb_per_tok": metrics["dram_mb_per_tok"],
                            "stored_mb": metrics["stored_mb"],
                            "orin_nano_15w_tok_s": metrics["orin_nano_15w_tok_s"],
                            "orin_nano_super_tok_s": metrics["orin_nano_super_tok_s"],
                            "orin_nano_j_per_tok": metrics["orin_nano_j_per_tok"],
                            "gemv_layer_ms": metrics["gemv_layer_ms"],
                            "calib_time_s": q_info["calibration_time_s"],
                            "run_time_s": elapsed_m,
                            "peak_mem_gb": peak_mem_gb,
                            "task_breakdown": metrics["task_breakdown"],
                            "zs_hits": metrics["zs_hits"],
                            "shift_hits": metrics["shift_hits"],
                            "zs_task_hits": metrics["zs_task_hits"],
                        }
                        row_rec.update({k: v for k, v in q_info.items() if k.startswith(("grinqh_", "head_"))})
                        if cur_seed == seeds_to_run[0] and "layer_budgets" in q_info:
                            row_rec["layer_budgets"] = q_info["layer_budgets"]
                        if cur_seed == seeds_to_run[0] and "layer_theory_records" in q_info:
                            row_rec["layer_theory_records"] = q_info["layer_theory_records"]
                        if "unbiased_layer_coding_gain" in q_info:
                            row_rec["unbiased_layer_coding_gain"] = q_info["unbiased_layer_coding_gain"]
                        for k_seq in ("wt2_seq_nll", "ood_seq_nll", "kl_seq"):
                            row_rec[k_seq] = metrics[k_seq]
                        all_rows.append(row_rec)
                        print("[hits] " + json.dumps({k: row_rec.get(k) for k in (
                            "model", "method", "seed", "target_bits", "zs_hits", "shift_hits", "zs_task_hits",
                            "wt2_seq_nll", "ood_seq_nll", "kl_seq")}), flush=True)

                        tb = metrics["task_bits"]
                        seed_sfx = f":s{cur_seed}" if len(seeds_to_run) > 1 else ""
                        print(
                            f"[eval {done_count+1}/{total_evals}] model={short_model} method={method_name} "
                            f"seed={cur_seed} b_wt2={tb['wt2']['eff']:.3f} b_ood={tb['ood']['eff']:.3f} "
                            f"b_zs={tb['zs']['eff']:.3f} b_mmlu={tb['shift']['eff']:.3f} stored={metrics['stored_bits']:.3f}b "
                            f"wt2_ppl={metrics['wt2_val_ppl']:.3f} ood_ppl={metrics['ood_val_ppl']:.3f} "
                            f"kl_tok={metrics['kl_nats_per_tok']:.5f} zs_acc={metrics['zeroshot_val_acc']:.2f} "
                            f"mmlu5={metrics['shift_val_acc']:.2f} | {elapsed_m:.1f}s mem={peak_mem_gb}G",
                            flush=True,
                        )

                        p_bench.row(
                            "results",
                            case_key=f"{short_model}:{method_name}@{eff_target_rec:.2f}b{seed_sfx}",
                            model=short_model,
                            method=method_name,
                            eff_bits=metrics["eff_bits"],
                            wt2_val_ppl=metrics["wt2_val_ppl"],
                            ood_val_ppl=metrics["ood_val_ppl"],
                            combined_acc=metrics["combined_acc"],
                            zeroshot_val_acc=metrics["zeroshot_val_acc"],
                            shift_val_acc=metrics["shift_val_acc"],
                            kl_div_fp16=metrics["kl_div_fp16"],
                            dram_mb_per_tok=metrics["dram_mb_per_tok"],
                            orin_nano_15w_tok_s=metrics["orin_nano_15w_tok_s"],
                        )

                        done_count += 1
                        p_bench.step(
                            done_count,
                            wt2_val_ppl=metrics["wt2_val_ppl"],
                            ood_val_ppl=metrics["ood_val_ppl"],
                            combined_acc=metrics["combined_acc"],
                            eff_bits=metrics["eff_bits"],
                            orin_nano_15w_tok_s=metrics["orin_nano_15w_tok_s"],
                        )
                        run.flush()

                    if cfg.get("save_checkpoints", False):
                        from mapq.ckpt import save_quantized_checkpoint
                        rec = save_quantized_checkpoint(
                            work_model, out_dir / "ckpt" / short_model / f"{method_name}@{float(b_target):.2f}b_s{cur_seed}",
                            meta={"model": model_id, "method": method_name, "target_bits": float(b_target), "seed": cur_seed,
                                  "calib_hash": ds_bundle["calib_hash"], "commit": get_git_commit(),
                                  **{k: v for k, v in q_info.items() if k.startswith("grinqh_")}},
                        )
                        ckpt_manifest.append(rec)
                        print(f"[ckpt] {json.dumps(rec)}", flush=True)

                    if gen_bundle is not None and _wants_gen(method_name, float(b_target)):
                        t_g0 = time.time()
                        g_met = evaluate_open_ended_suite(
                            work_model, tokenizer, gen_bundle, device=device,
                            group_size=int(cfg.get("group_size", 128)),
                            max_new_tokens_gsm8k=int(cfg.get("max_new_tokens_gsm8k", 256)),
                            max_new_tokens_humaneval=int(cfg.get("max_new_tokens_humaneval", 256)),
                            batch_size=int(cfg.get("gen_batch_size", 24)),
                        )
                        g_row = {"model": short_model, "method": method_name, "seed": cur_seed, "target_bits": float(b_target),
                                 "calib_hash": ds_bundle["calib_hash"], "kind": "gen", "run_time_s": round(time.time() - t_g0, 1), **g_met}
                        all_rows.append(g_row)
                        print(f"[gen {done_count+1}/{total_evals}] model={short_model} method={method_name}@{float(b_target):.2f}b "
                              f"seed={cur_seed} eff_gsm={g_met['gsm8k_eff_bits']:.3f} eff_he={g_met['humaneval_eff_bits']:.3f} "
                              f"GSM8K={g_met['gsm8k_acc']:.2f}% (strict={g_met['gsm8k_strict_acc']:.2f}%, rep={g_met['gsm8k_rep4_rate']:.1f}%) "
                              f"HumanEval={g_met['humaneval_pass1']:.2f}% (syn={g_met['humaneval_syntax_ok']:.1f}%) | {g_row['run_time_s']}s", flush=True)
                        print("[hits] " + json.dumps({k: g_row.get(k) for k in (
                            "model", "method", "seed", "target_bits", "calib_hash", "gsm8k_hits", "gsm8k_strict_hits",
                            "humaneval_hits")}), flush=True)
                        done_count += 1
                        p_bench.step(done_count, gsm8k_acc=g_met["gsm8k_acc"], humaneval_pass1=g_met["humaneval_pass1"])
                        run.flush()

                    del work_model
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                del fp16_ref_logits, bundles_by_seed
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            target_models_short = [m.split("/")[-1] for m in cfg.get("headline_models", models_to_run)]
            mc_rows = [r for r in all_rows if r.get("kind") != "gen"]
            primary_rows = [
                r
                for r in mc_rows
                if r["method"] == primary_method
                and r["model"] in target_models_short
                and abs(r["target_bits"] - primary_bits) < 1e-3
            ]
            if not primary_rows:
                primary_rows = [r for r in mc_rows if r["method"] == primary_method]

            mean_wt2_ppl = round(sum(r["wt2_val_ppl"] for r in primary_rows) / max(len(primary_rows), 1), 4)
            mean_ood_ppl = round(sum(r["ood_val_ppl"] for r in primary_rows) / max(len(primary_rows), 1), 4)
            mean_comb_acc = round(sum(r["combined_acc"] for r in primary_rows) / max(len(primary_rows), 1), 2)
            mean_zs_acc = round(sum(r["zeroshot_val_acc"] for r in primary_rows) / max(len(primary_rows), 1), 2)
            mean_shift_acc = round(sum(r["shift_val_acc"] for r in primary_rows) / max(len(primary_rows), 1), 2)
            mean_kl = round(sum(r["kl_nats_per_tok"] for r in primary_rows) / max(len(primary_rows), 1), 6)
            mean_eff_bits = round(sum(r["eff_bits"] for r in primary_rows) / max(len(primary_rows), 1), 3)
            mean_orin_tok_s = round(sum(r["orin_nano_15w_tok_s"] for r in primary_rows) / max(len(primary_rows), 1), 2)

            p_bench.step(
                done_count,
                headline_comb_acc=mean_comb_acc,
                headline_wt2_ppl=mean_wt2_ppl,
                headline_ood_ppl=mean_ood_ppl,
                headline_zs_acc=mean_zs_acc,
                headline_shift_acc=mean_shift_acc,
                headline_kl_div=mean_kl,
                headline_eff_bits=mean_eff_bits,
                headline_orin_tok_s=mean_orin_tok_s,
            )

        total_wall_s = round(time.time() - t_start, 2)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"

        summary_payload = {
            "experiment": cfg.get("experiment_name", "experiment"),
            "eval_split": eval_split,
            "commit": get_git_commit(),
            "primary_method": primary_method,
            "target_bits": primary_bits,
            "headline_comb_acc": mean_comb_acc,
            "headline_wt2_ppl": mean_wt2_ppl,
            "headline_ood_ppl": mean_ood_ppl,
            "headline_zs_acc": mean_zs_acc,
            "headline_shift_acc": mean_shift_acc,
            "headline_kl_div": mean_kl,
            "headline_eff_bits": mean_eff_bits,
            "headline_orin_tok_s": mean_orin_tok_s,
            "step0_asserts": assert_metrics,
            "total_wall_time_s": total_wall_s,
            "all_results": all_rows,
            "checkpoints": ckpt_manifest,
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        heavy_keys = {
            "layer_theory_records",
            "unbiased_layer_coding_gain",
            "layer_budgets",
            "zs_hits",
            "shift_hits",
            "zs_task_hits",
            "wt2_seq_nll",
            "ood_seq_nll",
            "kl_seq",
            "gsm8k_hits",
            "gsm8k_strict_hits",
            "humaneval_hits",
        }
        compact_payload = dict(summary_payload)
        compact_payload["all_results"] = [
            {k: v for k, v in r.items() if k not in heavy_keys} for r in all_rows
        ]
        print(f"[result] {json.dumps(compact_payload, ensure_ascii=False)}", flush=True)

    except Exception as exc:
        print(f"[fail] stage={current_stage} error={type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
