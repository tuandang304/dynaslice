"""Jetson Orin Nano end-to-end batch-1 decode benchmark with real quantized weights (v19).

  run    : orchestrator (reads config.json); quantizes on the device, caches packed weights, benchmarks.
  quant  : one (model, method): frozen quantize_model_with_method -> packed export + PyTorch reference decode.
  qhead  : one (model, method): frozen quantize_lm_head on the captured head inputs -> packed head.
  bench  : one (model, method): CUDA decode engine, kernel checks, logits vs reference, tok/s, J/token.
Each step runs in its own process so an out-of-memory kill on the 8 GB board loses one step, not the run.
"""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FORMAT = 1  # bump when the export format changes (invalidates the on-device cache)
FROZEN = ["mapq/dynaslice6.py", "mapq/eval_protocol.py", "mapq/solvers.py", "mapq/bitplane_kernel.py", "mapq/wina_baseline.py"]


def code_hash() -> str:
    h = hashlib.sha256(str(FORMAT).encode())
    for f in FROZEN:
        h.update((ROOT / f).read_bytes())
    return h.hexdigest()[:10]


def seeded(cfg, x):
    """Per-row calibration seed (method entry "seed") overrides the config's; it is part of the cache key."""
    return {**cfg, "seed": x["seed"]} if "seed" in x else cfg


def seed_args(x):
    return ["--seed", str(x["seed"])] if "seed" in x else []


def cache_dir(cfg, model_id, tag) -> Path:
    base = Path(os.path.expanduser(cfg.get("cache_dir", "~/.cache/dynaslice-e2e")))
    key = f"s{cfg.get('seed', 0)}_n{cfg.get('n_calib', 64)}x{cfg.get('calib_seq_len', 512)}_{code_hash()}"
    return base / model_id.replace("/", "__") / key / tag


def mem_str():
    """Free system memory (CPU and GPU share it on Tegra) and this process's torch allocator state."""
    avail = next((int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemAvailable")), -1)
    free = next((int(l.split()[1]) // 1024 for l in open("/proc/meminfo") if l.startswith("MemFree")), -1)
    rss = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/self/status") if l.startswith(("RssAnon", "RssFile"))}
    s = f"avail_MB={avail} free_MB={free} rss_anon_MB={rss.get('RssAnon', -1)} rss_file_MB={rss.get('RssFile', -1)}"
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_initialized():
        t = sys.modules["torch"].cuda
        s += f" torch_alloc_MB={t.memory_allocated() // 2**20} torch_reserved_MB={t.memory_reserved() // 2**20}"
    return s


def release_host_memory(drop_cache=True):
    """Give freed heap (tokenizer buffers) back to the OS and drop the page cache: on Tegra, GPU allocations come from
    the same DRAM and NvMap allocations have failed with ENOMEM while GBs sat in reclaimable cache."""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    if drop_cache:
        subprocess.run(["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], capture_output=True)


class BlockStreamer:
    """Keeps only the decoder block being run in GPU memory; every other block lives in disk-backed mmapped CPU tensors
    (reclaimable page cache, not anonymous DRAM). The 8 GB board cannot hold the fp16 model, the CUDA runtime and the
    GPTQ/DynaSlice solver workspace at once. The frozen quantizer only touches the block it is working on, and its
    `.cpu()` weight copies of not-yet-loaded blocks are then no-op views of the mmapped tensors."""

    def __init__(self, layers, tmp: Path):
        import torch
        self.layers, self.tmp, self.cur, self.n = list(layers), tmp, None, 0
        self.files = {}
        tmp.mkdir(parents=True, exist_ok=True)
        for i, layer in enumerate(layers):
            layer.register_forward_pre_hook(lambda _m, _a, i=i: self.load(i))
        self.torch = torch
        self.snap = {}

    def load(self, i):
        if self.cur == i:
            return
        if self.cur is not None:
            self.evict(self.cur)
        self.snap = {key: (id(m), t.detach()) for key, m, _k, _n, t in self._tensors(self.layers[i]) if not t.is_cuda}
        self.layers[i].to("cuda")
        self.cur = i

    @staticmethod
    def _tensors(mod):
        for mn, m in mod.named_modules():
            for kind in ("_parameters", "_buffers"):
                for k, t in getattr(m, kind).items():
                    if t is not None:
                        yield f"{mn}|{kind}|{k}", m, kind, k, t

    @staticmethod
    def assign(mod, tensors):
        import torch
        for key, m, kind, k, _t in list(BlockStreamer._tensors(mod)):
            if key in tensors:
                v = tensors[key]
                getattr(m, kind)[k] = torch.nn.Parameter(v, requires_grad=False) if kind == "_parameters" else v

    def evict(self, i):
        torch = self.torch
        mod = self.layers[i]
        keep, sd = {}, {}
        for key, m, _k, _n, t in self._tensors(mod):
            if not t.is_cuda:
                continue
            if self.cur == i and key in self.snap and self.snap[key][0] == id(m):
                keep[key] = self.snap[key][1]  # unchanged since load: back to its mmapped copy, no write
            else:
                sd[key] = t.detach().cpu()
        self.assign(mod, keep)
        if sd:
            self.n += 1
            f = self.tmp / f"L{i}_{self.n}.pt"
            torch.save(sd, f)
            self.assign(mod, torch.load(f, mmap=True))
            if i in self.files:
                os.remove(self.files[i])  # safe while mapped: the inode lives until unmapped
            self.files[i] = f
        if self.cur == i:
            self.cur = None
        torch.cuda.empty_cache()


def streamed_model(model_id: str, store: Path, tmp: Path):
    """fp16 model whose embedding, decoder blocks and LM head stream from a disk store (built once per model)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from engine import load_hf_tensors_cpu
    cfg = AutoConfig.from_pretrained(model_id)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16, attn_implementation="sdpa")
    model.eval()
    layers = model.model.layers
    store.mkdir(parents=True, exist_ok=True)
    if not (store / "done").exists():
        for i, layer in enumerate(layers):
            pre = f"model.layers.{i}."
            t = load_hf_tensors_cpu(model_id, lambda k: k.startswith(pre))
            sd = {}
            for key, m, kind, k, _ in BlockStreamer._tensors(layer):
                mn = key.split("|")[0]
                hf = pre + (mn + "." if mn else "") + k
                sd[key] = t.pop(hf).to(torch.float16).contiguous()
            assert not t, f"unmapped checkpoint tensors: {list(t)[:4]}"
            torch.save(sd, store / f"L{i}.pt")
            del sd
        rest = {k: v.to(torch.float16).contiguous()
                for k, v in load_hf_tensors_cpu(model_id, lambda k: not k.startswith("model.layers.")).items()}
        torch.save(rest, store / "rest.pt")
        del rest
        (store / "done").write_text("ok")
    for i, layer in enumerate(layers):
        BlockStreamer.assign(layer, torch.load(store / f"L{i}.pt", mmap=True))
    rest = torch.load(store / "rest.pt", mmap=True)
    P = lambda t: torch.nn.Parameter(t, requires_grad=False)
    model.model.embed_tokens._parameters["weight"] = P(rest["model.embed_tokens.weight"])
    # tied head: its own Parameter over the same mmapped storage, so each streams independently
    model.lm_head._parameters["weight"] = P(rest.get("lm_head.weight", rest["model.embed_tokens.weight"]))
    model.model.norm._parameters["weight"] = P(rest["model.norm.weight"].to("cuda"))
    model.model.rotary_emb = type(model.model.rotary_emb)(config=model.config).to("cuda")
    for n, t in list(model.named_parameters()) + list(model.named_buffers()):
        assert not t.is_meta, f"{n} was not loaded"
    return model, BlockStreamer([model.model.embed_tokens, *layers, model.lm_head], tmp)


def atomic_save(obj, path: Path):
    import torch
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------- data ----
def load_data(tok, cfg):
    """Calibration exactly as mapq.eval_protocol.load_heldout_test_datasets; prompt = WikiText-2 test prefix."""
    import torch
    from datasets import load_dataset
    tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    train_ids = tok("\n\n".join([t for t in tr["text"] if len(t.strip()) > 0]), return_tensors="pt").input_ids[0]
    test_ids = tok("\n\n".join([t for t in te["text"] if len(t.strip()) > 0]), return_tensors="pt").input_ids[0]
    seq, n = int(cfg.get("calib_seq_len", 512)), int(cfg.get("n_calib", 64))
    g = torch.Generator()
    g.manual_seed(int(cfg.get("seed", 0)))
    starts = torch.randint(0, train_ids.shape[0] - seq - 1, (n,), generator=g)
    calib = torch.stack([train_ids[s: s + seq] for s in starts], dim=0)
    chash = hashlib.sha256(calib.numpy().tobytes()).hexdigest()[:16]
    prompt = test_ids[: int(cfg.get("kv_depth", 512))].clone()
    return calib, chash, prompt


# --------------------------------------------------------------- export ----
def export_ds(mod):
    c = lambda t: t.detach().cpu().clone()
    return {"kind": "ds", "M": mod.out_features, "D": mod.in_features, "n_heavy": mod.n_heavy_ch,
            "hull_depths": list(mod.hull_depths), "hull_thresholds": list(mod.hull_thresholds),
            "W_s2": c(mod.W_s2), "W_b2": c(mod.W_b2), "W_b3": c(mod.W_b3), "W_r2": c(mod.W_r2), "scales": c(mod.scales),
            "lut2": c(mod.lut2), "lut4": c(mod.lut4), "lut_res": c(mod.lut_res), "perm": c(mod.perm),
            "inv_eq_d": c(mod.inv_eq_d), "col_gamma": c(mod.col_gamma),
            "bias": c(mod.bias_vec) if mod.bias_vec is not None else None}


def export_w4(mod, cap, kind, tau=None):
    """cap = (packed nibbles [M, D/2], scales fp32 [M, G], zeros fp32 [M, G]) or Path to it, captured from quantize_gptq_layer."""
    import torch
    q8, S, Z = torch.load(cap) if isinstance(cap, Path) else cap
    q = torch.stack([q8 & 15, q8 >> 4], dim=2).reshape(q8.shape[0], -1).float()
    deq = S.repeat_interleave(128, dim=1)[:, : q.shape[1]] * (q - Z.repeat_interleave(128, dim=1)[:, : q.shape[1]])
    w_hat = mod.w_hat.detach().float().cpu()
    err = float((deq - w_hat).abs().max())
    assert err <= 2e-3 * float(w_hat.abs().max()) + 1e-5, f"captured GPTQ codes do not reproduce w_hat (err={err})"
    b = getattr(mod, "bias", None)
    return {"kind": kind, "M": q8.shape[0], "D": q.shape[1], "q": q8, "S": S.half(), "Z": Z.half(), "tau": tau,
            "bias": b.detach().cpu().clone() if b is not None else None, "deq_check_err": err}


def install_gptq_capture(ep, tmp: Path = None):
    import torch
    caps = []
    orig = ep.quantize_gptq_layer
    if tmp is not None:
        tmp.mkdir(parents=True, exist_ok=True)

    def wrapped(*a, **k):
        r = orig(*a, **k)
        q = r[1].to(torch.uint8)
        tup = ((q[:, 0::2] | (q[:, 1::2] << 4)).cpu(), r[2].float().cpu(), r[3].float().cpu())
        if tmp is not None:
            f = tmp / f"cap_{len(caps)}.pt"
            torch.save(tup, f)
            caps.append(f)
        else:
            caps.append(tup)
        del q, tup
        return r
    ep.quantize_gptq_layer = wrapped
    return caps


def install_mem_trace(ep, short, tag):
    """[mem] line before each per-layer solve of the first two blocks (locates an out-of-memory)."""
    n = [0]
    for fn in ("quantize_gptq_layer", "quantize_dynaslice6_layer"):
        orig = getattr(ep, fn)

        def traced(*a, _orig=orig, _fn=fn, **k):
            n[0] += 1
            release_host_memory(drop_cache=False)
            sys.modules["torch"].cuda.empty_cache()  # solver workspace starts unfragmented (no allocator retry on Tegra)
            if n[0] <= 14:
                print(f"[mem] stage={_fn} call={n[0]} model={short} tag={tag} w={tuple(a[0].shape)} {mem_str()}", flush=True)
            return _orig(*a, **k)
        setattr(ep, fn, traced)


def _is_oom(e):
    return "out of memory" in str(e).lower() or "NVML_SUCCESS" in str(e) or type(e).__name__ == "OutOfMemoryError"


def lean_safe_cholesky_inv_upper(H, damp_ratio=0.01):
    """mapq.solvers._safe_cholesky_inv_upper with the same ops in the same order (bitwise-identical results, asserted
    on the device before use) but without its dense d x d identity and with temporaries freed early: about half the
    peak memory, which decides whether DynaSlice's down_proj solve fits in the 8 GB board. Unlike the original, an
    out-of-memory error inside the try is raised, never mistaken for a non-SPD matrix and retried with more damping."""
    import torch
    n = H.shape[0]
    H_clean = torch.nan_to_num(H.to(torch.float32), nan=0.0, posinf=1e6, neginf=-1e6)
    s = H_clean + H_clean.t()
    del H_clean
    H_clean = s.mul_(0.5)                       # == 0.5 * (H_clean + H_clean.t())
    diag_h = torch.diag(H_clean)
    pos_diag = diag_h[diag_h > 1e-10]
    mean_diag = float(pos_diag.mean().item()) if pos_diag.numel() > 0 else 1.0
    mean_diag = max(mean_diag, 1e-6)
    for ratio in (damp_ratio, max(0.05, damp_ratio * 5.0), 0.2, 0.5):
        H_damped = H_clean + 0.0                # off-diagonal: H + 0*c exactly as with the dense eye
        H_damped.diagonal().add_(ratio * mean_diag + 1e-6)
        try:
            L = torch.linalg.cholesky(H_damped)
            del H_damped
            H_inv = torch.cholesky_inverse(L)
            del L
            s = H_inv + H_inv.t()
            del H_inv
            H_inv = s.mul_(0.5)
            U_chol = torch.linalg.cholesky(H_inv, upper=True)
            return H_inv, U_chol
        except RuntimeError as e:
            if _is_oom(e):
                raise MemoryError(f"out of memory inside the Cholesky solve (n={n})") from e
            continue
    diag_safe = torch.clamp(diag_h, min=1e-4) + 0.1 * mean_diag
    H_inv = torch.diag(1.0 / diag_safe)
    U_chol = torch.diag(torch.rsqrt(diag_safe))
    return H_inv, U_chol


def install_lean_cholesky():
    """Self-test (bitwise equality with the frozen helper on SPD, rank-deficient and indefinite inputs), then use the
    lean twin inside both mapq.solvers and mapq.dynaslice6."""
    import torch
    import mapq.dynaslice6 as ds6
    import mapq.solvers as sv
    orig_fn = sv._safe_cholesky_inv_upper
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(768, 512, device="cuda", generator=g)
    x[5:9] = 0.0
    cases = [x @ x.t() / 512, (x[:, :100] @ x[:, :100].t()) / 100, torch.randn(768, 768, device="cuda", generator=g)]
    for i, Hc in enumerate(cases):
        for dr in (0.01, 0.0):
            a, b = orig_fn(Hc, damp_ratio=dr), lean_safe_cholesky_inv_upper(Hc, damp_ratio=dr)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), f"lean Cholesky differs (case {i}, damp {dr})"
    sv._safe_cholesky_inv_upper = lean_safe_cholesky_inv_upper
    ds6._safe_cholesky_inv_upper = lean_safe_cholesky_inv_upper
    del x, cases
    torch.cuda.empty_cache()
    print("[lean] _safe_cholesky_inv_upper twin: bitwise-equal on 6 test cases; used in mapq.solvers + mapq.dynaslice6", flush=True)


class _BudgetsSaved(Exception):
    pass


def install_budget_split(ep, path: Path, phase: str):
    """DynaSlice's Lagrangian layer-budget pre-pass runs in its own process (phase "budgets": the frozen allocator is
    called as-is, its result and every argument are saved, then the process exits). The quantizing process reuses that
    exact result after asserting identical arguments. Same computation; the pre-pass's leftover memory (~1.5 GB on this
    board) dies with its process instead of starving the down_proj solve."""
    orig = ep.allocate_dynaslice6_lagrangian_budgets_streaming

    def args_of(k):
        return {n: (list(v) if isinstance(v, tuple) else v) for n, v in k.items() if n not in ("model", "calib_seqs", "device")}

    def save(*a, **k):
        assert not a, "expected keyword arguments only"
        b = orig(**k)
        atomic_json(path, {"args": args_of(k), "budgets": {n: float(v) for n, v in b.items()}})
        raise _BudgetsSaved()

    def load(*a, **k):
        assert not a, "expected keyword arguments only"
        saved = json.loads(path.read_text())
        assert saved["args"] == args_of(k), f"budget args differ: {saved['args']} vs {args_of(k)}"
        return saved["budgets"]
    ep.allocate_dynaslice6_lagrangian_budgets_streaming = save if phase == "budgets" else load


def atomic_json(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def meter_bits(model):
    """Weighted mean of metered read bits/weight over DynaSlice / TEAL layers (PyTorch reference meters)."""
    num = den = 0.0
    for m in model.modules():
        if hasattr(m, "total_tokens_metered") and getattr(m, "total_tokens_metered", 0) > 0 and hasattr(m, "in_features"):
            w = m.in_features * m.out_features
            num += w * m.total_weight_bits_read / m.total_tokens_metered
            den += w
    return num / den if den else None


def reset_meters(model):
    for m in model.modules():
        if hasattr(m, "total_tokens_metered"):
            m.total_tokens_metered, m.total_weight_bits_read = 0, 0.0


# ---------------------------------------------------------------- quant ----
def cmd_quant(a, cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import mapq.eval_protocol as ep
    from mapq.dynaslice6 import DynaSlice6Linear
    stage = "quant_setup"
    out = cache_dir(cfg, a.model, a.tag)
    out.mkdir(parents=True, exist_ok=True)
    short = a.model.split("/")[-1]
    try:
        dev = torch.device("cuda:0")
        base = Path(os.path.expanduser(cfg.get("cache_dir", "~/.cache/dynaslice-e2e"))) / a.model.replace("/", "__")
        dpath = base / f"data_s{cfg.get('seed', 0)}_n{cfg.get('n_calib', 64)}x{cfg.get('calib_seq_len', 512)}_p{cfg.get('kv_depth', 512)}.pt"
        if not dpath.exists():  # tokenizing WikiText costs ~0.5 GB of heap; do it once per model
            base.mkdir(parents=True, exist_ok=True)
            atomic_save(load_data(AutoTokenizer.from_pretrained(a.model), cfg), dpath)
        calib, chash, prompt = torch.load(dpath)
        release_host_memory()
        print(f"[mem] stage=before_model model={short} tag={a.tag} {mem_str()}", flush=True)
        tmp = base / f"stream_tmp_{os.getpid()}"
        model, streamer = streamed_model(a.model, base / "fp16_store_v2", tmp)
        release_host_memory()
        print(f"[mem] stage=model_loaded model={short} tag={a.tag} {mem_str()}", flush=True)
        names = [(b, n) for b, blk in enumerate(model.model.layers) for n in ep.get_linear_layers_in_block(blk)]
        info = {"model": a.model, "tag": a.tag, "method": a.method, "bits": a.bits, "calib_hash": chash}
        t0 = time.time()
        if os.environ.get("DYNASLICE_E2E_FROM_BODY"):
            # packed DynaSlice state quantized elsewhere (off-device): rebuild the frozen PyTorch modules from it
            stage = "rebuild"
            body = torch.load(out / "body.pt")
            assert body["info"]["calib_hash"] == chash, "transferred body used different calibration tokens"
            for blk, specs in zip(model.model.layers, body["layers"]):
                for n, spec in specs.items():
                    assert spec["kind"] == "ds", f"only DynaSlice bodies are rebuilt, got {spec['kind']}"
                    ep.set_submodule(blk, n, ref_module(spec, 0, spec["M"], dev="cpu"))
            info.update({k: v for k, v in body["info"].items() if k != "tag"}, rebuilt_from_body=True)
            del body
        elif a.method != "fp16":
            stage = "quantize"
            caps = install_gptq_capture(ep, tmp) if a.method in ("gptq_w4", "teal_gptq_w4") else None
            install_mem_trace(ep, short, a.tag)
            install_lean_cholesky()
            if "dynaslice" in a.method:
                install_budget_split(ep, out / "budgets.json", os.environ.get("DYNASLICE_E2E_PHASE", "quant"))

            def prog(done, tot, _m):
                release_host_memory(drop_cache=(done % 4 == 0))
                print(f"[quant] model={short} tag={a.tag} block={done}/{tot} t={time.time() - t0:.0f}s {mem_str()}", flush=True)
            with torch.no_grad():
                try:
                    q_info = ep.quantize_model_with_method(model, calib, method=a.method, target_bits=float(a.bits),
                                                           device=dev, group_size=int(cfg.get("group_size", 128)),
                                                           progress_cb=prog)
                except _BudgetsSaved:
                    print(f"[budgets] model={short} tag={a.tag} saved={out / 'budgets.json'} t={time.time() - t0:.0f}s", flush=True)
                    return
            info["quant_time_s"] = round(time.time() - t0, 1)
            info["telemetry"] = q_info.get("dynaslice_telemetry")
            stage = "export"
            layers = []
            errs = []
            for b, blk in enumerate(model.model.layers):
                specs = {}
                for n, mod in blk.named_modules():
                    if isinstance(mod, DynaSlice6Linear):
                        specs[n] = export_ds(mod)
                    elif type(mod).__name__ in ("StaticQuantLinear", "TEALSparseW4Linear"):
                        ci = names.index((b, n))
                        kind = "teal" if type(mod).__name__ == "TEALSparseW4Linear" else "w4"
                        specs[n] = export_w4(mod, caps[ci], kind, tau=getattr(mod, "tau", None))
                        errs.append(specs[n]["deq_check_err"])
                layers.append(specs)
            if caps is not None:
                assert len(caps) == len(names), f"{len(caps)} GPTQ calls for {len(names)} layers"
                info["gptq_capture_max_deq_err"] = max(errs)
            atomic_save({"layers": layers, "info": info}, out / "body.pt")
            del layers
        # ---- PyTorch reference decode (fp16 head): prompt prefill, then greedy steps
        stage = "reference"
        n = int(cfg.get("check_steps", 32))
        with torch.no_grad():
            def decode(chunks, force=None):
                """Prefill the prompt in `chunks` pieces, then n greedy steps (or the `force`d tokens)."""
                past, pos = None, 0
                for c in chunks:
                    o = model(prompt[pos: pos + c].unsqueeze(0).to(dev), past_key_values=past, use_cache=True,
                              logits_to_keep=1)
                    past, lg, pos = o.past_key_values, o.logits[0, -1].float(), pos + c
                lgs, tks = [lg.cpu()], []
                for i in range(n):
                    t = int(lg.argmax()) if force is None else force[i]
                    tks.append(t)
                    o = model(torch.tensor([[t]], device=dev), past_key_values=past, use_cache=True)
                    past, lg = o.past_key_values, o.logits[0, -1].float()
                    lgs.append(lg.cpu())
                return torch.stack(lgs), tks

            L = len(prompt)
            reset_meters(model)
            logits, toks = decode([L])
            ref_bits = meter_bits(model)
            # PyTorch-vs-PyTorch numerics floor: same model, same tokens, prompt prefilled in two chunks instead of one.
            # Threshold-gated reads (TEAL tau, DynaSlice hulls) amplify fp16 rounding differences; this measures how much.
            lg_tf, _ = decode([L // 2, L - L // 2], force=toks)
            _, tk_fr = decode([L // 2, L - L // 2])
            d = (lg_tf - logits).abs()
            floor = {"logit_max_abs_diff": round(float(d.max()), 4), "logit_mean_abs_diff": round(float(d.mean()), 5),
                     "teacher_forced_argmax_agree": f"{int((lg_tf.argmax(1) == logits.argmax(1)).sum())}/{len(logits)}",
                     "greedy_prefix_agree": f"{next((i for i, (x, y) in enumerate(zip(tk_fr, toks)) if x != y), n)}/{n}"}
            print(f"[floor] model={short} tag={a.tag} {json.dumps(floor)}", flush=True)
            atomic_save({"prompt": prompt, "tokens": toks, "logits": logits, "ref_metered_bits": ref_bits,
                         "floor": floor, "info": info}, out / "ref.pt")
            (out / "ref_ok.json").write_text(json.dumps({"steps": n, "floor": True}))
            # ---- lm_head inputs exactly as quantize_lm_head collects them (first 4096 calibration tokens)
            if a.method != "fp16":  # cheap; lets a later run with qhead on reuse this cache
                stage = "head_inputs"
                cap = []
                hk = model.lm_head.register_forward_hook(
                    lambda _m, i, _o: cap.append(i[0].detach().reshape(-1, i[0].shape[-1]).cpu())
                    if sum(t.shape[0] for t in cap) < 4096 else None)
                for s in range(min(16, calib.shape[0])):
                    if sum(t.shape[0] for t in cap) >= 4096:
                        break
                    model(calib[s: s + 1].to(dev), use_cache=False)
                hk.remove()
                atomic_save(torch.cat(cap)[:4096].half(), out / "head_in.pt")
        print(f"[quantized] {json.dumps({**info, 'ref_metered_bits': ref_bits, 'ref_tokens_head': toks[:8]}, default=str)}", flush=True)
    except Exception as exc:
        print(f"[fail] stage={stage} model={short} tag={a.tag} error={type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)
    finally:
        import shutil
        if "tmp" in locals():
            shutil.rmtree(tmp, ignore_errors=True)


class _Stub:
    pass


def cmd_qhead(a, cfg):
    import torch
    import torch.nn as nn
    from transformers import AutoConfig
    import mapq.eval_protocol as ep
    from mapq.dynaslice6 import DynaSlice6Linear
    from engine import load_hf_tensors
    out = cache_dir(cfg, a.model, a.tag)
    short = a.model.split("/")[-1]
    try:
        hcfg = AutoConfig.from_pretrained(a.model)
        head_in = torch.load(out / "head_in.pt")
        t = load_hf_tensors(a.model, ["lm_head.weight", "model.embed_tokens.weight"])
        W = t.get("lm_head.weight", t["model.embed_tokens.weight"])
        del t
        V, D = W.shape
        lin = nn.Linear(D, V, bias=False, device="cuda", dtype=torch.float16)
        lin.weight.data = W.clone()
        del W

        class Stub(nn.Module):
            """Feeds quantize_lm_head the head inputs the quantized model produced on the calibration tokens."""

            def __init__(self):
                super().__init__()
                self.lm_head, self.config, self.i = lin, hcfg, 0

            def forward(self, ids, use_cache=False):
                if self.i * 512 < head_in.shape[0]:
                    self.lm_head(head_in[self.i * 512:(self.i + 1) * 512].unsqueeze(0).cuda())
                self.i += 1
        stub = Stub()
        caps = install_gptq_capture(ep) if a.method in ("gptq_w4", "teal_gptq_w4") else None
        calib_dummy = torch.zeros(16, 512, dtype=torch.long)
        t0 = time.time()
        with torch.no_grad():
            ep.quantize_lm_head(stub, calib_dummy, a.method, float(a.bits), torch.device("cuda:0"),
                                group_size=int(cfg.get("group_size", 128)))
        h = stub.lm_head
        if isinstance(h, DynaSlice6Linear):
            spec = export_ds(h)
        else:
            kind = "teal" if type(h).__name__ == "TEALSparseW4Linear" else "w4"
            spec = export_w4(h, caps[-1], kind, tau=getattr(h, "tau", None))
        atomic_save(spec, out / "head.pt")
        print(f"[qhead] model={short} tag={a.tag} kind={spec['kind']} time_s={time.time() - t0:.0f}", flush=True)
    except Exception as exc:
        print(f"[fail] stage=qhead model={short} tag={a.tag} error={type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        sys.exit(1)


# ---------------------------------------------------------------- bench ----
class Tegrastats:
    """Whole-board power (VDD_IN) sampled by tegrastats while the decode loop runs."""

    def __init__(self, interval_ms=100):
        self.interval_ms, self.samples, self.emc, self._p, self._t = interval_ms, [], [], None, None

    def _run(self):
        for line in self._p.stdout:
            m = re.search(r"VDD_IN\s+(\d+)mW", line)
            if m:
                self.samples.append(float(m.group(1)) / 1000.0)
            e = re.search(r"EMC_FREQ\s+(\d+)%@(\d+)", line)  # memory-controller utilization (shown under sudo only)
            if e:
                self.emc.append((float(e.group(1)), float(e.group(2))))

    def __enter__(self):
        sudo = ["sudo", "-n"] if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0 else []
        self._p = subprocess.Popen(sudo + ["tegrastats", "--interval", str(self.interval_ms)], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True)
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._p.terminate()
        try:
            self._p.wait(timeout=2)
        except Exception:
            self._p.kill()
        self._t.join(timeout=2)


def ref_module(spec, m0, m1, dev="cuda"):
    """Frozen reference semantics for rows [m0, m1): a DynaSlice6Linear / dense W4 / FP16 built from the packed spec."""
    import torch
    import torch.nn.functional as F
    from mapq.dynaslice6 import DynaSlice6Linear
    bias = spec.get("bias")
    bias = bias[m0:m1] if bias is not None else None
    if spec["kind"] == "ds":
        mod = DynaSlice6Linear(spec["D"], m1 - m0, spec["n_heavy"], 128, tuple(spec["hull_depths"]),
                               tuple(spec["hull_thresholds"]), bias=bias)
        mod.W_s2.copy_(spec["W_s2"][:, m0 // 4: m1 // 4])
        mod.W_b2.copy_(spec["W_b2"][:, m0 // 8: m1 // 8])
        mod.W_b3.copy_(spec["W_b3"][:, m0 // 8: m1 // 8])
        mod.W_r2.copy_(spec["W_r2"][:, m0 // 4: m1 // 4])
        mod.scales.copy_(spec["scales"][:, m0:m1])
        for k in ("lut2", "lut4", "lut_res", "perm", "inv_eq_d", "col_gamma"):
            getattr(mod, k).copy_(spec[k])
        return mod.to(dev)
    if spec["kind"] == "f16":
        W = spec["W"][m0:m1]
        b = bias.to(W.device, torch.float16) if bias is not None else None  # Qwen q/k/v carry a bias
        return lambda x: F.linear(x, W.to(x.device, torch.float16), b.to(x.device) if b is not None else None)
    q8 = spec["q"][m0:m1]
    q = torch.stack([q8 & 15, q8 >> 4], dim=2).reshape(m1 - m0, -1).float()
    S = spec["S"][m0:m1].float().repeat_interleave(128, dim=1)
    Z = spec["Z"][m0:m1].float().repeat_interleave(128, dim=1)
    W = (S * (q - Z)).half().cuda()
    b = bias.cuda().half() if bias is not None else None
    tau = spec.get("tau") if spec["kind"] == "teal" else None

    def f(x):
        if tau is not None and tau > 0:
            x = x * (x.abs() >= tau).to(x.dtype)
        return F.linear(x, W, b)
    return f


def kernel_checks(eng, specs_by_name, head_spec):
    """Each checked projection: kernel output vs frozen reference on the input it actually saw during decode."""
    import torch
    from engine import PROJS
    res = []
    nl = len(eng.layers)
    targets = [(f"layers.{i}.{p}", eng.layers[i][p], specs_by_name(i, p)) for i in sorted({0, nl - 1}) for p in PROJS]
    targets.append(("lm_head", eng.head, head_spec))
    for name, pr, spec in targets:
        x = eng.record[name]
        m0, m1 = 0, min(pr.M, 8192)
        out = torch.zeros(pr.M, dtype=torch.float16, device="cuda")
        mchk = torch.zeros(2, dtype=torch.int64, device="cuda")
        if pr.kind in ("w4", "teal", "ds"):
            pr.prologue(eng, x, mchk)
        pr.gemv(eng, x)
        eng.ext.finalize(eng.acc, pr.bias, out, 0)
        ref = ref_module(spec, m0, m1)
        if hasattr(ref, "total_tokens_metered"):
            ref.total_tokens_metered, ref.total_weight_bits_read = 0, 0.0
        with torch.no_grad():
            y = ref(x.view(1, -1)).view(-1).float()
        yk = out[m0:m1].float()
        rel = float((yk - y).abs().max() / y.abs().max().clamp(min=1e-6))
        row = {"proj": name, "kind": pr.kind, "rel_max_err": round(rel, 5)}
        if pr.kind == "ds":
            kd = int(mchk[0])
            rd = round(ref.total_weight_bits_read * pr.D)
            row["depth_sum_kernel"], row["depth_sum_ref"] = kd, rd
        res.append(row)
        del ref
    torch.cuda.empty_cache()
    return res


def cmd_bench(a, cfg):
    import torch
    from transformers import AutoConfig
    from engine import Engine, PROJS, load_hf_tensors
    short = a.model.split("/")[-1]
    stage = "bench_setup"
    results = []
    try:
        cdir = cache_dir(cfg, a.model, a.tag)
        hcfg = AutoConfig.from_pretrained(a.model)
        nl = hcfg.num_hidden_layers
        names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
        names += [f"model.layers.{i}.{n}.weight" for i in range(nl) for n in ("input_layernorm", "post_attention_layernorm")]
        if a.tag == "fp16":
            names += [f"model.layers.{i}.{p}.{w}" for i in range(nl) for p in PROJS for w in ("weight", "bias")]
        T = load_hf_tensors(a.model, names)
        if a.tag == "fp16":
            layers = [{p: {"kind": "f16", "W": T.pop(f"model.layers.{i}.{p}.weight"), "bias": T.pop(f"model.layers.{i}.{p}.bias", None),
                           "M": hcfg_dim(hcfg, p)[0], "D": hcfg_dim(hcfg, p)[1]} for p in PROJS} for i in range(nl)]
        else:
            body = torch.load(cdir / "body.pt")
            layers = body["layers"]
        ref = torch.load(cdir / "ref.pt")
        Whead = T.get("lm_head.weight", T["model.embed_tokens.weight"])
        f16_head = {"kind": "f16", "W": Whead, "M": Whead.shape[0], "D": Whead.shape[1]}
        heads = [("f16lm", f16_head)]
        if a.tag != "fp16" and cfg.get("qhead", True):
            if (cdir / "head.pt").exists():
                heads.append(("qlm", torch.load(cdir / "head.pt")))
            else:
                results.append({"model": short, "method": a.tag, "head": "qlm", "status": "no quantized head (qhead step failed)"})
        prompt, rtoks, rlog = ref["prompt"].tolist(), ref["tokens"], ref["logits"]
        Lmax = len(prompt) + max(len(rtoks), int(cfg.get("timed_tokens", 32))) + 8
        for hname, hspec in heads:
            stage = f"bench_{hname}"
            eng = Engine(hcfg, T, layers, hspec, Lmax)
            eng.capture()
            row = {"model": short, "method": a.tag, "head": hname}
            # ---- teacher-forced prefill of the prompt, then the reference's greedy tokens
            torch.cuda.synchronize()
            t0 = time.time()
            for t in prompt:
                eng.tok.fill_(t)
                eng.replay()
            got = [eng.logits.clone()]
            for t in rtoks:
                eng.tok.fill_(t)
                eng.replay()
                got.append(eng.logits.clone())
            torch.cuda.synchronize()
            row["prefill_tok_by_tok_s"] = round(time.time() - t0, 2)
            got = torch.stack(got).cpu()
            d = (got - rlog).abs()
            row["logit_max_abs_diff"] = round(float(d.max()), 4)
            row["logit_mean_abs_diff"] = round(float(d.mean()), 5)
            row["logit_ref_absmax"] = round(float(rlog.abs().max()), 2)
            row["teacher_forced_argmax_agree"] = f"{int((got.argmax(1) == rlog.argmax(1)).sum())}/{got.shape[0]}"
            # ---- free-running greedy from the prompt
            eng.reset(0)
            for t in prompt[:-1]:
                eng.tok.fill_(t)
                eng.replay()
            eng.tok.fill_(prompt[-1])
            gen = []
            for _ in range(len(rtoks)):
                eng.replay()
                gen.append(eng.tok.clone())
            gen = [int(t) for t in torch.cat(gen).cpu()]
            agree = next((i for i, (x, y) in enumerate(zip(gen, rtoks)) if x != y), len(rtoks))
            row["greedy_prefix_agree"] = f"{agree}/{len(rtoks)}"
            row["greedy_same_tokens"] = f"{sum(int(x == y) for x, y in zip(gen, rtoks))}/{len(rtoks)}"
            # ---- per-projection kernel check on the inputs of one real decode step (eager, recorded)
            if hname == "f16lm" or a.tag != "fp16":
                eng.reset(len(prompt))
                eng.tok.fill_(rtoks[0])
                eng.record = {}
                eng.step()
                spec_of = (lambda i, p: layers[i][p])
                chk = kernel_checks(eng, spec_of, hspec)
                eng.record = None
                row["kernel_check_max_rel_err"] = max(c["rel_max_err"] for c in chk)
                ds_c = [c for c in chk if "depth_sum_kernel" in c]
                if ds_c:
                    row["depth_sum_mismatch"] = sum(abs(c["depth_sum_kernel"] - c["depth_sum_ref"]) for c in ds_c)
                    row["depth_sum_total"] = sum(c["depth_sum_ref"] for c in ds_c)
                print(f"[check] model={short} method={a.tag} head={hname} {json.dumps(chk)}", flush=True)
            # ---- timing at KV depth = len(prompt): free-running greedy decode via graph replays
            stage = f"time_{hname}"
            ntok, reps = int(cfg.get("timed_tokens", 32)), int(cfg.get("repeats", 7))
            kv0 = len(prompt)
            for _ in range(2):
                eng.pos.fill_(kv0)
                for _ in range(ntok):
                    eng.replay()
            torch.cuda.synchronize()
            eng.meter.zero_()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ms = []
            for _ in range(reps):
                eng.pos.fill_(kv0)
                ev0.record()
                for _ in range(ntok):
                    eng.replay()
                ev1.record()
                ev1.synchronize()
                ms.append(ev0.elapsed_time(ev1) / ntok)
            met = eng.metered(reps * ntok)
            with Tegrastats() as ts:
                t0, n_e = time.time(), 0
                while time.time() - t0 < float(cfg.get("energy_seconds", 5)):
                    eng.pos.fill_(kv0)
                    for _ in range(ntok):
                        eng.replay()
                    torch.cuda.synchronize()
                    n_e += ntok
                wall = time.time() - t0
            med = statistics.median(ms)
            w = statistics.median(ts.samples) if ts.samples else float("nan")
            if ts.emc:  # proxy, not a byte counter: EMC busy % x peak LPDDR5 rate (MHz x 2 transfers x 16 B, 128-bit bus)
                u, f = statistics.median(e[0] for e in ts.emc), statistics.median(e[1] for e in ts.emc)
                gbps = u / 100.0 * f * 2 * 16 / 1000.0
                row.update({"emc_util_pct": u, "emc_mhz": f, "emc_est_GBps": round(gbps, 1),
                            "emc_est_MB_per_tok": round(gbps * med, 1)})
            row.update({"ms_per_tok": round(med, 3), "ms_iqr": round(_iqr(ms), 3), "tok_s": round(1000.0 / med, 2),
                        "kv_depth": f"{kv0}-{kv0 + ntok - 1}", "vdd_in_w": round(w, 2), "power_samples": len(ts.samples),
                        "j_per_tok": round(w * med / 1000.0, 4), "energy_loop_tok_s": round(n_e / wall, 2),
                        **{k: round(v, 4) for k, v in met.items()},
                        "ref_metered_bits_pytorch": ref.get("ref_metered_bits"),
                        **{f"pt_floor_{k}": v for k, v in (ref.get("floor") or {}).items()},
                        "gpu_mem_alloc_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2), "status": "ok"})
            print(f"[bench] {json.dumps(row)}", flush=True)
            results.append(row)
            del eng
            torch.cuda.empty_cache()
    except Exception as exc:
        print(f"[fail] stage={stage} model={short} tag={a.tag} error={type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        results.append({"model": short, "method": a.tag, "status": f"fail {stage}: {type(exc).__name__}: {exc}"})
    Path(a.out).write_text(json.dumps(results))


def _iqr(v):
    s = sorted(v)
    q = lambda p: s[min(len(s) - 1, int(round(p * (len(s) - 1))))]
    return q(0.75) - q(0.25)


def hcfg_dim(c, p):
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    D, I = c.hidden_size, c.intermediate_size
    return {"self_attn.q_proj": (c.num_attention_heads * hd, D), "self_attn.k_proj": (c.num_key_value_heads * hd, D),
            "self_attn.v_proj": (c.num_key_value_heads * hd, D), "self_attn.o_proj": (D, c.num_attention_heads * hd),
            "mlp.gate_proj": (I, D), "mlp.up_proj": (I, D), "mlp.down_proj": (D, I)}[p]


# ------------------------------------------------------------ orchestrator ----
def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def probe_outputs(body):
    """Per-layer forward of the frozen DynaSlice6Linear rebuilt from a packed body (first and last block) on a fixed
    seeded fp16 input: compared across machines to check a transferred body."""
    import torch
    out = {}
    blocks = sorted({0, len(body["layers"]) - 1})
    with torch.no_grad():
        for b in blocks:
            for n, spec in body["layers"][b].items():
                g = torch.Generator().manual_seed(b * 1000 + len(n))
                x = torch.randn(4, spec["D"], generator=g).half().cuda()
                out[f"layers.{b}.{n}"] = ref_module(spec, 0, spec["M"])(x).float().cpu()
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


TRANSFER_FILES = ["body.pt", "budgets.json", "probes.pt", "ref.pt"]


def cmd_offquant(cfg):
    """Off-device quantization (e.g. Kaggle T4) with the same frozen code path; writes the Jetson cache format plus a
    manifest (sha256 per file, probe outputs) into $ORX_OUTPUT_DIR/<model>/<cache key>/<tag>/."""
    import shutil
    import torch
    out_root = Path(os.environ.get("ORX_OUTPUT_DIR", "outputs"))
    py, me = sys.executable, str(Path(__file__).resolve())
    cfgp = os.environ.get("MAPQ_CONFIG", str(ROOT / "config.json"))
    env = {"commit": os.environ.get("ORX_COMMIT"), "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "code_hash": code_hash()}
    print(f"[env] {json.dumps(env)}", flush=True)
    print(f"[config] {json.dumps(cfg)}", flush=True)
    rows = []
    for m in cfg["models"]:
        for x in cfg["methods"]:
            d = cache_dir(seeded(cfg, x), m, x["tag"])
            qcmd = [py, me, "quant", "--config", cfgp, "--model", m, "--tag", x["tag"], "--method", x["method"],
                    "--bits", str(x["bits"])] + seed_args(x)
            rc = 0 if (d / "budgets.json").exists() else subprocess.run(
                qcmd, env={**os.environ, "DYNASLICE_E2E_PHASE": "budgets"}).returncode
            rc = rc or subprocess.run(qcmd).returncode
            if rc != 0:
                print(f"[fail] stage=offquant model={m} tag={x['tag']} rc={rc}", flush=True)
                rows.append({"model": m, "tag": x["tag"], "status": f"rc={rc}"})
                continue
            body = torch.load(d / "body.pt")
            atomic_save(probe_outputs(body), d / "probes.pt")
            dst = out_root / d.relative_to(Path(os.path.expanduser(cfg["cache_dir"])))
            dst.mkdir(parents=True, exist_ok=True)
            for f in TRANSFER_FILES:
                shutil.copy2(d / f, dst / f)
            man = {"files": {f: sha256_file(dst / f) for f in TRANSFER_FILES}, "info": body["info"], "env": env,
                   "cache_rel": str(d.relative_to(Path(os.path.expanduser(cfg["cache_dir"]))))}
            (dst / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
            row = {"model": m, "tag": x["tag"], "seed": seeded(cfg, x).get("seed", 0), "status": "ok", "dir": str(dst), "body_MB": round((dst / "body.pt").stat().st_size / 1e6, 1),
                   "quant_time_s": body["info"].get("quant_time_s")}
            print(f"[offquant] {json.dumps(row)}", flush=True)
            rows.append(row)
    (out_root / "summary.json").write_text(json.dumps({"rows": rows, "env": env}, indent=2))
    print(f"[result] {json.dumps({'rows': rows})}", flush=True)


def fetch_body(spec, d: Path):
    """Download an off-device body from a private HF repo into the local cache dir and check every file's sha256."""
    from huggingface_hub import hf_hub_download
    d.mkdir(parents=True, exist_ok=True)
    tok = os.environ.get("HF_TOKEN")
    # remote layout mirrors the cache: <model>/<seed+calib+code key>/<tag quantized off-device>
    spec = {**spec, "path": spec.get("path") or f"{d.parent.parent.name}/{d.parent.name}/{spec['remote_tag']}"}
    man_p = Path(hf_hub_download(spec["repo"], f"{spec['path']}/manifest.json", token=tok, local_dir=d / "_dl"))
    man = json.loads(man_p.read_text())
    for f, h in man["files"].items():
        src = Path(hf_hub_download(spec["repo"], f"{spec['path']}/{f}", token=tok, local_dir=d / "_dl"))
        got = sha256_file(src)
        assert got == h, f"{f}: sha256 {got} != manifest {h}"
        os.replace(src, d / (f if f != "ref.pt" else "ref_offdevice.pt"))
    (d / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def cmd_verify(a, cfg):
    """Transferred body: probe outputs of the frozen modules rebuilt here vs the ones computed where it was quantized."""
    import torch
    d = cache_dir(cfg, a.model, a.tag)
    body = torch.load(d / "body.pt")
    mine, theirs = probe_outputs(body), torch.load(d / "probes.pt")
    rel = max(float((mine[k] - theirs[k]).abs().max() / theirs[k].abs().max().clamp(min=1e-6)) for k in theirs)
    print(f"[verify] model={a.model.split('/')[-1]} tag={a.tag} sha256=ok probe_layers={len(theirs)} "
          f"probe_max_rel_diff={rel:.2e}", flush=True)
    assert rel < 1e-2, f"rebuilt modules disagree with the off-device probes (rel {rel})"


def cmd_build():
    import torch
    from engine import load_ext
    load_ext()
    print(f"[setup] gpu={torch.cuda.get_device_name(0)} sm={torch.cuda.get_device_capability(0)} torch_cuda={torch.version.cuda}",
          flush=True)


def cmd_run(cfg):
    import orx_run as orx
    t_start = time.time()
    stage = "setup"
    out_dir = Path(os.environ.get("ORX_OUTPUT_DIR", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    models, methods = cfg["models"], cfg["methods"]
    jobs_q = [(m, x) for m in models for x in methods if m not in x.get("skip_models", [])]
    defer = {tuple(d) for d in cfg.get("defer", [])}  # [model, tag] pairs run last (optional, slow, or risky rows)
    order = {tuple(d): i for i, d in enumerate(cfg.get("defer", []))}
    jobs_q = [j for j in jobs_q if (j[0], j[1]["tag"]) not in defer] + sorted(
        [j for j in jobs_q if (j[0], j[1]["tag"]) in defer], key=lambda j: order[(j[0], j[1]["tag"])])
    orx.plan([{"phase": "setup", "of": 1, "unit": "init"},
              {"phase": "run", "of": len(jobs_q), "unit": "model-methods"}])
    run = orx.progress(phase="setup")
    clocks = False
    summary = {"rows": [], "failures": [], "kernel_checks": "see [check] lines"}
    try:
        # no torch/transformers import here: this process lives for the whole run and the board's DRAM is shared
        from importlib.metadata import version
        from huggingface_hub import hf_hub_download
        env = {"commit": os.environ.get("ORX_COMMIT") or sh("git rev-parse --short HEAD"), "python": sys.version.split()[0],
               "torch": version("torch"), "cuda_toolkit": sh("nvcc --version | tail -2 | head -1"),
               "transformers": version("transformers"), "board": sh("tr -d '\\0' < /proc/device-tree/model"),
               "l4t": sh("head -1 /etc/nv_tegra_release"), "nvpmodel": sh("nvpmodel -q 2>/dev/null | head -1"),
               "ncu": sh("ls /usr/local/cuda/bin/ncu /usr/local/cuda/bin/nsys 2>&1 | tr '\\n' ' '"),
               "code_hash": code_hash()}
        print(f"[env] {json.dumps(env)}", flush=True)
        print(f"[config] {json.dumps(cfg)}", flush=True)
        for m in models:
            c = json.loads(Path(hf_hub_download(m, "config.json")).read_text())
            print(f"[model] name={m} layers={c['num_hidden_layers']} hidden={c['hidden_size']} inter={c['intermediate_size']} "
                  f"heads={c['num_attention_heads']}/{c['num_key_value_heads']} vocab={c['vocab_size']} "
                  f"tied={c.get('tie_word_embeddings', False)}", flush=True)
        summary["env"] = env
        # compile the kernels once (in a child: this long-lived process never creates a CUDA context, which would
        # hold shared DRAM for the whole run) so the bench processes reuse the build
        py, me = sys.executable, str(Path(__file__).resolve())
        cfgp = os.environ.get("MAPQ_CONFIG", str(ROOT / "config.json"))
        t0 = time.time()
        if subprocess.run([py, me, "build"]).returncode != 0:
            raise RuntimeError("kernel build failed")
        print(f"[setup] kernels_built_s={time.time() - t0:.0f}", flush=True)
        run.step(1)
        run.flush()
        jc_store = f"/tmp/jc_dynaslice_e2e_{os.environ.get('ORX_RUN_ID', os.getpid())}.conf"  # --store refuses an existing file
        if subprocess.run(["sudo", "-n", "/usr/bin/jetson_clocks", "--store", jc_store], capture_output=True).returncode == 0:
            clocks = subprocess.run(["sudo", "-n", "/usr/bin/jetson_clocks"], capture_output=True).returncode == 0
        summary["clocks_locked"] = clocks
        time.sleep(2)
        with Tegrastats() as ts:
            time.sleep(3)
        summary["idle_vdd_in_w"] = round(statistics.median(ts.samples), 2) if ts.samples else None
        print(f"[clocks] jetson_clocks_locked={clocks} idle_vdd_in_w={summary['idle_vdd_in_w']} "
              f"gpu_cur_freq={sh('cat /sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/cur_freq 2>/dev/null')}", flush=True)
        # per (model, method): quantize on the device (cached) -> quantized head (cached) -> benchmark
        with run.phase("run", total=len(jobs_q), unit="model-methods") as ph:
            for i, (m, x) in enumerate(jobs_q):
                stage = "quantize"
                d = cache_dir(seeded(cfg, x), m, x["tag"])
                ok = d / "ref_ok.json"
                if (d / "ref.pt").exists() and (not ok.exists() or
                                                json.loads(ok.read_text())["steps"] < int(cfg.get("check_steps", 32))):
                    os.remove(d / "ref.pt")  # cached reference is shorter than the check or predates the floor
                if x.get("fetch") and not (d / "ref.pt").exists():
                    stage = "fetch"
                    try:
                        if not (d / "body.pt").exists():
                            fetch_body(x["fetch"], d)
                        rc = subprocess.run([py, me, "verify", "--config", cfgp, "--model", m, "--tag", x["tag"]] + seed_args(x)).returncode
                        rcmd = [py, me, "quant", "--config", cfgp, "--model", m, "--tag", x["tag"], "--method", x["method"],
                                "--bits", str(x["bits"])] + seed_args(x)
                        renv = {**os.environ, "DYNASLICE_E2E_FROM_BODY": "1"}
                        if x.get("no_caching"):  # 3B reference OOMs under the caching allocator (run d14bbe6f)
                            renv["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
                        if rc == 0:
                            rc = subprocess.run(rcmd, env=renv).returncode
                            if rc != 0 and not x.get("no_caching"):
                                print(f"[retry] stage=reference model={m} tag={x['tag']} allocator=no_caching", flush=True)
                                release_host_memory()
                                rc = subprocess.run(rcmd, env={**renv, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}).returncode
                    except Exception as exc:
                        print(f"[fail] stage=fetch model={m} tag={x['tag']} error={type(exc).__name__}: {exc}", flush=True)
                        rc = 1
                    if rc != 0:
                        summary["failures"].append({"stage": "fetch", "model": m, "tag": x["tag"], "rc": rc})
                elif not (d / "ref.pt").exists():
                    release_host_memory()
                    t0 = time.time()
                    qcmd = [py, me, "quant", "--config", cfgp, "--model", m, "--tag", x["tag"],
                            "--method", x.get("method", "fp16"), "--bits", str(x.get("bits", 16))] + seed_args(x)
                    rc = 0
                    if "dynaslice" in x.get("method", "") and not (d / "budgets.json").exists():
                        rc = subprocess.run(qcmd, env={**os.environ, "DYNASLICE_E2E_PHASE": "budgets"}).returncode
                        release_host_memory()
                    alloc = {"PYTORCH_NO_CUDA_MEMORY_CACHING": "1"} if x.get("no_caching") else {}
                    rc = rc or subprocess.run(qcmd, env={**os.environ, **alloc}).returncode
                    if rc != 0 and not alloc:
                        # same computation without torch's caching allocator: live-tensor peak only (no fragmentation)
                        print(f"[retry] stage=quantize model={m} tag={x['tag']} allocator=no_caching", flush=True)
                        release_host_memory()
                        rc = subprocess.run(qcmd, env={**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}).returncode
                    if rc != 0:
                        summary["failures"].append({"stage": "quantize", "model": m, "tag": x["tag"], "rc": rc})
                        print(f"[fail] stage=quantize model={m} tag={x['tag']} rc={rc}", flush=True)
                    else:
                        print(f"[stage] quantize model={m} tag={x['tag']} wall_s={time.time() - t0:.0f}", flush=True)
                else:
                    print(f"[cache] model={m} tag={x['tag']} body+ref cached at {d}", flush=True)
                if x["tag"] != "fp16" and cfg.get("qhead", True) and (d / "head_in.pt").exists() and not (d / "head.pt").exists():
                    stage = "qhead"
                    release_host_memory()
                    rc = subprocess.run([py, me, "qhead", "--config", cfgp, "--model", m, "--tag", x["tag"],
                                         "--method", x.get("method"), "--bits", str(x.get("bits"))]).returncode
                    if rc != 0:
                        summary["failures"].append({"stage": "qhead", "model": m, "tag": x["tag"], "rc": rc})
                        print(f"[fail] stage=qhead model={m} tag={x['tag']} rc={rc}", flush=True)
                stage = "bench"
                if not (d / "ref.pt").exists():
                    summary["rows"].append({"model": m.split("/")[-1], "method": x["tag"], "status": "not quantized"})
                    ph.step(i + 1)
                    continue
                release_host_memory()
                print(f"[mem] stage=before_bench model={m} tag={x['tag']} {mem_str()}", flush=True)
                rows = []
                for rep_i in range(int(x.get("bench_repeats", 1))):  # FP16 has no calibration seed: repeat the timing
                    sfx = (f"_s{x['seed']}" if "seed" in x else "") + (f"_r{rep_i}" if x.get("bench_repeats") else "")
                    jf = out_dir / f"bench_{m.split('/')[-1]}_{x['tag']}{sfx}.json"
                    rc = subprocess.run([py, me, "bench", "--config", cfgp, "--model", m, "--tag", x["tag"], "--out", str(jf)]
                                        + seed_args(x)).returncode
                    got = json.loads(jf.read_text()) if jf.exists() else [{"model": m, "method": x["tag"], "status": f"bench rc={rc}"}]
                    for r in got:
                        r.update({"seed": seeded(cfg, x).get("seed", 0) if x.get("method") else None, "repeat": rep_i})
                    rows += got
                summary["rows"].extend(rows)
                (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
                ok = [r for r in rows if r.get("status") == "ok"]
                ph.step(i + 1, **({"tok_s": ok[0]["tok_s"], "j_per_tok": ok[0]["j_per_tok"]} if ok else {}))
    except Exception as exc:
        print(f"[fail] stage={stage} error={type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        summary["failures"].append({"stage": stage, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if clocks:
            subprocess.run(["sudo", "-n", "/usr/bin/jetson_clocks", "--restore", jc_store], capture_output=True)
        summary["wall_s"] = round(time.time() - t_start, 1)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        keep = ("model", "method", "seed", "repeat", "head", "tok_s", "j_per_tok", "all_read_bits_per_w", "body_read_bits_per_w",
                "logit_max_abs_diff", "greedy_prefix_agree", "pt_floor_logit_max_abs_diff", "pt_floor_greedy_prefix_agree", "kernel_check_max_rel_err",
                "weight_bytes_per_tok_MB", "emc_est_MB_per_tok", "status")
        compact = {"rows": [{k: r.get(k) for k in keep if k in r} for r in summary["rows"]],
                   "failures": summary["failures"], "wall_s": summary["wall_s"], "summary": str(out_dir / "summary.json")}
        print(f"[result] {json.dumps(compact)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "quant", "qhead", "bench", "build", "offquant", "verify"])
    ap.add_argument("--config", default=os.environ.get("MAPQ_CONFIG", str(ROOT / "config.json")))
    ap.add_argument("--model")
    ap.add_argument("--tag")
    ap.add_argument("--method")
    ap.add_argument("--bits", type=float)
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.seed is not None:
        cfg = {**cfg, "seed": a.seed}
    sys.path.insert(0, str(Path(__file__).parent))
    {"run": lambda: cmd_run(cfg), "quant": lambda: cmd_quant(a, cfg), "qhead": lambda: cmd_qhead(a, cfg),
     "bench": lambda: cmd_bench(a, cfg), "build": cmd_build, "offquant": lambda: cmd_offquant(cfg),
     "verify": lambda: cmd_verify(a, cfg)}[a.cmd]()


if __name__ == "__main__":
    main()
