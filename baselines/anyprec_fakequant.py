"""Any-Precision LLM (Park et al., ICML 2024) as nested fake-quant weights evaluable at several bit-widths.

Uses the authors' `seed_and_upscale` (SNU-ARC/any-precision-llm @ 372c732c, MIT), cloned at run time; their
quantize.py is loaded by file path so the package __init__ (datasets/CUDA-kernel imports) is never executed.
Sensitivities mirror their `quantization/gradients.py`: model copy in bf16, every target weight's gradient
squared by a hook, summed over loss.backward() on each calibration sequence (here the harness's `calib_seqs`
instead of their 100x512 C4 default). Dequantization at b bits is their `fake_pack`:
W_b[r, c] = lut_b[r][idx[r, c] >> (parent - b)].
"""

import copy
import importlib.util
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

import torch

from baselines.runtime import clone_pinned, pip_ensure
from mapq.eval_protocol import StaticQuantLinear

AP_URL = "https://github.com/SNU-ARC/any-precision-llm.git"
AP_SHA = "372c732c"
PARENT_BITS = 4
RANDOM_STATE = 0  # their CLI default is None (unseeded k-means++); fixed here for reproducibility
MODULE_NAMES = (  # = their architectures/llama.yaml; Qwen2 uses the same module names
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)


class AnyPrecLinear(StaticQuantLinear):
    """Parent indices (uint8) + one fp16 LUT per row per bit-width; `set_bits(b)` selects the read precision."""

    def __init__(self, idx: torch.Tensor, luts: Dict[int, torch.Tensor], bias: Optional[torch.Tensor]):
        super().__init__(torch.zeros(idx.shape, dtype=torch.float16), float(max(luts)), bias)
        self.parent_bits = max(luts)
        self.register_buffer("idx", idx.to(torch.uint8))
        self.bit_options = sorted(luts)
        for b, lut in luts.items():
            self.register_buffer(f"lut_{b}", lut.to(torch.float16))
        # Stored: parent indices + every LUT the nested model keeps
        self.stored_bits = self.parent_bits + sum(2 ** b * 16.0 for b in self.bit_options) / self.in_features
        self.set_bits(self.parent_bits)

    @torch.no_grad()
    def set_bits(self, b: int) -> None:
        lut = getattr(self, f"lut_{b}")
        codes = (self.idx >> (self.parent_bits - b)).long()
        self.w_hat.copy_(torch.gather(lut, 1, codes))
        self.nominal_bits = float(b)
        self.meta_bits = 2 ** b * 16.0 / self.in_features  # one fp16 LUT of 2^b entries per row is read


def set_anyprec_bits(model: torch.nn.Module, bits: int) -> Dict[str, Any]:
    n = 0
    for mod in model.modules():
        if isinstance(mod, AnyPrecLinear):
            mod.set_bits(int(bits))
            n += 1
    if n == 0:
        raise RuntimeError("set_anyprec_bits: model has no AnyPrecLinear layers")
    return {"anyprec_bits": int(bits), "n_layers": n}


def _load_ap_quantize_module() -> Any:
    name = f"anyprec_quantize_{AP_SHA}"
    if name in sys.modules:
        return sys.modules[name]
    pip_ensure({"numba": "numba", "flash1dkmeans": "flash1dkmeans>=0.2.6"})
    root = clone_pinned(AP_URL, AP_SHA, "any-precision-llm")
    path = root / "any_precision" / "quantization" / "quantize.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # numba's cache=True pickles the module name and re-imports it on a cache hit
    spec.loader.exec_module(mod)
    return mod


def _get(root: torch.nn.Module, dotted: str) -> torch.nn.Module:
    for a in dotted.split("."):
        root = getattr(root, a)
    return root


def squared_gradients(model: torch.nn.Module, calib_seqs: torch.Tensor, device: torch.device) -> list:
    """Mirror of their gradients.py on our sequences: [{module_name: sum_s grad_s^2 (bf16, CPU)} per layer]."""
    gm = copy.deepcopy(model).bfloat16()
    gm.eval()
    for p in gm.parameters():
        p.requires_grad_(False)
    hooks = []
    for layer in gm.model.layers:
        for name in MODULE_NAMES:
            w = _get(layer, name).weight
            w.requires_grad_(True)
            hooks.append(w.register_hook(lambda g: g.pow(2)))
    with torch.enable_grad():
        for s in range(calib_seqs.shape[0]):
            tokens = calib_seqs[s : s + 1].to(device)
            gm(input_ids=tokens, labels=tokens, use_cache=False).loss.backward()
    for h in hooks:
        h.remove()
    grads = [{name: _get(layer, name).weight.grad.detach().cpu() for name in MODULE_NAMES} for layer in gm.model.layers]
    del gm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return grads


@torch.no_grad()
def quantize_model_anyprec(
    model: torch.nn.Module,
    calib_seqs: torch.Tensor,
    seed_bits: int,
    device: torch.device,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Seed `seed_bits` -> parent 4 any-precision model; replaces every target linear by an AnyPrecLinear in place."""
    from mapq.eval_protocol import set_submodule

    t0 = time.time()
    qmod = _load_ap_quantize_module()
    layers = model.model.layers
    grads = squared_gradients(model, calib_seqs, device)
    t_g = time.time() - t0
    weights = [{name: _get(layer, name).weight.detach().cpu() for name in MODULE_NAMES} for layer in layers]
    analyzer = SimpleNamespace(  # the three members seed_and_upscale touches
        num_layers=len(layers), module_names=list(MODULE_NAMES), get_layer_weights=lambda l: weights[l]
    )
    out = tempfile.mkdtemp(prefix=f"anyprec_s{seed_bits}p{PARENT_BITS}_")
    try:
        t1 = time.time()
        qmod.seed_and_upscale(analyzer, grads, out, seed_bits, PARENT_BITS, random_state=RANDOM_STATE)
        t_k = time.time() - t1
        for l, block in enumerate(layers):
            qw = torch.load(f"{out}/weights/l{l}.pt", weights_only=False)
            luts = {b: torch.load(f"{out}/lut_{b}/l{l}.pt", weights_only=False) for b in range(seed_bits, PARENT_BITS + 1)}
            for name in MODULE_NAMES:
                lin = _get(block, name)
                idx = torch.from_numpy(qw[name][:, 0, :])  # group_count = 1 (their default)
                lut_b = {b: torch.from_numpy(luts[b][name][:, 0, :]) for b in luts}
                set_submodule(block, name, AnyPrecLinear(idx, lut_b, lin.bias).to(device))
            if progress_cb is not None:
                progress_cb(l + 1, len(layers), f"anyprec_s{seed_bits}")
    finally:
        shutil.rmtree(out, ignore_errors=True)
    print(
        f"[anyprec] seed={seed_bits} parent={PARENT_BITS} grads {calib_seqs.shape[0]}x{calib_seqs.shape[1]} tok "
        f"in {t_g:.1f}s, seed_and_upscale {t_k:.1f}s",
        flush=True,
    )
    return {
        "calibration_time_s": round(time.time() - t0, 2),
        "target_bits": float(PARENT_BITS),
        "n_blocks": len(layers),
        "anyprec_seed": seed_bits,
        "anyprec_parent": PARENT_BITS,
    }
