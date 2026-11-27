"""Save / reload quantized checkpoints (packed planes, scales, LUTs, permutations, thresholds) with SHA-256.

A checkpoint is `<prefix>.pt` = {"meta": {...}, "layers": {module_path: {"cls", "attrs", "state"}}}; the
FP16 parts of the model (embeddings, norms, lm_head) are not stored: rebuild them from the HF model id in meta.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn

from mapq.dynaslice6 import DynaSlice6Linear

_ATTRS = ("in_features", "out_features", "n_heavy_ch", "group_size", "hull_depths", "hull_thresholds", "_grinqh",
          "_base_thresholds")


def _quantized_modules(model: nn.Module) -> Dict[str, nn.Module]:
    return {n: m for n, m in model.named_modules() if isinstance(m, DynaSlice6Linear) or type(m).__name__ == "GrinqhAPLinear"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def rebuild_layer(rec: Dict[str, Any]) -> nn.Module:
    """One stored layer -> a module identical to the one saved (on CPU)."""
    a, st = rec["attrs"], rec["state"]
    if rec["cls"] == "DynaSlice6Linear":
        bias = st.get("bias_vec")
        mod = DynaSlice6Linear(a["in_features"], a["out_features"], a["n_heavy_ch"], a["group_size"],
                               tuple(a["hull_depths"]), tuple(a["hull_thresholds"]), bias)
        mod.load_state_dict(st, strict=True)
    else:
        from baselines.grinqh_ap import AP_DEPTHS, GrinqhAPLinear, _unpack2

        idx = (_unpack2(st["P1"]) << 4) | (_unpack2(st["P2"]) << 2)
        heavy = torch.zeros(a["in_features"], dtype=torch.bool)
        heavy[st["heavy_idx"].long()] = True
        idx[:, heavy] |= _unpack2(st["P3"])
        mod = GrinqhAPLinear(idx.to(torch.uint8), {b: st[f"lut_{b}"] for b in AP_DEPTHS}, heavy, st.get("bias_vec"))
        mod.load_state_dict(st, strict=True)
    for k in ("hull_thresholds", "_grinqh", "_base_thresholds"):
        if k in a:
            setattr(mod, k, tuple(a[k]) if isinstance(a[k], list) else a[k])
    return mod


@torch.no_grad()
def save_quantized_checkpoint(model: nn.Module, prefix: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    layers = {}
    for name, mod in _quantized_modules(model).items():
        attrs = {k: (list(v) if isinstance(v, tuple) else v) for k in _ATTRS if (v := getattr(mod, k, None)) is not None}
        layers[name] = {"cls": type(mod).__name__, "attrs": attrs,
                        "state": {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}}
    if not layers:  # FP16 and dense/static baselines: nothing in the packed bit-plane format to store
        return {"file": None, "skipped": "no DynaSlice/GRINQH layers"}
    path = prefix.parent / (prefix.name + ".pt")  # not with_suffix: "@2.50b_s0" would be read as a suffix
    torch.save({"meta": meta, "layers": layers}, path)
    # reload check: the first stored layer rebuilt from disk gives bitwise-identical outputs
    name0 = next(iter(layers))
    src = _quantized_modules(model)[name0]
    rec0 = torch.load(path, weights_only=False)["layers"][name0]
    dev = next(src.buffers()).device
    reb = rebuild_layer(rec0).to(dev)
    x = torch.randn(4, src.in_features, generator=torch.Generator().manual_seed(0)).to(dev, torch.float16)
    m0, m1 = src.total_tokens_metered, src.total_weight_bits_read
    diff = float((src(x) - reb(x)).abs().max().item())
    src.total_tokens_metered, src.total_weight_bits_read = m0, m1  # the check must not count as eval reads
    assert diff == 0.0, f"checkpoint reload mismatch on {name0}: {diff}"
    sha = _sha256(path)
    (prefix.parent / (prefix.name + ".sha256")).write_text(f"{sha}  {path.name}\n")
    (prefix.parent / (prefix.name + ".json")).write_text(json.dumps({**meta, "sha256": sha, "n_layers": len(layers)}, indent=1))
    return {"file": str(path), "bytes": path.stat().st_size, "sha256": sha, "n_layers": len(layers), "reload_diff": diff}
