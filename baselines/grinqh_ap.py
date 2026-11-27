"""GRINQH on Any-Precision LLM nested non-uniform codebooks ("GRINQH-AnyPrecisionLLM", GRINQH App. E.2).

GRINQH (Oberlander et al., arXiv 2606.23419) publishes no code. The paper says (Sec. 3.3, App. E.2) only that
the nested format must be any-precision LLM [Park et al., ICML 2024] with parent b_max, read in 2-bit segments,
and that LUT levels need no midpoint correction. Everything below that the paper does not state is our choice:
  * codebooks: the authors' any-precision `seed_and_upscale` (SNU-ARC/any-precision-llm @ 372c732c, MIT), seed 2
    bits -> parent 6 bits, one LUT per output row (their default group_count = 1); only the 2/4/6-bit LUTs are kept;
  * sensitivities: squared gradients on the harness calibration set (as in baselines/anyprec_fakequant.py);
  * a weight read at depth b in {2,4,6} is lut_b[row][idx >> (6 - b)]; depth 0 reads nothing;
  * per-token depths: GRINQH's global P and per-layer |x| percentile thresholds (`select_grinqh_distribution`);
  * matched variant: 6-bit planes only on DynaSlice's static top-25% channels (light channels clamp to depth 4).
"""

import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

AP_SEED_BITS = 2
AP_PARENT_BITS = 6
AP_DEPTHS = (2, 4, 6)


def _pack2(codes: torch.Tensor) -> torch.Tensor:
    """[m, d] 2-bit codes (m % 4 == 0) -> [d, m // 4] uint8, 4 output rows per byte (DynaSlice6Linear's layout)."""
    c = codes.t().contiguous().to(torch.uint8).view(codes.shape[1], -1, 4)
    return c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)


def _unpack2(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of `_pack2`: [d, m // 4] uint8 -> [m, d] int64."""
    p = packed.to(torch.int64)
    c = torch.stack([p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], dim=-1)  # [d, m//4, 4]
    return c.view(packed.shape[0], -1).t().contiguous()


class GrinqhAPLinear(nn.Module):
    """Nested any-precision codes in three packed 2-bit planes + per-row fp16 LUTs at 2/4/6 bits."""

    def __init__(self, idx: torch.Tensor, luts: Dict[int, torch.Tensor], heavy: Optional[torch.Tensor],
                 bias: Optional[torch.Tensor] = None):
        super().__init__()
        m, d = idx.shape
        assert m % 4 == 0, f"out_features {m} must be divisible by 4"
        self.in_features, self.out_features = int(d), int(m)
        idx = idx.to(torch.int64)
        heavy = torch.ones(d, dtype=torch.bool, device=idx.device) if heavy is None else heavy.to(idx.device)
        self.n_heavy_ch = int(heavy.sum().item())
        self.hull_depths = (0,) + AP_DEPTHS
        self.hull_thresholds: tuple = ()
        self._grinqh = True
        self.register_buffer("P1", _pack2(idx >> 4))
        self.register_buffer("P2", _pack2((idx >> 2) & 3))
        # 6-bit plane stored only for heavy input channels (all channels when faithful)
        self.register_buffer("heavy_idx", torch.nonzero(heavy).flatten().to(torch.int32))
        self.register_buffer("P3", _pack2((idx & 3)[:, heavy]))
        for b in AP_DEPTHS:
            self.register_buffer(f"lut_{b}", luts[b].to(torch.float16).contiguous())
        self.register_buffer("bias_vec", None if bias is None else bias.detach().to(torch.float16).clone())
        self.avg_stored_plane_bits = 4.0 + 2.0 * self.n_heavy_ch / float(d)
        self.lut_bits_per_wt = sum(2 ** b for b in AP_DEPTHS) * 16.0 / float(d)  # every row reads its 3 LUTs
        self.total_tokens_metered = 0
        self.total_weight_bits_read = 0.0
        self._eval_cache: Optional[Dict[int, torch.Tensor]] = None
        self._eval_cache_enabled = False

    def codes(self) -> torch.Tensor:
        """Parent 6-bit indices [m, d]; low 2 bits are 0 on light channels (never read there)."""
        idx = (_unpack2(self.P1) << 4) | (_unpack2(self.P2) << 2)
        low = torch.zeros_like(idx)
        low[:, self.heavy_idx.long()] = _unpack2(self.P3)
        return idx | low

    def _build_w_depths(self, dtype: torch.dtype) -> Dict[int, torch.Tensor]:
        idx = self.codes()
        return {b: torch.gather(getattr(self, f"lut_{b}"), 1, idx >> (AP_PARENT_BITS - b)).to(dtype) for b in AP_DEPTHS}

    def enable_eval_cache(self, enable: bool = True, headroom_gb: float = 5.4) -> None:
        self._eval_cache_enabled = bool(enable)
        self._headroom_gb = float(headroom_gb)
        if not enable:
            self._eval_cache = None

    def clear_eval_cache(self) -> None:
        self._eval_cache = None
        self._eval_cache_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x2 = x.reshape(-1, self.in_features)
        if len(self.hull_thresholds) == 0:
            depths = torch.full(x2.shape, 6, dtype=torch.int8, device=x.device)
        else:
            a = x2.abs().to(torch.float32)
            depths = torch.zeros(x2.shape, dtype=torch.int8, device=x.device)
            for i, th in enumerate(self.hull_thresholds):
                depths = torch.where(a >= th, torch.tensor(self.hull_depths[i + 1], dtype=torch.int8, device=x.device), depths)
        if self.n_heavy_ch < self.in_features:
            light = torch.ones(self.in_features, dtype=torch.bool, device=x.device)
            light[self.heavy_idx.long()] = False
            depths[:, light] = depths[:, light].clamp(max=4)
        self.total_tokens_metered += x2.shape[0]
        self.total_weight_bits_read += float(depths.to(torch.float32).mean().item()) * x2.shape[0]

        w = self._eval_cache
        if w is None:
            w = self._build_w_depths(x.dtype)
            if self._eval_cache_enabled:
                ok = True
                if x.is_cuda:
                    free_b, _ = torch.cuda.mem_get_info(x.device)
                    ok = free_b > int(getattr(self, "_headroom_gb", 5.4) * 1024 ** 3)
                if ok:
                    self._eval_cache = w
        out = torch.zeros((x2.shape[0], self.out_features), dtype=x.dtype, device=x.device)
        for b, w_b in w.items():
            out = out + F.linear(x2 * (depths == b).to(x.dtype), w_b)
        if self.bias_vec is not None:
            out = out + self.bias_vec.to(x.dtype)
        return out.reshape(*shp[:-1], self.out_features)


def _squared_gradients_any_device(model: nn.Module, calib_seqs: torch.Tensor, device: torch.device) -> list:
    """baselines.anyprec_fakequant.squared_gradients, but on the 2nd GPU and in fp32 when bf16 is not native (T4)."""
    import copy

    from baselines.anyprec_fakequant import MODULE_NAMES, _get

    g_dev = torch.device("cuda:1") if torch.cuda.device_count() > 1 else device
    dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)) else torch.float32
    gm = copy.deepcopy(model).to(device=g_dev, dtype=dt)
    # dropout is 0 in these models, so train() only turns on activation checkpointing (T4: fp32 copy + activations OOM'd)
    gm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # inputs need no grad
    gm.train()
    for p in gm.parameters():
        p.requires_grad_(False)
    # sum of squared per-sequence gradients, accumulated in bf16 as their gradients.py keeps it; each fp32 .grad
    # is freed right after it is squared, so only one layer's gradient is alive at a time
    bufs: Dict[int, torch.Tensor] = {}
    hooks = []

    def _acc(w: torch.Tensor) -> None:
        g2 = w.grad.pow(2).to(torch.bfloat16)
        bufs[id(w)] = g2 if id(w) not in bufs else bufs[id(w)] + g2
        w.grad = None

    for layer in gm.model.layers:
        for name in MODULE_NAMES:
            w = _get(layer, name).weight
            w.requires_grad_(True)
            hooks.append(w.register_post_accumulate_grad_hook(_acc))
    with torch.enable_grad():
        for s in range(calib_seqs.shape[0]):
            tok = calib_seqs[s : s + 1].to(g_dev)
            gm(input_ids=tok, labels=tok, use_cache=False).loss.backward()
    for h in hooks:
        h.remove()
    grads = [{n: bufs[id(_get(layer, n).weight)].cpu() for n in MODULE_NAMES} for layer in gm.model.layers]
    bufs.clear()
    del gm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[grinqh_ap] grads on {g_dev} dtype={dt}", flush=True)
    return grads


@torch.no_grad()
def compute_anyprec_codebooks(model: nn.Module, calib_seqs: torch.Tensor, device: torch.device) -> Dict[str, Any]:
    """{'layers.<l>.<module>': (idx uint8 [m, d], {2,4,6: lut [m, 2^b]})} from the FP16 model (before any block is replaced)."""
    import shutil
    import tempfile

    from baselines.anyprec_fakequant import MODULE_NAMES, RANDOM_STATE, _get, _load_ap_quantize_module

    t0 = time.time()
    qmod = _load_ap_quantize_module()
    layers = model.model.layers
    grads = _squared_gradients_any_device(model, calib_seqs, device)
    weights = [{n: _get(layer, n).weight.detach().cpu() for n in MODULE_NAMES} for layer in layers]
    analyzer = SimpleNamespace(num_layers=len(layers), module_names=list(MODULE_NAMES), get_layer_weights=lambda l: weights[l])
    out = tempfile.mkdtemp(prefix="grinqh_ap_")
    books: Dict[str, Any] = {}
    try:
        t1 = time.time()
        qmod.seed_and_upscale(analyzer, grads, out, AP_SEED_BITS, AP_PARENT_BITS, random_state=RANDOM_STATE)
        t_k = time.time() - t1
        for l in range(len(layers)):
            qw = torch.load(f"{out}/weights/l{l}.pt", weights_only=False)
            lt = {b: torch.load(f"{out}/lut_{b}/l{l}.pt", weights_only=False) for b in AP_DEPTHS}
            for n in MODULE_NAMES:
                idx = torch.from_numpy(qw[n][:, 0, :]).to(torch.uint8)
                books[f"layers.{l}.{n}"] = (idx, {b: torch.from_numpy(lt[b][n][:, 0, :]).to(torch.float16) for b in AP_DEPTHS})
    finally:
        shutil.rmtree(out, ignore_errors=True)
    print(f"[grinqh_ap] seed={AP_SEED_BITS} parent={AP_PARENT_BITS} grads+kmeans {time.time() - t0:.1f}s "
          f"(seed_and_upscale {t_k:.1f}s) layers={len(books)}", flush=True)
    return books


def make_grinqh_ap_layer(book: Any, w: torch.Tensor, x_cal: torch.Tensor, faithful: bool, group_size: int,
                         bias: Optional[torch.Tensor]) -> GrinqhAPLinear:
    """Matched: heavy set = DynaSlice's static top-25% channels (same rule as quantize_grinqh6_layer)."""
    from mapq.dynaslice6 import compute_energy_perm_and_equalization

    idx, luts = book
    heavy = None
    if not faithful:
        perm_e, _, _, ch_maxp, _ = compute_energy_perm_and_equalization(
            w.to(torch.float32), x_cal.to(torch.float32), group_size=group_size, heavy_tail_frac=0.25, eq_alpha=0.0
        )
        n_heavy = int((ch_maxp >= 6).sum().item())
        heavy = torch.zeros(w.shape[1], dtype=torch.bool, device=w.device)
        heavy[perm_e[:n_heavy]] = True
    return GrinqhAPLinear(idx.to(w.device), {b: t.to(w.device) for b, t in luts.items()}, heavy, bias).to(w.device)


def self_check() -> Dict[str, float]:
    """Pack/unpack round trip and LUT dequantization on a random layer (CPU, < 1 s)."""
    g = torch.Generator().manual_seed(0)
    m, d = 8, 16
    idx = torch.randint(0, 64, (m, d), generator=g, dtype=torch.int64)
    luts = {b: torch.randn(m, 2 ** b, generator=g) for b in AP_DEPTHS}
    heavy = torch.zeros(d, dtype=torch.bool)
    heavy[::3] = True
    lay = GrinqhAPLinear(idx.to(torch.uint8), luts, heavy)
    rec = lay.codes()
    assert torch.equal(rec[:, heavy], idx[:, heavy]) and torch.equal(rec[:, ~heavy] >> 2, idx[:, ~heavy] >> 2)
    x = torch.randn(3, d, generator=g)
    lay.hull_thresholds = (0.0, 1e9, 1e9)  # every channel at depth 2
    y = lay(x)
    w2 = torch.gather(luts[2], 1, idx >> 4)
    assert torch.allclose(y, x @ w2.to(torch.float16).float().t(), atol=1e-3)
    lay.hull_thresholds = ()  # no thresholds: heavy at 6, light clamped to 4
    y = lay(x)
    w_ref = torch.where(heavy.unsqueeze(0), torch.gather(luts[6], 1, idx), torch.gather(luts[4], 1, idx >> 2))
    assert torch.allclose(y, x @ w_ref.to(torch.float16).float().t(), atol=1e-3)
    return {"grinqh_ap_pack_roundtrip": 1.0, "grinqh_ap_dequant_ok": 1.0}
