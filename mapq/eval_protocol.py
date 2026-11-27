"""Locked Stage 2 Evaluation & Calibration Protocol for Edge SLM/LLM Quantization."""

import gc
import hashlib
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from mapq.bitplane_kernel import (
    BitPlanePackedLinear,
)
from mapq.dynaslice6 import (
    compute_energy_perm_and_equalization,
    DynaSlice6Linear,
    allocate_dynaslice6_lagrangian_budgets_streaming,
    measure_unbiased_heldout_coding_gain,
    quantize_dynaslice6_layer,
)
from mapq.solvers import (
    allocate_lagrangian_layer_budgets,
    allocate_teal_lagrangian_budgets_streaming,
    quantize_floor_mobislice_layer,
    quantize_gptq_layer,
    quantize_hmapq_c1_layer,
    quantize_mapq_lifted_layer,
    refine_drq_layer,
    refine_jointq_layer,
)
from mapq.wina_baseline import (
    WINASparseW4Linear,
    allocate_wina_lagrangian_budgets_streaming,
    apply_wina_tensor_transform,
)


class SpAxMoBiSliceLinear(nn.Module):
    """Baseline 3: SpAx (2610.02598) + MoBiSlice (2602.20191) unbiased floor-aligned bit-slice layer."""

    def __init__(
        self,
        q_codes: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        k_top_frac: float,
        k_mid_frac: float,
        group_size: int = 128,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        m, d = q_codes.shape
        self.in_features = d
        self.out_features = m
        self.group_size = group_size
        self.k_top_frac = float(k_top_frac)
        self.k_mid_frac = float(k_mid_frac)

        s_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]
        z_exp = zeros.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]
        # Faithful unbiased floor-aligned MoBiSlice Eq. 11-12 (q was floor-quantized onto 16 intervals)
        w_top = s_exp * (q_codes.to(torch.float32) + 0.5 - z_exp)
        q_2bit = (q_codes >> 2).to(torch.float32)
        w_mid = s_exp * (4.0 * q_2bit + 2.0 - z_exp)

        self.register_buffer("w_top", w_top.to(torch.float16))
        self.register_buffer("w_mid", w_mid.to(torch.float16))
        self.register_buffer("bias", bias.detach().to(torch.float16).clone() if bias is not None else None)
        self.total_tokens_metered = 0
        self.total_weight_bits_read = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        T, d = x_2d.shape
        k_top = max(1, min(d, int(round(self.k_top_frac * d))))
        k_mid = max(0, min(d - k_top, int(round(self.k_mid_frac * d))))

        abs_x = x_2d.abs()
        _, idx_sorted = torch.sort(abs_x, dim=-1, descending=True)
        rank = torch.argsort(idx_sorted, dim=-1)
        mask_top = (rank < k_top).to(x.dtype)
        mask_mid = ((rank >= k_top) & (rank < k_top + k_mid)).to(x.dtype)

        eff_b = (4.0 * k_top + 2.0 * k_mid) / float(d)
        self.total_tokens_metered += T
        self.total_weight_bits_read += eff_b * T

        out = F.linear(x_2d * mask_top, self.w_top.to(x.dtype)) + F.linear(x_2d * mask_mid, self.w_mid.to(x.dtype))
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out.reshape(*orig_shape[:-1], self.out_features)


class TEALSparseW4Linear(nn.Module):
    """Baseline 2 (and Base for Custom Composite): TEAL magnitude activation sparsity + 4-bit GPTQ* weights."""

    def __init__(
        self,
        w_hat: torch.Tensor,
        tau: float,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        m, d = w_hat.shape
        self.in_features = d
        self.out_features = m
        self.tau = float(tau)
        self.register_buffer("w_hat", w_hat.to(torch.float16))
        self.register_buffer("bias", bias.detach().to(torch.float16).clone() if bias is not None else None)
        self.total_tokens_metered = 0
        self.total_weight_bits_read = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if self.tau <= 0.0:
            self.total_tokens_metered += x_2d.shape[0]
            self.total_weight_bits_read += 4.0 * x_2d.shape[0]
            out = F.linear(x_2d, self.w_hat.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
            return out.reshape(*orig_shape[:-1], self.out_features)
        mask = (x_2d.abs() >= self.tau).to(x.dtype)
        self.total_tokens_metered += x_2d.shape[0]
        self.total_weight_bits_read += float(mask.to(torch.float32).mean().item()) * 4.0 * x_2d.shape[0]
        out = F.linear(x_2d * mask, self.w_hat.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        return out.reshape(*orig_shape[:-1], self.out_features)


class StaticQuantLinear(nn.Module):
    """Static W3 / W2 / mixed-bit quantized linear layer (GPTQ*+DRQ, JointQ)."""

    def __init__(
        self,
        w_hat: torch.Tensor,
        nominal_bits: float,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        m, d = w_hat.shape
        self.in_features = d
        self.out_features = m
        self.nominal_bits = float(nominal_bits)
        self.register_buffer("w_hat", w_hat.to(torch.float16))
        self.register_buffer("bias", bias.detach().to(torch.float16).clone() if bias is not None else None)
        self.total_tokens_metered = 0
        self.total_weight_bits_read = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        self.total_tokens_metered += x_2d.shape[0]
        self.total_weight_bits_read += self.nominal_bits * x_2d.shape[0]
        out = F.linear(x_2d, self.w_hat.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        return out.reshape(*orig_shape[:-1], self.out_features)


class SpAxEqLinear(SpAxMoBiSliceLinear):
    """Stage 6 control: SpAx-style three-tier layer on equalized weights W' = W diag(d).

    Tier selection keeps SpAx's own rule (rank of |x|); the weights were quantized after DynaSlice's
    channel equalization, so the layer computes (x / d) W'^T. inv_d costs 16 bits per input channel.
    """

    def __init__(self, q_codes, scales, zeros, k_top_frac, k_mid_frac, inv_d, group_size=128, bias=None):
        super().__init__(q_codes, scales, zeros, k_top_frac, k_mid_frac, group_size=group_size, bias=bias)
        self.register_buffer("inv_d", inv_d.to(torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        T, d = x_2d.shape
        k_top = max(1, min(d, int(round(self.k_top_frac * d))))
        k_mid = max(0, min(d - k_top, int(round(self.k_mid_frac * d))))
        rank = torch.argsort(torch.argsort(x_2d.abs(), dim=-1, descending=True), dim=-1)
        mask_top = (rank < k_top).to(x.dtype)
        mask_mid = ((rank >= k_top) & (rank < k_top + k_mid)).to(x.dtype)
        self.total_tokens_metered += T
        self.total_weight_bits_read += (4.0 * k_top + 2.0 * k_mid) / float(d) * T
        x_eq = x_2d * self.inv_d.to(x.dtype)
        out = F.linear(x_eq * mask_top, self.w_top.to(x.dtype)) + F.linear(x_eq * mask_mid, self.w_mid.to(x.dtype))
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out.reshape(*orig_shape[:-1], self.out_features)


def _rtn_asym(w: torch.Tensor, bits: int, group_size: int, clip: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Round-to-nearest asymmetric group quantize-dequantize; `clip` [m, G] shrinks each group's range."""
    m, d = w.shape
    w_g = w.view(m, d // group_size, group_size)
    w_max, w_min = w_g.amax(dim=-1), w_g.amin(dim=-1)
    if clip is not None:
        w_max, w_min = w_max * clip, w_min * clip
    q_max = float((1 << bits) - 1)
    s = torch.clamp(w_max - w_min, min=1e-6) / q_max
    z = torch.round(-w_min / s).clamp(0.0, q_max)
    q = torch.clamp(torch.round(w_g / s.unsqueeze(-1)) + z.unsqueeze(-1), 0.0, q_max)
    return ((q - z.unsqueeze(-1)) * s.unsqueeze(-1)).view(m, d)


@torch.no_grad()
def quantize_awq_layer(
    w: torch.Tensor, x_cal: torch.Tensor, bits: int = 4, group_size: int = 128, n_grid: int = 20, n_tok: int = 512
) -> torch.Tensor:
    """AWQ-style W4 (Lin et al., 2024), per-linear re-implementation without fine-tuning.

    1) activation-aware scale s = mean|x|^a / sqrt(max*min), a on a 20-point grid, chosen by output MSE;
    2) per-(row, group) clipping-ratio search on the scaled weights (AWQ auto_clip), by output MSE.
    Scales are kept unfused (exactly representable by folding into the preceding op), so storage is W4 g128.
    """
    m, d = w.shape
    w_f = w.to(torch.float32)
    x_t = x_cal[:, : min(n_tok, x_cal.shape[1])].t().to(torch.float32)  # [T, d]
    x_mean = x_cal.abs().to(torch.float32).mean(dim=1).clamp(min=1e-8)
    y_ref = x_t @ w_f.t()
    best_err, best_s = float("inf"), torch.ones(d, device=w.device)
    for i in range(n_grid):
        a = i / n_grid
        s = x_mean.pow(a)
        s = s / torch.sqrt(s.max() * s.min())
        w_hat = _rtn_asym(w_f * s.unsqueeze(0), bits, group_size) / s.unsqueeze(0)
        err = float(((x_t @ w_hat.t() - y_ref) ** 2).mean().item())
        if err < best_err:
            best_err, best_s = err, s
    w_s = w_f * best_s.unsqueeze(0)
    x_s = (x_t / best_s.unsqueeze(0)).view(x_t.shape[0], d // group_size, group_size)  # [T, G, gs]
    n_g = d // group_size
    best_clip = torch.ones(m, n_g, device=w.device)
    best_gerr = torch.full((m, n_g), float("inf"), device=w.device)
    for r in torch.linspace(1.0, 0.5, 11).tolist():
        clip = torch.full((m, n_g), r, device=w.device)
        dw = (_rtn_asym(w_s, bits, group_size, clip) - w_s).view(m, n_g, group_size)
        gerr = torch.einsum("tgk,mgk->tmg", x_s, dw).pow(2).mean(dim=0)  # [m, G]
        better = gerr < best_gerr
        best_gerr = torch.where(better, gerr, best_gerr)
        best_clip = torch.where(better, clip, best_clip)
        del dw, gerr
    return _rtn_asym(w_s, bits, group_size, best_clip) / best_s.unsqueeze(0)


@torch.no_grad()
def quantize_lm_head(
    model: nn.Module,
    calib_seqs: torch.Tensor,
    method: str,
    target_bits: float,
    device: torch.device,
    group_size: int = 128,
    max_tokens: int = 4096,
) -> Dict[str, Any]:
    """Quantize `model.lm_head` in the format the Jetson harness uses in its quantized-head mode.

    DynaSlice -> a DynaSlice layer at the run's target read rate; TEAL -> TEAL-W4; static W4 -> GPTQ W4.
    The input embedding stays FP16 (a tied head is untied). Inputs come from the already-quantized model.
    """
    t0 = time.time()
    head = model.lm_head
    cap: List[torch.Tensor] = []

    def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: Any) -> None:
        if sum(t.shape[0] for t in cap) < max_tokens:
            cap.append(inp[0].detach().reshape(-1, inp[0].shape[-1]))

    h = head.register_forward_hook(_hook)
    for s_i in range(min(16, calib_seqs.shape[0])):
        _ = model(calib_seqs[s_i : s_i + 1].to(device), use_cache=False)
    h.remove()
    x_cal = torch.cat(cap, dim=0)[:max_tokens].t().contiguous()
    w_orig = head.weight.detach().clone()
    b_orig = head.bias.detach() if getattr(head, "bias", None) is not None else None

    if method.startswith("dynaslice_v2_222"):
        new_mod, _ = quantize_dynaslice6_layer(
            w_orig, x_cal, target_bits=target_bits, allowed_depths=(0, 2, 4, 6), group_size=group_size,
            heavy_tail_frac=0.25, eq_alpha=0.5, use_lut_refit=True, bias=b_orig,
        )
    elif method == "teal_gptq_w4":
        wh4, _, _, _, _ = quantize_gptq_layer(w_orig, x_cal, bits=4, group_size=group_size, actorder=True, mse_search=True)
        new_mod = TEALSparseW4Linear(wh4, tau=_solve_teal_tau(x_cal, target_bits), bias=b_orig)
    elif method in ("gptq_w4", "w4_gptq_drq"):
        wh4, _, _, _, _ = quantize_gptq_layer(w_orig, x_cal, bits=4, group_size=group_size, actorder=True, mse_search=True)
        new_mod = StaticQuantLinear(wh4, nominal_bits=4.0, bias=b_orig)
    else:
        raise ValueError(f"No quantized-head mode for method {method}")
    model.lm_head = new_mod.to(device)
    if hasattr(model.config, "tie_word_embeddings"):
        model.config.tie_word_embeddings = False
    del x_cal, w_orig, cap
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"head_calib_time_s": round(time.time() - t0, 2)}


@torch.no_grad()
def set_dynaslice_operating_point(
    model: nn.Module,
    calib_seqs: torch.Tensor,
    target_read_bits: float,
    device: torch.device,
    group_size: int = 128,
    n_seqs: int = 8,
    n_iter: int = 18,
) -> Dict[str, float]:
    """Single-checkpoint operating-point switch: scale every DynaSlice threshold by one global factor c.

    Weights, codebooks, scales and per-layer threshold ratios stay those calibrated once; only c changes.
    c is bisected (in log2) on calibration sequences so that the metered mean read bits (raw planes,
    parameter-weighted over all DynaSlice layers) match `target_read_bits`. No test data is used.
    """
    ds_mods = [m for m in model.modules() if isinstance(m, DynaSlice6Linear)]
    for m in ds_mods:
        if not hasattr(m, "_base_thresholds"):
            m._base_thresholds = tuple(m.hull_thresholds)
    seqs = calib_seqs[:n_seqs].to(device)

    for m in ds_mods:
        m.enable_eval_cache(True)

    def _bits_at(log2c: float) -> float:
        c = 2.0 ** log2c
        for m in ds_mods:
            m.hull_thresholds = tuple(t * c for t in m._base_thresholds)
        _read_and_reset_bit_meters(model, group_size)
        for i in range(seqs.shape[0]):
            _ = model(seqs[i : i + 1], use_cache=False)
        return _read_and_reset_bit_meters(model, group_size)[1]

    lo, hi = -6.0, 6.0  # bits decrease as c grows
    best = (float("inf"), 0.0, 0.0)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        b = _bits_at(mid)
        if abs(b - target_read_bits) < best[0]:
            best = (abs(b - target_read_bits), mid, b)
        if b > target_read_bits:
            lo = mid
        else:
            hi = mid
    b_final = _bits_at(best[1])
    return {"threshold_scale": round(2.0 ** best[1], 5), "calib_read_bits": round(b_final, 4)}


# ---------------------------------------------------------------------------------------------
# GRINQH-style baseline (Oberlander et al., arXiv 2606.23419), re-implemented from Sec. 3.2-3.3 and
# App. A; no official code is public. See reviews/grinqh_baseline_spec.md for every default chosen.
# ---------------------------------------------------------------------------------------------
# Table 3 rows usable at b_max=6: the b_max=6 rows and the b_max=8 rows whose 8-bit share is 0
GRINQH_TABLE3_P = ((0.30, 0.35, 0.18, 0.17), (0.15, 0.56, 0.13, 0.16), (0.25, 0.30, 0.30, 0.15), (0.30, 0.21, 0.33, 0.16),
                   (0.30, 0.35, 0.28, 0.07), (0.15, 0.68, 0.13, 0.04), (0.25, 0.30, 0.41, 0.04), (0.20, 0.40, 0.32, 0.08))


@torch.no_grad()
def quantize_grinqh6_layer(w: torch.Tensor, x_cal: torch.Tensor, faithful: bool, group_size: int = 128,
                           bias: Optional[torch.Tensor] = None, full_res: bool = False) -> DynaSlice6Linear:
    """Symmetric 6-bit RTN g128 codes stored as 2+2+2 planes with GRINQH's midpoint truncation levels.

    GRINQH's level Delta * (q_b * 2^(6-b) + 2^(5-b) - 32) is the bucket midpoint for a mid-rise grid (code q = value
    q - 31.5). Our RTN grid is mid-tread (code q = value q - 32), so the unbiased midpoint is 0.5 lower: without the
    shift every truncated weight carries a +0.5 Delta bias, which collapses the matched variant (largest-|x| light
    channels read at depth 4). In units of Delta: lut2 = 16 q2 - 24.5, lut4 = 4 q4 - 30.5,
    depth 6 = lut4 + {-1.5,-0.5,0.5,1.5}[q6 & 3] = q6 - 32 (exact). Depth 0 reads nothing.
    faithful: every channel stores 6 bits; matched: 6 bits only on DynaSlice's static top-25% channels.
    Thresholds are set later for the whole model by `select_grinqh_distribution`.
    """
    m, d = w.shape
    w_f = w.to(torch.float32)
    if faithful:
        # GRINQH groups input channels in natural order (llm-compressor RTN, independent of calibration)
        perm = torch.arange(d, device=w.device)
        n_heavy = d
    else:
        # storage-matched control: the same static top-25% heavy set as DynaSlice, but a stable partition
        # (natural order inside the heavy and the light subsets) so no energy sorting of the RTN groups
        perm_e, _, _, ch_maxp, _ = compute_energy_perm_and_equalization(
            w_f, x_cal.to(torch.float32), group_size=group_size, heavy_tail_frac=0.25, eq_alpha=0.0
        )
        n_heavy = int((ch_maxp >= 6).sum().item())
        heavy = torch.zeros(d, dtype=torch.bool, device=w.device)
        heavy[perm_e[:n_heavy]] = True
        idx = torch.arange(d, device=w.device)
        perm = torch.cat([idx[heavy], idx[~heavy]])
        if full_res:  # debug control: matched channel order, but every channel keeps 6 bits
            n_heavy = d
    w_p = w_f.index_select(1, perm).view(m, d // group_size, group_size)
    delta = (w_p.abs().amax(dim=-1) / 31.0).to(torch.float16).to(torch.float32).clamp_min(1e-6)  # [M, G]
    q6 = (torch.round(w_p / delta.unsqueeze(-1)) + 32.0).clamp(0, 63).view(m, d).to(torch.int32)
    dev = w.device
    luts = {
        1: torch.tensor([-16.5, 15.5], device=dev),
        2: torch.tensor([-24.5, -8.5, 7.5, 23.5], device=dev),
        3: torch.arange(8.0, device=dev) * 8.0 - 28.5,
        4: torch.arange(16.0, device=dev) * 4.0 - 30.5,
    }
    c_res = torch.tensor([-1.5, -0.5, 0.5, 1.5], device=dev)
    layer = DynaSlice6Linear(d, m, n_heavy, group_size, (0, 2, 4, 6), (), bias).to(dev)
    layer.pack_from_codes(
        (q6 >> 2), (q6 & 3)[:, :n_heavy] if n_heavy > 0 else None, delta, luts, c_res, perm,
        torch.ones(d, device=dev), torch.ones(d, device=dev),
    )
    layer._grinqh = True
    return layer


@torch.no_grad()
def select_grinqh_distribution(
    model: nn.Module, calib_seqs: torch.Tensor, target_bits: float, device: torch.device, group_size: int = 128,
    eps: float = 0.02, n_accept: int = 15, max_tries: int = 250, seed: int = 0, n_seqs: int = 8,
) -> Dict[str, Any]:
    """GRINQH Sec. 3.2 / App. A.3: one global P for all layers; per-layer thresholds = percentiles of |x|.

    For a candidate P, one forward pass over the calibration batch computes, in a pre-hook of every
    GRINQH layer (so upstream layers already use their thresholds), the |x| percentiles at cumsum(P)
    for each sequence and averages them over sequences. A second pass gives calibration perplexity.
    Candidates: the paper's Table 3 rows and Dirichlet(1) samples with p0 in [0.15, 0.30]; a candidate
    is kept if its metered calibration read rate is within eps of target_bits; the kept candidate with
    the lowest calibration perplexity wins. No test data is used.
    """
    mods = [m for m in model.modules() if getattr(m, "_grinqh", False)]
    for m in mods:
        m.enable_eval_cache(True)
    seqs = calib_seqs[:n_seqs].to(device)
    depths_t = torch.tensor([0.0, 2.0, 4.0, 6.0])

    def _apply(P: Tuple[float, ...]) -> Tuple[float, float]:
        cum = torch.cumsum(torch.tensor(P[:-1], dtype=torch.float32), 0).clamp(0.0, 1.0).to(device)

        def _pre(mod: nn.Module, args: Tuple[Any, ...]) -> None:
            x = args[0].reshape(seqs.shape[0], -1, mod.in_features).abs().to(torch.float32)
            qs = []
            for b in range(x.shape[0]):
                a = x[b].flatten()
                if a.numel() > 2 ** 24:  # torch.quantile size limit: fixed strided subsample
                    a = a[:: (a.numel() + 2 ** 24 - 1) // 2 ** 24]
                qs.append(torch.quantile(a, cum))
            th = torch.stack(qs).mean(0)
            mod.hull_thresholds = tuple(float(t) for t in th.tolist())

        hs = [m.register_forward_pre_hook(_pre) for m in mods]
        _read_and_reset_bit_meters(model, group_size)
        logits = model(seqs, use_cache=False).logits  # same pass: every layer already uses its thresholds
        for h in hs:
            h.remove()
        bits = _read_and_reset_bit_meters(model, group_size)[1]
        nll, n_tok = 0.0, 0
        for i in range(seqs.shape[0]):
            lg = logits[i, :-1, :].to(torch.float32)
            nll += float(F.cross_entropy(lg, seqs[i, 1:], reduction="sum").item())
            n_tok += seqs.shape[1] - 1
        del logits
        return bits, math.exp(min(50.0, nll / n_tok))

    g = torch.Generator().manual_seed(seed)
    matched = any(m.n_heavy_ch < m.in_features for m in mods)
    cands: List[Tuple[float, ...]] = list(GRINQH_TABLE3_P)
    accepted: List[Tuple[float, float, Tuple[float, ...]]] = []
    tried = 0
    while len(accepted) < n_accept and tried < max_tries:
        if cands:
            P = cands.pop(0)
        else:
            e = -torch.log(torch.rand(4, generator=g).clamp_min(1e-12))  # Dirichlet(1) via exponentials
            p = e / e.sum()
            nominal = float((p * depths_t).sum())
            # cheap pre-filter: read rate can only fall below the nominal one (4-bit clamp when matched)
            hi_nom = target_bits + eps + (1.5 * float(p[3]) if matched else 0.05)  # 4-bit clamp costs <= 2*0.75*p3
            if not (0.15 <= float(p[0]) <= 0.30) or not (target_bits - eps - 0.05 <= nominal <= hi_nom):
                continue
            P = tuple(round(float(v), 4) for v in p)
        tried += 1
        bits, ppl = _apply(P)
        if abs(bits - target_bits) <= eps:
            accepted.append((ppl, bits, P))
    if not accepted:
        raise RuntimeError(f"GRINQH: no candidate P reached {target_bits}+-{eps} read bits in {tried} tries")
    best_ppl, best_bits, best_P = min(accepted)
    _apply(best_P)
    return {"grinqh_P": list(best_P), "grinqh_calib_ppl": round(best_ppl, 4), "grinqh_calib_bits": round(best_bits, 4),
            "grinqh_n_accepted": len(accepted), "grinqh_n_tried": tried}


def load_locked_datasets(
    tokenizer: Any,
    seed: int = 0,
    n_calib: int = 64,
    seq_len: int = 512,
    n_val_seqs: int = 48,
    max_zs_per_task: int = 100,
    mmlu_subjects: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Load and hash deterministic Stage 2/4 calibration and validation splits (Test set stays locked)."""
    from datasets import load_dataset

    wt2_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt2_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")

    train_text = "\n\n".join([t for t in wt2_train["text"] if len(t.strip()) > 0])
    val_text = "\n\n".join([t for t in wt2_val["text"] if len(t.strip()) > 0])

    train_ids = tokenizer(train_text, return_tensors="pt").input_ids[0]
    val_ids = tokenizer(val_text, return_tensors="pt").input_ids[0]

    g = torch.Generator()
    g.manual_seed(seed)
    max_start = train_ids.shape[0] - seq_len - 1
    starts = torch.randint(0, max_start, (n_calib,), generator=g)
    calib_seqs = torch.stack([train_ids[s : s + seq_len] for s in starts], dim=0)

    calib_hash = hashlib.sha256(calib_seqs.numpy().tobytes()).hexdigest()[:16]

    n_wt2_val = min(n_val_seqs, val_ids.shape[0] // seq_len)
    wt2_val_seqs = val_ids[: n_wt2_val * seq_len].view(n_wt2_val, seq_len)

    ood_texts: List[str] = []
    zeroshot_items: List[Dict[str, Any]] = []
    shift_items: List[Dict[str, Any]] = []

    for task_name, cfg_name in [("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")]:
        ds = load_dataset("allenai/ai2_arc", cfg_name, split="validation")
        for i, row in enumerate(ds):
            if i >= max_zs_per_task:
                break
            q_str = row["question"]
            choices = row["choices"]["text"]
            labels = row["choices"]["label"]
            ans_key = row["answerKey"]
            if ans_key in labels and len(choices) >= 2:
                gold_idx = labels.index(ans_key)
                zeroshot_items.append({
                    "task": task_name,
                    "prompt": f"Question: {q_str}\nAnswer:",
                    "choices": [f" {c}" for c in choices],
                    "gold": gold_idx,
                })
                ood_texts.append(f"{q_str} {choices[gold_idx]}")

    try:
        wg_ds = load_dataset("allenai/winogrande", "winogrande_xs", split="validation")
        for i, row in enumerate(wg_ds):
            if i >= max_zs_per_task:
                break
            sent = row["sentence"]
            opt1, opt2 = row["option1"], row["option2"]
            gold = int(row["answer"]) - 1
            zeroshot_items.append({
                "task": "winogrande",
                "prompt": "Complete the sentence correctly:",
                "choices": [f" {sent.replace('_', opt1)}", f" {sent.replace('_', opt2)}"],
                "gold": gold,
            })
            ood_texts.append(sent.replace("_", opt1 if gold == 0 else opt2))
    except Exception:
        pass

    try:
        hs_ds = load_dataset("Rowan/hellaswag", split="validation")
        for i, row in enumerate(hs_ds):
            if i >= max_zs_per_task:
                break
            ctx = row["ctx"]
            endings = row["endings"]
            gold = int(row["label"])
            zeroshot_items.append({
                "task": "hellaswag",
                "prompt": ctx,
                "choices": [f" {e}" for e in endings],
                "gold": gold,
            })
            ood_texts.append(f"{ctx} {endings[gold]}")
    except Exception:
        pass

    subjects_to_use = list(mmlu_subjects) if mmlu_subjects is not None else [
        "high_school_mathematics",
        "high_school_physics",
        "college_mathematics",
        "high_school_computer_science",
    ]
    for subj in subjects_to_use:
        try:
            mmlu_ds = load_dataset("cais/mmlu", subj, split="validation")
            for row in mmlu_ds:
                q_str = row["question"]
                ch = row["choices"]
                gold = int(row["answer"])
                shift_items.append({
                    "task": "mmlu_stem",
                    "prompt": f"Problem ({subj}): {q_str}\nSolution:",
                    "choices": [f" {c}" for c in ch],
                    "gold": gold,
                })
                ood_texts.append(f"Problem: {q_str} Solution: {ch[gold]}")
        except Exception:
            pass

    if len(shift_items) < 20 and len(zeroshot_items) >= 40:
        shift_items.extend(zeroshot_items[-40:])

    ood_joined = "\n\n".join(ood_texts * 6)
    ood_ids = tokenizer(ood_joined, return_tensors="pt").input_ids[0]
    n_ood_val = min(n_val_seqs // 2, max(1, ood_ids.shape[0] // seq_len))
    ood_val_seqs = ood_ids[: n_ood_val * seq_len].view(n_ood_val, seq_len)

    return {
        "eval_split": "val",
        "calib_seqs": calib_seqs,
        "calib_hash": calib_hash,
        "wt2_val_seqs": wt2_val_seqs,
        "ood_val_seqs": ood_val_seqs,
        "kl_seqs": wt2_val_seqs[:8],
        "zeroshot_items": zeroshot_items,
        "shift_items": shift_items,
    }


def _sha16(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()[:16]


def load_heldout_test_datasets(
    tokenizer: Any,
    seed: int = 0,
    n_calib: int = 64,
    calib_seq_len: int = 512,
    eval_seq_len: int = 2048,
    n_c4_seqs: int = 64,
    max_zs_per_task: int = 500,
    max_mmlu_per_subj: int = 100,
    mmlu_subjects: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Pre-registered Stage 5 ONE-TIME strictly held-out test suite (Audit B4 compliant).

    Splits (100% disjoint from Stage 2/3/4 calibration & validation sets, asserted by SHA-256):
      - Calibration: WikiText-2 train (64 x 512 tokens, seeded by `seed`).
      - WikiText-2 Test: FULL `wikitext-2-raw-v1` `split='test'` at standard `seq_len=2048`.
      - OOD Test: `allenai/c4` ('en', `split='validation'`, streaming) 64 x 2048 = 131K tokens.
      - KL Reference: first 8 x 1024 tokens of WikiText-2 Test (exact per-token nats/tok).
      - Zero-Shot Test (2,000 items, standard lm-eval scoring):
          * ARC-Easy `split='test'` [:500] (`acc_norm`, byte-length normalized)
          * ARC-Challenge `split='test'` [:500] (`acc_norm`, byte-length normalized)
          * WinoGrande `winogrande_xl` `split='validation'` [450:950] (`suffix_sum`, standard lm-eval)
          * HellaSwag `split='validation'` [450:950] (`acc_norm`, byte-length normalized)
      - STEM Shift Test (1,000 items, standard lm-eval 5-shot MMLU `split='test'`):
          * 10 STEM subjects x 100 test items, 5-shot prefix from `split='dev'`, single-token A/B/C/D.
    """
    from itertools import islice
    from datasets import load_dataset

    wt2_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt2_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")

    train_text = "\n\n".join([t for t in wt2_train["text"] if len(t.strip()) > 0])
    test_text = "\n\n".join([t for t in wt2_test["text"] if len(t.strip()) > 0])

    train_ids = tokenizer(train_text, return_tensors="pt").input_ids[0]
    test_ids = tokenizer(test_text, return_tensors="pt").input_ids[0]

    g = torch.Generator()
    g.manual_seed(seed)
    max_start = train_ids.shape[0] - calib_seq_len - 1
    starts = torch.randint(0, max_start, (n_calib,), generator=g)
    calib_seqs = torch.stack([train_ids[s : s + calib_seq_len] for s in starts], dim=0)
    calib_hash = hashlib.sha256(calib_seqs.numpy().tobytes()).hexdigest()[:16]

    n_wt2_test = max(1, test_ids.shape[0] // eval_seq_len)
    wt2_test_seqs = test_ids[: n_wt2_test * eval_seq_len].view(n_wt2_test, eval_seq_len)

    # First 8 x 1024 tokens of WT2 test for exact per-token KL divergence vs FP16
    kl_len = 1024
    n_kl = min(8, test_ids.shape[0] // kl_len)
    kl_seqs = test_ids[: n_kl * kl_len].view(n_kl, kl_len)

    # Disjoint held-out probe sequences (2 x 512 tokens from end of WT2 test) for unbiased B8 coding-gain probe
    probe_start = max(0, test_ids.shape[0] - 2 * 512)
    heldout_probe_seqs = test_ids[probe_start : probe_start + 2 * 512].view(2, 512)

    # Independent OOD web corpus: allenai/c4 en validation (streaming, 64 x 2048 = 131K tokens)
    ood_corpus_name = "allenai/c4:en:validation"
    target_c4_toks = n_c4_seqs * eval_seq_len + 4096
    c4_ids_chunks: List[torch.Tensor] = []
    c4_tok_count = 0
    try:
        c4_stream = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        for row in islice(c4_stream, 2000):
            txt = (row.get("text") or "").strip()
            if len(txt) < 120:
                continue
            ids = tokenizer(txt + "\n\n", add_special_tokens=False, return_tensors="pt").input_ids[0]
            c4_ids_chunks.append(ids)
            c4_tok_count += int(ids.numel())
            if c4_tok_count >= target_c4_toks:
                break
        c4_all = torch.cat(c4_ids_chunks, dim=0)
    except Exception as exc:
        print(f"[warn] C4 streaming unavailable ({exc}); falling back to wikitext-103-raw-v1 test", flush=True)
        ood_corpus_name = "Salesforce/wikitext:wikitext-103-raw-v1:test"
        wt103 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        c4_all = tokenizer("\n\n".join([t for t in wt103["text"] if len(t.strip()) > 0]), return_tensors="pt").input_ids[0]

    n_c4_actual = min(n_c4_seqs, max(1, c4_all.shape[0] // eval_seq_len))
    ood_test_seqs = c4_all[: n_c4_actual * eval_seq_len].view(n_c4_actual, eval_seq_len)

    # Collect Stage 2/3/4 validation hashes to explicitly ASSERT zero overlap!
    val_hashes = set()
    test_hashes = set()
    zeroshot_items: List[Dict[str, Any]] = []
    shift_items: List[Dict[str, Any]] = []

    for task_name, cfg_name in [("arc_easy", "ARC-Easy"), ("arc_challenge", "ARC-Challenge")]:
        ds_val = load_dataset("allenai/ai2_arc", cfg_name, split="validation")
        for i, row in enumerate(ds_val):
            if i >= 450:
                break
            val_hashes.add(_sha16(f"{task_name}|{row['question']}"))

        ds_test = load_dataset("allenai/ai2_arc", cfg_name, split="test")
        added = 0
        for row in ds_test:
            if added >= max_zs_per_task:
                break
            q_str = row["question"]
            choices = row["choices"]["text"]
            labels = row["choices"]["label"]
            ans_key = row["answerKey"]
            h_q = _sha16(f"{task_name}|{q_str}")
            if h_q in val_hashes:
                continue
            if ans_key in labels and len(choices) >= 2:
                gold_idx = labels.index(ans_key)
                test_hashes.add(h_q)
                zeroshot_items.append({
                    "task": task_name,
                    "score_mode": "acc_norm",
                    "prompt": f"Question: {q_str}\nAnswer:",
                    "choices": [f" {c}" for c in choices],
                    "gold": gold_idx,
                })
                added += 1

    # WinoGrande: validation [0:450] was used in Stage 2/3/4C -> strictly hold out [450 : 450+max_zs_per_task]
    wg_ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    for i in range(min(450, len(wg_ds))):
        val_hashes.add(_sha16(f"wg|{wg_ds[i]['sentence']}"))
    wg_added = 0
    for i in range(450, len(wg_ds)):
        if wg_added >= max_zs_per_task:
            break
        row = wg_ds[i]
        sent = row["sentence"]
        if "_" not in sent:
            continue
        h_q = _sha16(f"wg|{sent}")
        if h_q in val_hashes:
            continue
        opt1, opt2 = row["option1"], row["option2"]
        gold = int(row["answer"]) - 1
        u_idx = sent.index("_")
        prefix_base = sent[:u_idx]
        suffix = sent[u_idx + 1 :]
        if len(suffix.strip()) == 0:
            continue
        test_hashes.add(h_q)
        zeroshot_items.append({
            "task": "winogrande",
            "score_mode": "suffix_sum",
            "choice_pairs": [
                (prefix_base + opt1, suffix),
                (prefix_base + opt2, suffix),
            ],
            "gold": gold,
        })
        wg_added += 1

    # HellaSwag: validation [0:450] was used in Stage 2/3/4C -> strictly hold out [450 : 450+max_zs_per_task]
    hs_ds = load_dataset("Rowan/hellaswag", split="validation")
    for i in range(min(450, len(hs_ds))):
        val_hashes.add(_sha16(f"hs|{hs_ds[i]['ctx']}"))
    hs_added = 0
    for i in range(450, len(hs_ds)):
        if hs_added >= max_zs_per_task:
            break
        row = hs_ds[i]
        ctx = row["ctx"]
        h_q = _sha16(f"hs|{ctx}")
        if h_q in val_hashes:
            continue
        endings = row["endings"]
        gold = int(row["label"])
        test_hashes.add(h_q)
        zeroshot_items.append({
            "task": "hellaswag",
            "score_mode": "acc_norm",
            "prompt": ctx,
            "choices": [f" {e}" for e in endings],
            "gold": gold,
        })
        hs_added += 1

    # MMLU STEM 5-shot (dev -> 5-shot header, split='test' -> strictly held out from Stage 2/3/4 split='validation')
    subjects_to_use = list(mmlu_subjects) if mmlu_subjects is not None else [
        "high_school_mathematics",
        "high_school_physics",
        "college_mathematics",
        "high_school_computer_science",
        "college_physics",
        "college_computer_science",
        "elementary_mathematics",
        "conceptual_physics",
        "astronomy",
        "machine_learning",
    ]
    letters = ["A", "B", "C", "D"]
    sp_letter_ids = [tokenizer(f" {ch}", add_special_tokens=False).input_ids for ch in letters]
    if all(len(x) == 1 for x in sp_letter_ids):
        letter_token_ids = [x[0] for x in sp_letter_ids]
        ans_suffix = "Answer:"
    else:
        raw_letter_ids = [tokenizer(ch, add_special_tokens=False).input_ids for ch in letters]
        letter_token_ids = [x[0] for x in raw_letter_ids]
        ans_suffix = "Answer: "

    def _fmt_mmlu_q(q_text: str, ch_list: Sequence[str], ans_idx: Optional[int] = None) -> str:
        s = f"{q_text.strip()}\nA. {ch_list[0]}\nB. {ch_list[1]}\nC. {ch_list[2]}\nD. {ch_list[3]}\n{ans_suffix}"
        if ans_idx is not None:
            sp = " " if ans_suffix == "Answer:" else ""
            s += f"{sp}{letters[ans_idx]}\n\n"
        return s

    for subj in subjects_to_use:
        ds_mval = load_dataset("cais/mmlu", subj, split="validation")
        for row in ds_mval:
            val_hashes.add(_sha16(f"mmlu|{subj}|{row['question']}"))

        ds_mdev = load_dataset("cais/mmlu", subj, split="dev")
        dev_blocks = [_fmt_mmlu_q(r["question"], r["choices"], int(r["answer"])) for r in list(ds_mdev)[:5]]
        subj_nice = subj.replace("_", " ")
        header = f"The following are multiple choice questions (with answers) about {subj_nice}.\n\n"

        ds_mtest = load_dataset("cais/mmlu", subj, split="test")
        m_added = 0
        for row in ds_mtest:
            if m_added >= max_mmlu_per_subj:
                break
            q_str = row["question"]
            h_q = _sha16(f"mmlu|{subj}|{q_str}")
            if h_q in val_hashes:
                continue
            q_block = _fmt_mmlu_q(q_str, row["choices"], None)
            # Keep 5-shot context within 1024 tokens by dropping earliest dev shots only if needed
            prompt_str = header + "".join(dev_blocks) + q_block
            if len(tokenizer(prompt_str, add_special_tokens=False).input_ids) > 1000:
                for k_keep in (3, 2, 1, 0):
                    prompt_str = header + "".join(dev_blocks[:k_keep]) + q_block
                    if len(tokenizer(prompt_str, add_special_tokens=False).input_ids) <= 1000:
                        break
            test_hashes.add(h_q)
            shift_items.append({
                "task": "mmlu_stem",
                "subject": subj,
                "score_mode": "single_token",
                "prompt": prompt_str,
                "choice_token_ids": letter_token_ids,
                "gold": int(row["answer"]),
            })
            m_added += 1

    overlap_n = len(val_hashes & test_hashes)
    assert overlap_n == 0, f"FATAL LEAKAGE: {overlap_n} items overlap between Stage 2/3/4 val and Stage 5 test!"
    test_suite_hash = hashlib.sha256("|".join(sorted(test_hashes)).encode("utf-8")).hexdigest()[:16]
    print(
        f"[disjoint_check] val_items={len(val_hashes)} test_items={len(test_hashes)} overlap=0 "
        f"test_hash={test_suite_hash} wt2_chunks={n_wt2_test}x{eval_seq_len} "
        f"ood={ood_corpus_name}({n_c4_actual}x{eval_seq_len}) PASS",
        flush=True,
    )

    return {
        "eval_split": "test",
        "calib_seqs": calib_seqs,
        "calib_hash": calib_hash,
        "test_suite_hash": test_suite_hash,
        "ood_corpus": ood_corpus_name,
        "wt2_val_seqs": wt2_test_seqs,
        "ood_val_seqs": ood_test_seqs,
        "kl_seqs": kl_seqs,
        "heldout_probe_seqs": heldout_probe_seqs,
        "zeroshot_items": zeroshot_items,
        "shift_items": shift_items,
    }


def get_linear_layers_in_block(block: nn.Module) -> Dict[str, nn.Linear]:
    """Return ordered dictionary of all nn.Linear submodules inside a transformer decoder block."""
    out: Dict[str, nn.Linear] = {}
    for name, mod in block.named_modules():
        if isinstance(mod, nn.Linear):
            out[name] = mod
    return out


def set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


@torch.no_grad()
def collect_model_layer_activations(
    model: nn.Module,
    calib_seqs: torch.Tensor,
    device: torch.device,
    max_tokens_per_layer: int = 1536,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Collect calibration input activations (d x n_tokens) for ALL block linear layers in ONE single forward pass."""
    model.eval()
    layers = model.model.layers
    n_seq = min(6, calib_seqs.shape[0])
    sub_seqs = calib_seqs[:n_seq].to(device)

    captured: Dict[str, List[torch.Tensor]] = {}
    layer_weights: Dict[str, torch.Tensor] = {}
    handles = []

    for b_idx, block in enumerate(layers):
        lin_dict = get_linear_layers_in_block(block)
        for k_name, lin_mod in lin_dict.items():
            full_name = f"layers.{b_idx}.{k_name}"
            captured[full_name] = []
            layer_weights[full_name] = lin_mod.weight.detach().cpu()

            def make_hook(f_name: str):
                def hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], _out: Any):
                    cur_tok = sum(t.shape[0] for t in captured[f_name])
                    if cur_tok < max_tokens_per_layer:
                        x_in = inp[0].detach().reshape(-1, inp[0].shape[-1])
                        need = max_tokens_per_layer - cur_tok
                        captured[f_name].append(x_in[:need].cpu())
                return hook

            handles.append(lin_mod.register_forward_hook(make_hook(full_name)))

    for s_i in range(n_seq):
        _ = model(sub_seqs[s_i : s_i + 1], use_cache=False)

    for h in handles:
        h.remove()

    layer_inputs: Dict[str, torch.Tensor] = {}
    for full_name, chunks in captured.items():
        layer_inputs[full_name] = torch.cat(chunks, dim=0)[:max_tokens_per_layer].t().contiguous()

    return layer_inputs, layer_weights


def _solve_teal_tau(x_cal: torch.Tensor, target_bits: float) -> float:
    keep_frac = max(0.1, min(1.0, target_bits / 4.0))
    if keep_frac >= 0.999:
        return 0.0
    flat_abs = x_cal.abs().flatten()
    k_idx = max(0, min(flat_abs.numel() - 1, int(round((1.0 - keep_frac) * flat_abs.numel()))))
    return float(torch.kthvalue(flat_abs, k_idx + 1).values.item())


@torch.no_grad()
def quantize_model_with_method(
    model: nn.Module,
    calib_seqs: torch.Tensor,
    method: str,
    target_bits: float,
    device: torch.device,
    group_size: int = 128,
    allowed_depths_override: Optional[Sequence[int]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    heldout_probe_seqs: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Quantize all transformer decoder blocks of `model` in-place according to `method`."""
    t0 = time.time()
    model.eval()
    layers = model.model.layers
    n_blocks = len(layers)

    if method == "fp16":
        return {"calibration_time_s": 0.0, "target_bits": 16.0, "n_blocks": n_blocks}
    if method in ("anyprec_s2", "anyprec_s3"):  # authors' code, cloned at run time
        from baselines.anyprec_fakequant import quantize_model_anyprec
        return quantize_model_anyprec(model, calib_seqs, seed_bits=int(method[-1]), device=device, progress_cb=progress_cb)

    is_dynaslice = method.startswith("dynaslice_")
    is_dynaslice_v2 = method.startswith("dynaslice_v2_")
    if allowed_depths_override is not None:
        allowed_depths = tuple(int(k) for k in allowed_depths_override)
    elif method == "dynaslice_4b_ctrl":
        allowed_depths = (0, 2, 3, 4)
    elif "_22_4b" in method:
        allowed_depths = (0, 2, 4)
    elif "_222" in method:
        allowed_depths = (0, 2, 4, 6)
    elif "012346" in method:
        allowed_depths = (0, 1, 2, 3, 4, 6)
    elif is_dynaslice:
        allowed_depths = (0, 2, 3, 4, 6)
    elif method.endswith("_1234"):
        allowed_depths = (0, 1, 2, 3, 4)
    else:
        allowed_depths = (0, 2, 3, 4)

    if is_dynaslice and 6 in allowed_depths:
        heavy_tail_frac = 0.25 if is_dynaslice_v2 else 0.1875
    else:
        heavy_tail_frac = 0.0
    eq_alpha = 0.0 if ("_noeq" in method) else 0.5
    use_lut_refit = is_dynaslice_v2 and ("_norefit" not in method)

    # Optional WINA (ICLR 2026) one-off RMSNorm-invariant sequential SVD orthogonal transform
    wina_transform_info: Dict[str, float] = {}
    if method == "wina_rot_gptq_w4":
        wina_transform_info = apply_wina_tensor_transform(model, device=device)

    # Pre-compute Lagrangian cross-layer budgets when method uses C3 or bounded DynaSlice allocation
    uses_c3_alloc = method in ("hmapq_full_c1_c2_c3", "hmapq_full_c1_c2_c3_1234")
    uses_teal_streaming_alloc = (method == "custom_composite")
    uses_wina_streaming_alloc = (method == "wina_rd_gptq_w4")
    # spax_rd_eq (Stage 6 control) reuses DynaSlice's exact layer budgets (same allocator, same priors)
    uses_dynaslice_alloc = (is_dynaslice and ("_lagr" in method)) or method == "spax_rd_eq"
    if uses_dynaslice_alloc:
        lagrangian_budgets = allocate_dynaslice6_lagrangian_budgets_streaming(
            model=model,
            calib_seqs=calib_seqs,
            device=device,
            target_global_bits=target_bits,
            allowed_depths=(allowed_depths if is_dynaslice else (0, 2, 4, 6)),
            group_size=group_size,
            heavy_tail_frac=(heavy_tail_frac if is_dynaslice else 0.25),
            eq_alpha=eq_alpha,
            min_layer_bits=(None if (is_dynaslice_v2 or not is_dynaslice) else 2.00),
            max_layer_bits=(None if (is_dynaslice_v2 or not is_dynaslice) else 3.50),
            max_tokens=640,
        )
        b_vals = list(lagrangian_budgets.values())
        if b_vals:
            b_sorted = sorted(lagrangian_budgets.items(), key=lambda kv: kv[1])
            print(
                f"[alloc] method={method} min={min(b_vals):.2f} ({b_sorted[0][0]}) "
                f"med={sorted(b_vals)[len(b_vals)//2]:.2f} max={max(b_vals):.2f} ({b_sorted[-1][0]})",
                flush=True,
            )
    elif uses_teal_streaming_alloc:
        # Audit B7: give custom_composite the EXACT same scale-invariant streaming RD-Lagrangian & priors!
        lagrangian_budgets = allocate_teal_lagrangian_budgets_streaming(
            model=model,
            calib_seqs=calib_seqs,
            device=device,
            target_global_bits=target_bits,
            group_size=group_size,
            max_tokens=640,
        )
        b_vals = list(lagrangian_budgets.values())
        if b_vals:
            b_sorted = sorted(lagrangian_budgets.items(), key=lambda kv: kv[1])
            print(
                f"[alloc] method={method} min={min(b_vals):.2f} ({b_sorted[0][0]}) "
                f"med={sorted(b_vals)[len(b_vals)//2]:.2f} max={max(b_vals):.2f} ({b_sorted[-1][0]})",
                flush=True,
            )
    elif uses_wina_streaming_alloc:
        lagrangian_budgets = allocate_wina_lagrangian_budgets_streaming(
            model=model,
            calib_seqs=calib_seqs,
            device=device,
            target_global_bits=target_bits,
            group_size=group_size,
            max_tokens=640,
        )
        b_vals = list(lagrangian_budgets.values())
        if b_vals:
            b_sorted = sorted(lagrangian_budgets.items(), key=lambda kv: kv[1])
            print(
                f"[alloc] method={method} min={min(b_vals):.2f} ({b_sorted[0][0]}) "
                f"med={sorted(b_vals)[len(b_vals)//2]:.2f} max={max(b_vals):.2f} ({b_sorted[-1][0]})",
                flush=True,
            )
    elif uses_c3_alloc:
        layer_inputs_small, layer_weights_small = collect_model_layer_activations(
            model, calib_seqs[:6], device=device, max_tokens_per_layer=1536
        )
        lagrangian_budgets = allocate_lagrangian_layer_budgets(
            layer_inputs_small,
            layer_weights_small,
            target_global_bits=target_bits,
            mode="hmapq",
            allowed_depths=allowed_depths,
            group_size=group_size,
        )
        del layer_inputs_small, layer_weights_small
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        lagrangian_budgets = {}

    n_cal_use = min(16, calib_seqs.shape[0])
    cal_batch = calib_seqs[:n_cal_use].to(device)
    # Audit B1 fix: IDENTICAL 4096-token calibration budget for EVERY method (baselines and DynaSlice alike)!
    max_cap_tok = 4096
    dynaslice_stats_list: List[Dict[str, float]] = []
    unbiased_cg_records: List[Dict[str, Any]] = []

    # Optional passive held-out probe inputs for unbiased B8 coding-gain telemetry (NEVER used during quantization!)
    probe_inps: List[torch.Tensor] = []
    probe_kwargs_list: List[Dict[str, Any]] = []
    run_unbiased_probe = (heldout_probe_seqs is not None) and is_dynaslice

    # Capture block-0 inputs & kwargs once so sequential quantization propagates block-by-block (28x faster!)
    block_inps: List[torch.Tensor] = []
    block_kwargs_list: List[Dict[str, Any]] = []
    use_fast_block_prop = True

    class _StopForward(Exception):
        pass

    def _catch_pre_hook(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
        kw = {k: v for k, v in kwargs.items()}
        if len(args) > 0:
            inp_h = args[0].detach()
        elif "hidden_states" in kw:
            inp_h = kw.pop("hidden_states").detach()
        else:
            raise RuntimeError("Unexpected decoder block signature")
        block_inps.append(inp_h)
        block_kwargs_list.append(kw)
        raise _StopForward()

    try:
        h_catch = layers[0].register_forward_pre_hook(_catch_pre_hook, with_kwargs=True)
        for s_i in range(n_cal_use):
            try:
                _ = model(cal_batch[s_i : s_i + 1], use_cache=False)
            except _StopForward:
                pass
        h_catch.remove()
        if len(block_inps) != n_cal_use:
            use_fast_block_prop = False
        else:
            _ = layers[0](block_inps[0], **block_kwargs_list[0])
    except Exception:
        use_fast_block_prop = False

    if run_unbiased_probe and use_fast_block_prop:
        p_batch = heldout_probe_seqs.to(device)
        def _catch_probe(_mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
            kw = {k: v for k, v in kwargs.items()}
            inp_h = args[0].detach() if len(args) > 0 else kw.pop("hidden_states").detach()
            probe_inps.append(inp_h)
            probe_kwargs_list.append(kw)
            raise _StopForward()
        h_p = layers[0].register_forward_pre_hook(_catch_probe, with_kwargs=True)
        for p_i in range(p_batch.shape[0]):
            try:
                _ = model(p_batch[p_i : p_i + 1], use_cache=False)
            except _StopForward:
                pass
        h_p.remove()
        if len(probe_inps) != p_batch.shape[0]:
            run_unbiased_probe = False

    ap_books: Dict[str, Any] = {}
    if method in ("grinqh6ap", "grinqh6ap_matched"):
        from baselines.grinqh_ap import compute_anyprec_codebooks
        ap_books = compute_anyprec_codebooks(model, calib_seqs, device)

    for b_idx, block in enumerate(layers):
        lin_dict = get_linear_layers_in_block(block)
        captured: Dict[str, List[torch.Tensor]] = {k: [] for k in lin_dict}
        handles = []

        def make_hook(k_name: str):
            def hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], _out: Any):
                x_in = inp[0].detach().reshape(-1, inp[0].shape[-1])
                if sum(t.shape[0] for t in captured[k_name]) < max_cap_tok:
                    captured[k_name].append(x_in)
            return hook

        for k_name, lin_mod in lin_dict.items():
            handles.append(lin_mod.register_forward_hook(make_hook(k_name)))

        if use_fast_block_prop:
            for s_i in range(n_cal_use):
                _ = block(block_inps[s_i], **block_kwargs_list[s_i])
        else:
            for s_i in range(n_cal_use):
                _ = model(cal_batch[s_i : s_i + 1], use_cache=False)

        for h in handles:
            h.remove()

        # Passive held-out probe capture for unbiased B8 coding-gain validation (strictly disjoint from x_cal!)
        probe_cap: Dict[str, List[torch.Tensor]] = {k: [] for k in lin_dict}
        if run_unbiased_probe:
            p_handles = []
            def make_phook(k_name: str):
                def phook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], _out: Any):
                    if sum(t.shape[0] for t in probe_cap[k_name]) < 512:
                        probe_cap[k_name].append(inp[0].detach().reshape(-1, inp[0].shape[-1]))
                return phook
            for k_name, lin_mod in lin_dict.items():
                p_handles.append(lin_mod.register_forward_hook(make_phook(k_name)))
            for p_i in range(len(probe_inps)):
                _ = block(probe_inps[p_i], **probe_kwargs_list[p_i])
            for h in p_handles:
                h.remove()

        for k_name, lin_mod in lin_dict.items():
            full_name = f"layers.{b_idx}.{k_name}"
            x_cal = torch.cat(captured[k_name], dim=0)[:max_cap_tok].t().contiguous()  # [d, n_tok]
            w_orig = lin_mod.weight.detach()
            b_orig = lin_mod.bias.detach() if lin_mod.bias is not None else None
            m, d = w_orig.shape
            b_layer = float(lagrangian_budgets.get(full_name, target_bits))

            if method == "w4_gptq_drq":
                # Audit B7: Storage-matched dense 4-bit GPTQ*+DRQ baseline (4.16b read & stored)
                _, q4, s4, z4, H4 = quantize_gptq_layer(
                    w_orig, x_cal, bits=4, group_size=group_size, actorder=True, mse_search=True
                )
                wh4_drq, _ = refine_drq_layer(w_orig, q4, s4, z4, H4, bits=4, group_size=group_size)
                new_mod = StaticQuantLinear(wh4_drq, nominal_bits=4.0, bias=b_orig).to(device)

            elif method == "gptq_drq_w3":
                if target_bits < 2.95:
                    frac_3bit = max(0.0, min(1.0, target_bits - 2.0))
                    m3 = int(round(frac_3bit * m))
                else:
                    m3 = m
                w_hat_full = torch.zeros_like(w_orig)
                if m3 > 0:
                    wh3, q3, s3, z3, H3 = quantize_gptq_layer(
                        w_orig[:m3], x_cal, bits=3, group_size=group_size, actorder=True, mse_search=True
                    )
                    wh3_drq, _ = refine_drq_layer(w_orig[:m3], q3, s3, z3, H3, bits=3, group_size=group_size)
                    w_hat_full[:m3] = wh3_drq
                if m3 < m:
                    wh2, q2, s2, z2, H2 = quantize_gptq_layer(
                        w_orig[m3:], x_cal, bits=2, group_size=group_size, actorder=True, mse_search=True
                    )
                    wh2_drq, _ = refine_drq_layer(w_orig[m3:], q2, s2, z2, H2, bits=2, group_size=group_size)
                    w_hat_full[m3:] = wh2_drq
                eff_b = (3.0 * m3 + 2.0 * (m - m3)) / float(m)
                new_mod = StaticQuantLinear(w_hat_full, nominal_bits=eff_b, bias=b_orig).to(device)

            elif method == "jointq_w3":
                # Baseline 1b: JointQ (2611.20384) with matched actorder=True
                if target_bits < 2.95:
                    frac_3bit = max(0.0, min(1.0, target_bits - 2.0))
                    m3 = int(round(frac_3bit * m))
                else:
                    m3 = m
                w_hat_full = torch.zeros_like(w_orig)
                if m3 > 0:
                    _, q3, s3, z3, H3 = quantize_gptq_layer(
                        w_orig[:m3], x_cal, bits=3, group_size=group_size, actorder=True, mse_search=True
                    )
                    wh3_jq, _, _ = refine_jointq_layer(w_orig[:m3], q3, s3, z3, H3, bits=3, group_size=group_size)
                    w_hat_full[:m3] = wh3_jq
                if m3 < m:
                    _, q2, s2, z2, H2 = quantize_gptq_layer(
                        w_orig[m3:], x_cal, bits=2, group_size=group_size, actorder=True, mse_search=True
                    )
                    wh2_jq, _, _ = refine_jointq_layer(w_orig[m3:], q2, s2, z2, H2, bits=2, group_size=group_size)
                    w_hat_full[m3:] = wh2_jq
                eff_b = (3.0 * m3 + 2.0 * (m - m3)) / float(m)
                new_mod = StaticQuantLinear(w_hat_full, nominal_bits=eff_b, bias=b_orig).to(device)

            elif method in ("wina_gptq_w4", "wina_rot_gptq_w4", "wina_rd_gptq_w4"):
                # External SOTA Baseline: WINA (ICLR 2026, arXiv:2505.19427) Weight-Informed Top-K + GPTQ* W4
                wh4, _, _, _, _ = quantize_gptq_layer(
                    w_orig, x_cal, bits=4, group_size=group_size, actorder=True, mse_search=True
                )
                col_norms = torch.norm(wh4.to(torch.float32), dim=0)
                kf = max(0.05, min(1.0, b_layer / 4.0))
                sc_b = float(wina_transform_info.get("wina_shortcut_fp16_bits_per_wt", 0.0))
                new_mod = WINASparseW4Linear(
                    wh4, col_norms=col_norms, keep_frac=kf, bias=b_orig, extra_shortcut_bits_per_wt=sc_b
                ).to(device)

            elif method == "gptq_w4":
                # Stage 6: plain GPTQ W4 g128 (act-order + MSE grid, no DRQ refinement)
                wh4, _, _, _, _ = quantize_gptq_layer(
                    w_orig, x_cal, bits=4, group_size=group_size, actorder=True, mse_search=True
                )
                new_mod = StaticQuantLinear(wh4, nominal_bits=4.0, bias=b_orig).to(device)

            elif method == "awq_w4":
                # Stage 6: AWQ-style W4 g128 (activation-aware scale search + clipping search)
                wh_awq = quantize_awq_layer(w_orig, x_cal, bits=4, group_size=group_size)
                new_mod = StaticQuantLinear(wh_awq, nominal_bits=4.0, bias=b_orig).to(device)

            elif method == "spax_rd_eq":
                # Stage 6 control: SpAx-style tiers + DynaSlice's equalization + DynaSlice's layer budgets
                w_f32, x_f32 = w_orig.to(torch.float32), x_cal.to(torch.float32)
                r_w = torch.sqrt(torch.clamp((w_f32 ** 2).mean(dim=0), min=1e-12))
                r_x = torch.sqrt(torch.clamp((x_f32 ** 2).mean(dim=1), min=1e-12))
                eq_d = torch.sqrt(r_x) / torch.clamp(torch.sqrt(r_w), min=1e-6)
                eq_d = torch.clamp(eq_d / torch.exp(torch.log(torch.clamp(eq_d, min=1e-6)).mean()), 0.25, 4.0)
                eq_d = eq_d.to(torch.float16).to(torch.float32)  # stored as FP16 inverse
                w_eq = w_f32 * eq_d.unsqueeze(0)
                x_eq_c = x_f32 / eq_d.unsqueeze(1)
                q4_fl, s4_fl, z4_fl = quantize_floor_mobislice_layer(
                    w_eq, x_eq_c, group_size=group_size, actorder=True, mse_search=True
                )
                x_raw = x_cal[:, : min(384, x_cal.shape[1])].t().to(torch.float32)  # [T, d]
                x_tune = x_raw / eq_d.unsqueeze(0)
                y_fp_t = F.linear(x_raw, w_f32)
                s_ex = s4_fl.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]
                z_ex = z4_fl.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]
                w_top_t = s_ex * (q4_fl.to(torch.float32) + 0.5 - z_ex)
                w_mid_t = s_ex * (4.0 * (q4_fl >> 2).to(torch.float32) + 2.0 - z_ex)
                rank_t = torch.argsort(torch.argsort(x_raw.abs(), dim=-1, descending=True), dim=-1)
                best_spax_mse, best_kt, best_km = float("inf"), 0.45, 0.35
                for act_f in (0.72, 0.80, 0.88, 0.96):
                    kt = max(0.05, min(act_f, (b_layer - 2.0 * act_f) / 2.0))
                    km = max(0.0, min(1.0 - kt, (b_layer - 4.0 * kt) / 2.0))
                    k_t = max(1, min(d, int(round(kt * d))))
                    k_m = max(0, min(d - k_t, int(round(km * d))))
                    mt = (rank_t < k_t).to(torch.float32)
                    mm = ((rank_t >= k_t) & (rank_t < k_t + k_m)).to(torch.float32)
                    y_hat_t = F.linear(x_tune * mt, w_top_t) + F.linear(x_tune * mm, w_mid_t)
                    mse_t = float(((y_fp_t - y_hat_t) ** 2).mean().item())
                    if mse_t < best_spax_mse:
                        best_spax_mse, best_kt, best_km = mse_t, kt, km
                del x_raw, x_tune, y_fp_t, s_ex, z_ex, w_top_t, w_mid_t, rank_t, w_eq, x_eq_c
                new_mod = SpAxEqLinear(
                    q4_fl, s4_fl, z4_fl, k_top_frac=best_kt, k_mid_frac=best_km,
                    inv_d=1.0 / eq_d, group_size=group_size, bias=b_orig,
                ).to(device)

            elif method == "teal_gptq_w4":
                wh4, _, _, _, _ = quantize_gptq_layer(
                    w_orig, x_cal, bits=4, group_size=group_size, actorder=True, mse_search=True
                )
                tau_teal = _solve_teal_tau(x_cal, target_bits)
                new_mod = TEALSparseW4Linear(wh4, tau=tau_teal, bias=b_orig).to(device)

            elif method == "spax_mobislice":
                # Baseline 3 (Audit B7 hardened): MSE-scale-searched floor-aligned MoBiSlice + calibration-tuned SpAx split
                q4_fl, s4_fl, z4_fl = quantize_floor_mobislice_layer(
                    w_orig, x_cal, group_size=group_size, actorder=True, mse_search=True
                )
                # Calibration-only tuning of active fraction over {0.72, 0.80, 0.88, 0.96} at exact target_bits
                x_tune = x_cal[:, : min(384, x_cal.shape[1])].t().to(torch.float16)  # [T, d]
                y_fp_t = F.linear(x_tune.to(torch.float32), w_orig.to(torch.float32))
                s_ex = s4_fl.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]
                z_ex = z4_fl.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]
                w_top_t = s_ex * (q4_fl.to(torch.float32) + 0.5 - z_ex)
                w_mid_t = s_ex * (4.0 * (q4_fl >> 2).to(torch.float32) + 2.0 - z_ex)
                _, idx_st = torch.sort(x_tune.abs(), dim=-1, descending=True)
                rank_t = torch.argsort(idx_st, dim=-1)
                best_spax_mse = float("inf")
                best_kt, best_km = 0.45, 0.35
                for act_f in (0.72, 0.80, 0.88, 0.96):
                    kt = max(0.05, min(act_f, (target_bits - 2.0 * act_f) / 2.0))
                    km = max(0.0, min(1.0 - kt, (target_bits - 4.0 * kt) / 2.0))
                    k_t = max(1, min(d, int(round(kt * d))))
                    k_m = max(0, min(d - k_t, int(round(km * d))))
                    mt = (rank_t < k_t).to(torch.float32)
                    mm = ((rank_t >= k_t) & (rank_t < k_t + k_m)).to(torch.float32)
                    y_hat_t = F.linear(x_tune.to(torch.float32) * mt, w_top_t) + F.linear(x_tune.to(torch.float32) * mm, w_mid_t)
                    mse_t = float(((y_fp_t - y_hat_t) ** 2).mean().item())
                    if mse_t < best_spax_mse:
                        best_spax_mse = mse_t
                        best_kt, best_km = kt, km
                del x_tune, y_fp_t, s_ex, z_ex, w_top_t, w_mid_t, idx_st, rank_t
                new_mod = SpAxMoBiSliceLinear(
                    q4_fl, s4_fl, z4_fl, k_top_frac=best_kt, k_mid_frac=best_km, group_size=group_size, bias=b_orig
                ).to(device)

            elif method == "custom_composite":
                # Strong 4th Custom Baseline (Audit B7 hardened): Sparsity-Aware Masked-Hessian GPTQ*+DRQ W4
                # + TEAL {0,4} + Scale-Invariant Streaming RD-Lagrangian (identical priors to DynaSlice!)
                tau_l = _solve_teal_tau(x_cal, b_layer)
                x_masked = x_cal * (x_cal.abs() >= tau_l).to(x_cal.dtype) if tau_l > 0.0 else x_cal
                _, q4, s4, z4, H4 = quantize_gptq_layer(
                    w_orig, x_masked, bits=4, group_size=group_size, actorder=True, mse_search=True
                )
                wh4_drq, _ = refine_drq_layer(w_orig, q4, s4, z4, H4, bits=4, group_size=group_size)
                new_mod = TEALSparseW4Linear(wh4_drq, tau=tau_l, bias=b_orig).to(device)

            elif method in ("hmapq_c1_234", "hmapq_c1_1234", "hmapq_c1_nogamma"):
                # Cluster 1: Hierarchical Nested Codebook + Empirical Convex-Hull Salience Rule (no C2, no C3)
                bp_mod, _, _, _ = quantize_hmapq_c1_layer(
                    w_orig,
                    x_cal,
                    target_bits=target_bits,
                    allowed_depths=allowed_depths,
                    group_size=group_size,
                    use_gamma=(method != "hmapq_c1_nogamma"),
                    bias=b_orig,
                )
                new_mod = bp_mod

            elif method in ("hmapq_c1_c2_diag_noskip", "hmapq_c1_c2_diag_noskip_1234"):
                # Cluster 1 + C2 ablation: Diagonal depth Hessian without cross-depth coupling & without skip folding
                bp_mod, _, _, _ = quantize_mapq_lifted_layer(
                    w_orig,
                    x_cal,
                    target_bits=target_bits,
                    allowed_depths=allowed_depths,
                    group_size=group_size,
                    use_gamma=True,
                    use_cross_depth=False,
                    use_skip_folding=False,
                    use_lifted_refit=False,
                    bias=b_orig,
                )
                new_mod = bp_mod

            elif method in ("hmapq_c1_c2_cross_noskip", "hmapq_c1_c2_cross_noskip_1234"):
                # Cluster 1 + C2 (cross-depth coupling ON, skip-bias folding OFF)
                bp_mod, _, _, _ = quantize_mapq_lifted_layer(
                    w_orig,
                    x_cal,
                    target_bits=target_bits,
                    allowed_depths=allowed_depths,
                    group_size=group_size,
                    use_gamma=True,
                    use_cross_depth=True,
                    use_skip_folding=False,
                    use_lifted_refit=False,
                    bias=b_orig,
                )
                new_mod = bp_mod

            elif method in ("hmapq_c1_c2_lifted", "hmapq_c1_c2_lifted_1234"):
                # Cluster 1 + Cluster 2: Fixed Block-Cholesky Lifted Cross-Depth Hessian + Regularized Skip-Bias Folding
                bp_mod, _, _, _ = quantize_mapq_lifted_layer(
                    w_orig,
                    x_cal,
                    target_bits=target_bits,
                    allowed_depths=allowed_depths,
                    group_size=group_size,
                    use_gamma=True,
                    use_cross_depth=True,
                    use_skip_folding=True,
                    use_lifted_refit=False,
                    bias=b_orig,
                )
                new_mod = bp_mod

            elif method in ("hmapq_full_c1_c2_c3", "hmapq_full_c1_c2_c3_1234"):
                # Full H-MAPQ (C1 + C2 + C3): + Global Cross-Layer Lagrangian Budgets (GQA protected) + Post-C2 Lifted Refit
                bp_mod, _, _, _ = quantize_mapq_lifted_layer(
                    w_orig,
                    x_cal,
                    target_bits=b_layer,
                    allowed_depths=allowed_depths,
                    group_size=group_size,
                    use_gamma=True,
                    use_cross_depth=True,
                    use_skip_folding=True,
                    use_lifted_refit=True,
                    bias=b_orig,
                )
                new_mod = bp_mod

            elif method in ("grinqh6", "grinqh6_matched"):
                new_mod = quantize_grinqh6_layer(
                    w_orig, x_cal, faithful=(method == "grinqh6"), group_size=group_size, bias=b_orig
                )

            elif method in ("grinqh6ap", "grinqh6ap_matched"):
                from baselines.grinqh_ap import make_grinqh_ap_layer
                new_mod = make_grinqh_ap_layer(
                    ap_books.pop(full_name), w_orig, x_cal, faithful=(method == "grinqh6ap"),
                    group_size=group_size, bias=b_orig,
                )

            elif is_dynaslice:
                ds_mod, ds_st = quantize_dynaslice6_layer(
                    w_orig,
                    x_cal,
                    target_bits=b_layer,
                    allowed_depths=allowed_depths,
                    group_size=group_size,
                    heavy_tail_frac=heavy_tail_frac,
                    eq_alpha=eq_alpha,
                    use_lut_refit=use_lut_refit,
                    bias=b_orig,
                )
                ds_st["layer"] = full_name
                dynaslice_stats_list.append(ds_st)
                if run_unbiased_probe and len(probe_cap[k_name]) > 0:
                    x_ho = torch.cat(probe_cap[k_name], dim=0)[:512].t().contiguous()
                    cg_ho = measure_unbiased_heldout_coding_gain(
                        w_orig=w_orig, x_cal=x_cal, x_ho=x_ho, ds_layer=ds_mod, group_size=group_size
                    )
                    cg_ho["layer"] = full_name
                    unbiased_cg_records.append(cg_ho)
                    del x_ho
                new_mod = ds_mod

            else:
                raise ValueError(f"Unknown quantization method: {method}")

            set_submodule(block, k_name, new_mod)
            del x_cal

        # Propagate quantized block outputs to next block in O(1) block forward passes
        if use_fast_block_prop and b_idx + 1 < n_blocks:
            for s_i in range(n_cal_use):
                out_b = block(block_inps[s_i], **block_kwargs_list[s_i])
                block_inps[s_i] = (out_b[0] if isinstance(out_b, tuple) else out_b).detach()
            if run_unbiased_probe:
                for p_i in range(len(probe_inps)):
                    out_p = block(probe_inps[p_i], **probe_kwargs_list[p_i])
                    probe_inps[p_i] = (out_p[0] if isinstance(out_p, tuple) else out_p).detach()

        del captured, probe_cap
        if progress_cb is not None:
            progress_cb(b_idx + 1, n_blocks, method)

    del block_inps, block_kwargs_list, probe_inps, probe_kwargs_list
    grinqh_info: Dict[str, Any] = {}
    if method in ("grinqh6", "grinqh6_matched", "grinqh6ap", "grinqh6ap_matched"):
        grinqh_info = select_grinqh_distribution(model, calib_seqs, target_bits, device, group_size=group_size)
        print(f"[grinqh] method={method} target={target_bits} {grinqh_info}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res_info: Dict[str, Any] = {
        "calibration_time_s": round(time.time() - t0, 2),
        "target_bits": target_bits,
        "n_blocks": n_blocks,
    }
    res_info.update(grinqh_info)
    if lagrangian_budgets:
        res_info["layer_budgets"] = {k: round(float(v), 3) for k, v in lagrangian_budgets.items()}
    if dynaslice_stats_list:
        keys = (
            "coding_gain_G",
            "top5_energy_share",
            "w4_top5_tail_share",
            "heavy_tail_actual_frac",
            "frac_k6_calib",
            "lut_refit_mse_gain_pct",
            "emp_dyn_gain_db",
        )
        res_info["dynaslice_telemetry"] = {
            k: round(sum(s[k] for s in dynaslice_stats_list) / float(len(dynaslice_stats_list)), 4) for k in keys
        }
        res_info["layer_theory_records"] = [
            {
                "layer": s["layer"],
                "G": s["coding_gain_G"],
                "top5": s["top5_energy_share"],
                "emp_db": s["emp_dyn_gain_db"],
                "b": s["calib_ach_bits"],
                "refit_pct": s["lut_refit_mse_gain_pct"],
            }
            for s in dynaslice_stats_list
        ]
    if unbiased_cg_records:
        res_info["unbiased_layer_coding_gain"] = unbiased_cg_records
    return res_info


def _read_and_reset_bit_meters(model: nn.Module, group_size: int) -> Tuple[float, float, float, float, int]:
    """Audit B2 & B3 fix: exact buffer-level stored/metadata accounting + per-task realized read-bit metering.

    Returns `(eff_bits, raw_bits, stored_bits, meta_bits, total_quant_params)` and resets all meters to 0.
    """
    weighted_raw_num = 0.0
    weighted_meta_num = 0.0
    weighted_stored_num = 0.0
    total_quant_params = 0

    for mod in model.modules():
        if hasattr(mod, "total_tokens_metered") and mod.total_tokens_metered > 0:
            n_p = int(mod.in_features * mod.out_features)
            b_layer = mod.total_weight_bits_read / float(mod.total_tokens_metered)
            weighted_raw_num += n_p * b_layer
            if type(mod).__name__ == "GrinqhAPLinear":
                # 2/4/6-bit planes + one fp16 LUT per row per depth (all three read) + 3 FP32 thresholds (+ int16 perm if matched)
                meta_b = mod.lut_bits_per_wt + 96.0 / float(n_p)
                if mod.n_heavy_ch < mod.in_features:
                    meta_b += 16.0 / float(mod.out_features)
                stored_b = mod.avg_stored_plane_bits + meta_b
            elif isinstance(mod, DynaSlice6Linear) and getattr(mod, "_grinqh", False):
                # GRINQH: FP16 scale per (row, 128-group) + 3 FP32 thresholds; matched also needs the int16 perm
                meta_b = 16.0 / float(group_size) + 96.0 / float(n_p)
                if mod.n_heavy_ch < mod.in_features:
                    meta_b += 16.0 / float(mod.out_features)
                stored_b = mod.avg_stored_plane_bits + meta_b
            elif isinstance(mod, DynaSlice6Linear):
                stored_b, meta_b = mod.exact_bit_accounting()
            elif isinstance(mod, BitPlanePackedLinear):
                meta_b = (16.0 / float(group_size)) + (16.0 / float(mod.out_features)) + (480.0 / float(n_p))
                stored_b = 4.0 + meta_b
            elif isinstance(mod, SpAxMoBiSliceLinear):
                # 4-bit weights + FP16 scale + continuous FP16 zero-point (exact MoBiSlice format)
                meta_b = 32.0 / float(group_size)
                if isinstance(mod, SpAxEqLinear):
                    meta_b += 16.0 / float(mod.out_features)  # FP16 inv_d per input channel
                stored_b = 4.0 + meta_b
            elif isinstance(mod, WINASparseW4Linear):
                # 4-bit weights + FP16 scale + 4-bit zp + FP16 col_norms (+ optional FP16 shortcut_Q overhead)
                meta_b = (20.0 / float(group_size)) + (16.0 / float(mod.out_features)) + mod.extra_shortcut_bits_per_wt
                stored_b = 4.0 + meta_b
            elif isinstance(mod, TEALSparseW4Linear):
                # 4-bit weights + FP16 scale + 4-bit integer zero-point + 1 FP32 tau scalar
                meta_b = (20.0 / float(group_size)) + (32.0 / float(n_p))
                stored_b = 4.0 + meta_b
            elif isinstance(mod, StaticQuantLinear) and getattr(mod, "meta_bits", None) is not None:
                # Any-Precision LLM layers carry their exact per-weight LUT metadata and storage
                meta_b, stored_b = float(mod.meta_bits), float(mod.stored_bits)
            elif isinstance(mod, StaticQuantLinear):
                z_b = 4.0 if mod.nominal_bits > 3.1 else (3.0 if mod.nominal_bits > 2.1 else 2.0)
                meta_b = (16.0 + z_b) / float(group_size)
                stored_b = float(mod.nominal_bits) + meta_b
            else:
                meta_b = 16.0 / float(group_size)
                stored_b = b_layer + meta_b
            weighted_meta_num += n_p * meta_b
            weighted_stored_num += n_p * stored_b
            total_quant_params += n_p
            mod.total_tokens_metered = 0
            mod.total_weight_bits_read = 0.0

    if total_quant_params > 0:
        raw_b = weighted_raw_num / float(total_quant_params)
        meta_b = weighted_meta_num / float(total_quant_params)
        eff_b = raw_b + meta_b
        stored_b = weighted_stored_num / float(total_quant_params)
    else:
        raw_b = eff_b = stored_b = 16.0
        meta_b = 0.0
    return eff_b, raw_b, stored_b, meta_b, total_quant_params


@torch.no_grad()
def evaluate_model_suite(
    model: nn.Module,
    tokenizer: Any,
    datasets_bundle: Dict[str, Any],
    fp16_ref_logits: Optional[torch.Tensor],
    device: torch.device,
    group_size: int = 128,
) -> Dict[str, Any]:
    """Evaluate a quantized or FP16 model with per-task bit metering, per-token KL, and lm-eval scoring."""
    model.eval()
    eval_split = datasets_bundle.get("eval_split", "val")

    for mod in model.modules():
        if hasattr(mod, "total_tokens_metered"):
            mod.total_tokens_metered = 0
            mod.total_weight_bits_read = 0.0
        if isinstance(mod, DynaSlice6Linear) or type(mod).__name__ == "GrinqhAPLinear":
            mod.enable_eval_cache(True)

    # 1. WikiText-2 Perplexity
    wt2_seqs = datasets_bundle["wt2_val_seqs"].to(device)
    n_wt2 = wt2_seqs.shape[0]
    nll_sum = 0.0
    n_tokens_wt2 = 0
    wt2_seq_nll: List[float] = []
    ood_seq_nll: List[float] = []
    kl_seq: List[float] = []
    for i in range(n_wt2):
        inp = wt2_seqs[i : i + 1]
        logits = model(inp, use_cache=False).logits[:, :-1, :].to(torch.float32)
        targets = inp[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += float(loss.item())
        n_tokens_wt2 += int(targets.numel())
        wt2_seq_nll.append(round(float(loss.item()) / float(targets.numel()), 6))
    wt2_ppl = math.exp(min(20.0, nll_sum / float(max(n_tokens_wt2, 1))))
    eff_wt2, raw_wt2, stored_bits, meta_bits, total_quant_params = _read_and_reset_bit_meters(model, group_size)

    # 1b. Exact Per-Token KL Divergence vs FP16 reference (`kl_nats_per_tok`)
    kl_tok_sum = 0.0
    kl_tok_count = 0
    kl_seqs = datasets_bundle.get("kl_seqs", wt2_seqs[:8]).to(device)
    if fp16_ref_logits is not None:
        n_kl = min(kl_seqs.shape[0], fp16_ref_logits.shape[0])
        for i in range(n_kl):
            inp = kl_seqs[i : i + 1]
            logits = model(inp, use_cache=False).logits[:, :-1, :].to(torch.float32)
            ref_l = fp16_ref_logits[i : i + 1].to(device=device, dtype=torch.float32)
            seq_k = min(logits.shape[1], ref_l.shape[1])
            log_p = F.log_softmax(ref_l[:, :seq_k, :], dim=-1)
            log_q = F.log_softmax(logits[:, :seq_k, :], dim=-1)
            kl_sum_i = F.kl_div(log_q, log_p, log_target=True, reduction="sum")
            kl_tok_sum += float(kl_sum_i.item())
            kl_tok_count += int(seq_k)
            kl_seq.append(round(float(kl_sum_i.item()) / float(seq_k), 6))
        _ = _read_and_reset_bit_meters(model, group_size)
    kl_nats_per_tok = kl_tok_sum / float(max(kl_tok_count, 1)) if kl_tok_count > 0 else 0.0

    # 2. Out-of-Domain Perplexity (C4 validation in Stage 5 test mode)
    ood_seqs = datasets_bundle["ood_val_seqs"].to(device)
    ood_nll = 0.0
    ood_toks = 0
    for i in range(ood_seqs.shape[0]):
        inp = ood_seqs[i : i + 1]
        logits = model(inp, use_cache=False).logits[:, :-1, :].to(torch.float32)
        targets = inp[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        ood_nll += float(loss.item())
        ood_toks += int(targets.numel())
        ood_seq_nll.append(round(float(loss.item()) / float(targets.numel()), 6))
    ood_ppl = math.exp(min(20.0, ood_nll / float(max(ood_toks, 1))))
    eff_ood, raw_ood, _, _, _ = _read_and_reset_bit_meters(model, group_size)

    # 3. Multiple-Choice Evaluation (supports acc_norm, lm-eval suffix_sum, and single_token 5-shot MMLU!)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def score_mc_items(
        items: List[Dict[str, Any]], batch_size: int = 8
    ) -> Tuple[float, Dict[str, float], str, Dict[str, str]]:
        scores_by_item: Dict[int, Dict[int, float]] = {}

        # Separate fast single-token items (e.g. 5-shot MMLU) from multi-token continuation items
        single_tok_tasks: List[Tuple[int, List[int], List[int]]] = []
        multi_tok_tasks: List[Tuple[int, int, List[int], int, List[int], float]] = []

        for item_idx, item in enumerate(items):
            mode = item.get("score_mode", "tok_mean")
            if mode == "single_token":
                p_ids = tokenizer(item["prompt"], add_special_tokens=False).input_ids
                if len(p_ids) == 0:
                    continue
                single_tok_tasks.append((item_idx, p_ids, list(item["choice_token_ids"])))
            elif mode == "suffix_sum":
                for c_idx, (pref_txt, suff_txt) in enumerate(item["choice_pairs"]):
                    p_ids = tokenizer(pref_txt, add_special_tokens=False).input_ids
                    c_ids = tokenizer(suff_txt, add_special_tokens=False).input_ids
                    if len(p_ids) == 0 or len(c_ids) == 0:
                        continue
                    multi_tok_tasks.append((item_idx, c_idx, p_ids + c_ids, len(p_ids), c_ids, 1.0))
            else:
                p_ids = tokenizer(item["prompt"], add_special_tokens=False).input_ids
                if len(p_ids) == 0:
                    continue
                for c_idx, ch_text in enumerate(item["choices"]):
                    c_ids = tokenizer(ch_text, add_special_tokens=False).input_ids
                    if len(c_ids) == 0:
                        continue
                    if mode == "acc_norm":
                        denom = float(max(len(ch_text.encode("utf-8")), 1))
                    else:
                        denom = float(len(c_ids))
                    multi_tok_tasks.append((item_idx, c_idx, p_ids + c_ids, len(p_ids), c_ids, denom))

        # Run single-token items (1 forward pass per item, sorted by length!)
        if single_tok_tasks:
            single_tok_tasks.sort(key=lambda t: len(t[1]))
            st_bs = min(batch_size, 4)
            for b0 in range(0, len(single_tok_tasks), st_bs):
                batch = single_tok_tasks[b0 : b0 + st_bs]
                max_len = max(len(t[1]) for t in batch)
                inp_t = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
                attn_m = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
                for r_i, (_, p_ids, _) in enumerate(batch):
                    L = len(p_ids)
                    inp_t[r_i, :L] = torch.tensor(p_ids, dtype=torch.long, device=device)
                    attn_m[r_i, :L] = 1
                logits_b = model(inp_t, attention_mask=attn_m, use_cache=False).logits  # fp32 per row below: same numbers, no full fp32 copy (T4 OOM)
                for r_i, (item_idx, p_ids, c_tok_ids) in enumerate(batch):
                    last_lp = F.log_softmax(logits_b[r_i, len(p_ids) - 1, :].to(torch.float32), dim=-1)
                    sc_map = {c_i: float(last_lp[tid].item()) for c_i, tid in enumerate(c_tok_ids)}
                    scores_by_item[item_idx] = sc_map

        # Run multi-token continuation items (sorted by length -> minimal padding!)
        if multi_tok_tasks:
            multi_tok_tasks.sort(key=lambda t: len(t[2]))
            for b0 in range(0, len(multi_tok_tasks), batch_size):
                batch = multi_tok_tasks[b0 : b0 + batch_size]
                max_len = max(len(t[2]) for t in batch)
                inp_t = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
                attn_m = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
                for r_i, (_, _, full_ids, _, _, _) in enumerate(batch):
                    L = len(full_ids)
                    inp_t[r_i, :L] = torch.tensor(full_ids, dtype=torch.long, device=device)
                    attn_m[r_i, :L] = 1
                logits_b = model(inp_t, attention_mask=attn_m, use_cache=False).logits  # fp32 per row below: same numbers, no full fp32 copy (T4 OOM)
                for r_i, (item_idx, c_idx, full_ids, p_len, ch_ids, denom) in enumerate(batch):
                    L = len(full_ids)
                    sl = logits_b[r_i, p_len - 1 : L - 1, :].to(torch.float32)
                    log_probs = F.log_softmax(sl, dim=-1)
                    tgt = torch.tensor(ch_ids, dtype=torch.long, device=device)
                    sum_lp = float(log_probs.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum().item())
                    scores_by_item.setdefault(item_idx, {})[c_idx] = sum_lp / denom

        correct = 0
        total = 0
        hits_all: List[str] = []
        by_task: Dict[str, List[int]] = {}
        for item_idx, item in enumerate(items):
            ch_scores = scores_by_item.get(item_idx, {})
            best_idx = max(ch_scores.keys(), key=lambda c: ch_scores[c]) if ch_scores else 0
            hit = int(best_idx == item["gold"])
            correct += hit
            total += 1
            hits_all.append("1" if hit else "0")
            by_task.setdefault(item["task"], []).append(hit)

        overall = 100.0 * correct / float(max(total, 1))
        task_means = {k: round(100.0 * sum(v) / float(len(v)), 2) for k, v in by_task.items()}
        task_hits = {k: "".join("1" if h else "0" for h in v) for k, v in by_task.items()}
        return round(overall, 2), task_means, "".join(hits_all), task_hits

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        tot_vram = torch.cuda.get_device_properties(device).total_memory
        mc_bs = 8 if tot_vram >= 22 * (1024 ** 3) else (4 if tot_vram >= 18 * (1024 ** 3) else 2)
    else:
        mc_bs = 4

    zeroshot_acc, task_breakdown, zs_hits, zs_task_hits = score_mc_items(datasets_bundle["zeroshot_items"], batch_size=mc_bs)
    eff_zs, raw_zs, _, _, _ = _read_and_reset_bit_meters(model, group_size)

    shift_acc, _, shift_hits, _ = score_mc_items(datasets_bundle["shift_items"], batch_size=mc_bs)
    eff_shift, raw_shift, _, _, _ = _read_and_reset_bit_meters(model, group_size)

    for mod in model.modules():
        if isinstance(mod, DynaSlice6Linear) or type(mod).__name__ == "GrinqhAPLinear":
            mod.clear_eval_cache()

    eff_bits = eff_wt2
    raw_weight_bits = raw_wt2
    embed_params = sum(p.numel() for p in model.parameters())
    dram_bytes_per_tok = (total_quant_params * (eff_bits / 8.0)) + (embed_params * 2.0)
    dram_mb_per_tok = dram_bytes_per_tok / (1024.0 * 1024.0)
    stored_mb = ((total_quant_params * (stored_bits / 8.0)) + (embed_params * 2.0)) / (1024.0 * 1024.0)

    # Analytical roofline estimate (clearly distinct from real physical Jetson measurements!)
    orin_eff_bw_15w_gbps = 68.0 * 0.62
    orin_eff_bw_super_gbps = 102.0 * 0.62
    orin_tok_s_15w = orin_eff_bw_15w_gbps / max(dram_bytes_per_tok / 1e9, 1e-4)
    orin_tok_s_super = orin_eff_bw_super_gbps / max(dram_bytes_per_tok / 1e9, 1e-4)
    orin_joules_per_tok_15w = 15.0 / max(orin_tok_s_15w, 1e-3)

    # In Stage 5 test mode, report primary mean zero-shot & 5-shot MMLU; keep combined_acc = unweighted 0.5/0.5 or 0.65/0.35
    comb_acc = round(0.5 * zeroshot_acc + 0.5 * shift_acc, 2) if eval_split == "test" else round(0.65 * zeroshot_acc + 0.35 * shift_acc, 2)

    return {
        "eval_split": eval_split,
        "wt2_val_ppl": round(wt2_ppl, 4),
        "ood_val_ppl": round(ood_ppl, 4),
        "kl_div_fp16": round(kl_nats_per_tok, 6),
        "kl_nats_per_tok": round(kl_nats_per_tok, 6),
        "zeroshot_val_acc": round(zeroshot_acc, 2),
        "shift_val_acc": round(shift_acc, 2),
        "combined_acc": comb_acc,
        "eff_bits": round(eff_bits, 3),
        "raw_weight_bits": round(raw_weight_bits, 3),
        "meta_bits": round(meta_bits, 4),
        "stored_bits": round(stored_bits, 3),
        "task_bits": {
            "wt2": {"raw": round(raw_wt2, 3), "eff": round(eff_wt2, 3)},
            "ood": {"raw": round(raw_ood, 3), "eff": round(eff_ood, 3)},
            "zs": {"raw": round(raw_zs, 3), "eff": round(eff_zs, 3)},
            "shift": {"raw": round(raw_shift, 3), "eff": round(eff_shift, 3)},
        },
        "dram_mb_per_tok": round(dram_mb_per_tok, 2),
        "stored_mb": round(stored_mb, 2),
        "gemv_layer_ms": 0.0,
        "orin_nano_15w_tok_s": round(orin_tok_s_15w, 2),
        "orin_nano_super_tok_s": round(orin_tok_s_super, 2),
        "orin_nano_j_per_tok": round(orin_joules_per_tok_15w, 4),
        "task_breakdown": task_breakdown,
        "zs_hits": zs_hits,
        "shift_hits": shift_hits,
        "zs_task_hits": zs_task_hits,
        "wt2_seq_nll": wt2_seq_nll,
        "ood_seq_nll": ood_seq_nll,
        "kl_seq": kl_seq,
    }
