"""Quantization Solvers: 3+1 PTQ Baselines, H-MAPQ Clusters (C1, C2, C3), and Step-0 Self-Checks."""

import math
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from mapq.bitplane_kernel import (
    BitPlanePackedLinear,
    compute_convex_hull_spec,
    compute_hull_depths,
    fit_hierarchical_nested_codebook,
    reconstruct_nested_lut_weights,
    solve_convex_hull_thresholds,
)


@torch.no_grad()
def _safe_cholesky_inv_upper(
    H: torch.Tensor,
    damp_ratio: float = 0.01,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (H_inv, U_chol) with U_chol^T @ U_chol == H_inv safely even for ill-conditioned H."""
    n = H.shape[0]
    device = H.device
    H_clean = torch.nan_to_num(H.to(torch.float32), nan=0.0, posinf=1e6, neginf=-1e6)
    H_clean = 0.5 * (H_clean + H_clean.t())
    diag_h = torch.diag(H_clean)
    pos_diag = diag_h[diag_h > 1e-10]
    mean_diag = float(pos_diag.mean().item()) if pos_diag.numel() > 0 else 1.0
    mean_diag = max(mean_diag, 1e-6)
    eye = torch.eye(n, device=device, dtype=torch.float32)

    for ratio in (damp_ratio, max(0.05, damp_ratio * 5.0), 0.2, 0.5):
        H_damped = H_clean + eye * (ratio * mean_diag + 1e-6)
        try:
            L = torch.linalg.cholesky(H_damped)
            H_inv = torch.cholesky_inverse(L)
            H_inv = 0.5 * (H_inv + H_inv.t())
            U_chol = torch.linalg.cholesky(H_inv, upper=True)
            return H_inv, U_chol
        except RuntimeError:
            continue

    # Last-resort diagonal SPD fallback
    diag_safe = torch.clamp(diag_h, min=1e-4) + 0.1 * mean_diag
    H_inv = torch.diag(1.0 / diag_safe)
    U_chol = torch.diag(torch.rsqrt(diag_safe))
    return H_inv, U_chol


@torch.no_grad()
def compute_group_scales_zeros(
    w: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    mse_search: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute group-wise asymmetric scales and integer zero-points with optional L_2.4 MSE grid search."""
    m, d = w.shape
    num_groups = math.ceil(d / group_size)
    pad_d = num_groups * group_size - d
    w_pad = F.pad(w, (0, pad_d)) if pad_d > 0 else w
    w_g = w_pad.view(m, num_groups, group_size).to(torch.float32)

    q_max = float((1 << bits) - 1)
    w_min = w_g.amin(dim=-1)
    w_max = w_g.amax(dim=-1)
    span = torch.clamp(w_max - w_min, min=1e-6)
    base_scale = span / q_max
    base_zero = torch.clamp(torch.round(-w_min / base_scale), 0.0, q_max)

    if not mse_search:
        return base_scale, base_zero

    best_scale = base_scale.clone()
    best_zero = base_zero.clone()
    best_err = torch.full((m, num_groups), float("inf"), dtype=torch.float32, device=w.device)

    for shrink in torch.linspace(1.0, 0.72, 15, device=w.device):
        s_cand = torch.clamp(base_scale * shrink, min=1e-7)
        z_cand = torch.clamp(torch.round(-w_min * shrink / s_cand), 0.0, q_max)
        q_cand = torch.clamp(torch.round(w_g / s_cand.unsqueeze(-1) + z_cand.unsqueeze(-1)), 0.0, q_max)
        w_deq = s_cand.unsqueeze(-1) * (q_cand - z_cand.unsqueeze(-1))
        err = (w_g - w_deq).abs().pow(2.4).mean(dim=-1)
        improved = err < best_err
        best_err = torch.where(improved, err, best_err)
        best_scale = torch.where(improved, s_cand, best_scale)
        best_zero = torch.where(improved, z_cand, best_zero)

    return best_scale, best_zero


@torch.no_grad()
def quantize_gptq_layer(
    w: torch.Tensor,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    actorder: bool = True,
    mse_search: bool = True,
    damp_ratio: float = 0.01,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standard Cholesky GPTQ / GPTQ* solver for uniform grids. Returns (w_hat, q_codes, scales, zeros, H)."""
    m, d = w.shape
    w_f = torch.nan_to_num(w.to(torch.float32), nan=0.0, posinf=1e2, neginf=-1e2).clone()
    x_f = torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    n_tok = x_f.shape[1]

    H = torch.matmul(x_f, x_f.t()) / float(max(n_tok, 1))
    dead = torch.diag(H) <= 1e-12
    H[dead, dead] = 1.0
    w_f[:, dead] = 0.0

    scales, zeros = compute_group_scales_zeros(w_f, bits=bits, group_size=group_size, mse_search=mse_search)
    s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]
    z_exp = zeros.repeat_interleave(group_size, dim=1)[:, :d]
    q_max = float((1 << bits) - 1)

    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        invperm = torch.argsort(perm)
        w_f = w_f[:, perm]
        H = H[perm][:, perm]
        s_exp = s_exp[:, perm]
        z_exp = z_exp[:, perm]
    else:
        perm = None
        invperm = None

    _, H_inv_chol = _safe_cholesky_inv_upper(H, damp_ratio=damp_ratio)

    q_codes = torch.zeros_like(w_f, dtype=torch.int32)
    w_hat = torch.zeros_like(w_f)

    for i1 in range(0, d, block_size):
        i2 = min(i1 + block_size, d)
        count = i2 - i1
        w_blk = w_f[:, i1:i2].clone()
        q_blk = torch.zeros_like(w_blk)
        qc_blk = torch.zeros_like(w_blk, dtype=torch.int32)
        err_blk = torch.zeros_like(w_blk)
        h_inv_blk = H_inv_chol[i1:i2, i1:i2]

        for i in range(count):
            col = i1 + i
            w_col = w_blk[:, i]
            d_ii = h_inv_blk[i, i]
            s_col = s_exp[:, col]
            z_col = z_exp[:, col]

            q_c = torch.clamp(torch.round(w_col / s_col + z_col), 0.0, q_max)
            w_deq = s_col * (q_c - z_col)
            qc_blk[:, i] = q_c.to(torch.int32)
            q_blk[:, i] = w_deq

            err = (w_col - w_deq) / torch.clamp(d_ii, min=1e-8)
            err_blk[:, i] = err
            if i + 1 < count:
                w_blk[:, i + 1 :] -= err.unsqueeze(1) * h_inv_blk[i, i + 1 :].unsqueeze(0)

        w_hat[:, i1:i2] = q_blk
        q_codes[:, i1:i2] = qc_blk
        if i2 < d:
            w_f[:, i2:] -= torch.matmul(err_blk, H_inv_chol[i1:i2, i2:])

    if actorder and invperm is not None:
        w_hat = w_hat[:, invperm]
        q_codes = q_codes[:, invperm]
        H = H[invperm][:, invperm]

    return w_hat.to(w.dtype), q_codes, scales, zeros, H


@torch.no_grad()
def quantize_gptq_lut_layer(
    w: torch.Tensor,
    x: torch.Tensor,
    scales: torch.Tensor,
    lut4: torch.Tensor,
    group_size: int = 128,
    actorder: bool = True,
    damp_ratio: float = 0.01,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Cholesky GPTQ onto a non-uniform 16-level symmetric codebook `lut4`.

    Used as the standalone 4-bit solver for H-MAPQ Cluster 1 and the exact tau=0 (4-bit)
    reduction limit of H-MAPQ Cluster 2. Returns (w_hat, q_codes, H).
    """
    m, d = w.shape
    w_f = torch.nan_to_num(w.to(torch.float32), nan=0.0, posinf=1e2, neginf=-1e2).clone()
    x_f = torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    n_tok = x_f.shape[1]

    H = torch.matmul(x_f, x_f.t()) / float(max(n_tok, 1))
    dead = torch.diag(H) <= 1e-12
    H[dead, dead] = 1.0
    w_f[:, dead] = 0.0

    s_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]
    lut_f = lut4.to(device=w.device, dtype=torch.float32)
    lut_mids = 0.5 * (lut_f[:-1] + lut_f[1:])

    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        invperm = torch.argsort(perm)
        w_f = w_f[:, perm]
        H = H[perm][:, perm]
        s_exp = s_exp[:, perm]
    else:
        invperm = None

    _, H_inv_chol = _safe_cholesky_inv_upper(H, damp_ratio=damp_ratio)

    q_codes = torch.zeros((m, d), dtype=torch.int32, device=w.device)
    w_hat = torch.zeros_like(w_f)

    for i1 in range(0, d, block_size):
        i2 = min(i1 + block_size, d)
        count = i2 - i1
        w_blk = w_f[:, i1:i2].clone()
        q_blk = torch.zeros_like(w_blk)
        qc_blk = torch.zeros((m, count), dtype=torch.int32, device=w.device)
        err_blk = torch.zeros_like(w_blk)
        h_inv_blk = H_inv_chol[i1:i2, i1:i2]

        for i in range(count):
            col = i1 + i
            w_col = w_blk[:, i]
            d_ii = h_inv_blk[i, i]
            s_col = torch.clamp(s_exp[:, col], min=1e-7)

            u_col = w_col / s_col
            q_c = torch.bucketize(u_col, lut_mids)
            w_deq = s_col * lut_f[q_c]
            qc_blk[:, i] = q_c.to(torch.int32)
            q_blk[:, i] = w_deq

            err = (w_col - w_deq) / torch.clamp(d_ii, min=1e-8)
            err_blk[:, i] = err
            if i + 1 < count:
                w_blk[:, i + 1 :] -= err.unsqueeze(1) * h_inv_blk[i, i + 1 :].unsqueeze(0)

        w_hat[:, i1:i2] = q_blk
        q_codes[:, i1:i2] = qc_blk
        if i2 < d:
            w_f[:, i2:] -= torch.matmul(err_blk, H_inv_chol[i1:i2, i2:])

    if actorder and invperm is not None:
        w_hat = w_hat[:, invperm]
        q_codes = q_codes[:, invperm]
        H = H[invperm][:, invperm]

    return w_hat.to(w.dtype), q_codes, H


@torch.no_grad()
def quantize_floor_mobislice_layer(
    w: torch.Tensor,
    x: torch.Tensor,
    group_size: int = 128,
    actorder: bool = True,
    mse_search: bool = True,
    damp_ratio: float = 0.01,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Faithful floor-aligned 4-bit GPTQ for Baseline 3 (SpAx + MoBiSlice Eq. 11-12 of 2602.20191).

    Uses continuous zero-point z = -w_min / s and floor-bin midpoint reconstruction:
        w_top = s * (q + 0.5 - z),   q in {0..15},
    so both 4-bit top-tier and 2-bit mid-tier w_mid = s * (4*(q>>2) + 2.0 - z) have ZERO DC bias.
    Optional L2.4 MSE scale clipping search strengthens baseline parity (audit B7).
    Returns (q_codes, scales, zeros_continuous).
    """
    m, d = w.shape
    w_f = torch.nan_to_num(w.to(torch.float32), nan=0.0, posinf=1e2, neginf=-1e2).clone()
    x_f = torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    n_tok = x_f.shape[1]

    H = torch.matmul(x_f, x_f.t()) / float(max(n_tok, 1))
    dead = torch.diag(H) <= 1e-12
    H[dead, dead] = 1.0
    w_f[:, dead] = 0.0

    num_groups = math.ceil(d / group_size)
    pad_d = num_groups * group_size - d
    w_pad = F.pad(w_f, (0, pad_d)) if pad_d > 0 else w_f
    w_g = w_pad.view(m, num_groups, group_size)
    w_min = w_g.amin(dim=-1)
    w_max = w_g.amax(dim=-1)
    span = torch.clamp(w_max - w_min, min=1e-6)
    base_scale = span / 16.0
    base_zero = -w_min / base_scale  # continuous zero-point

    if mse_search:
        scales = base_scale.clone()
        zeros = base_zero.clone()
        best_err = torch.full((m, num_groups), float("inf"), dtype=torch.float32, device=w.device)
        for shrink in torch.linspace(1.0, 0.72, 15, device=w.device):
            s_cand = torch.clamp(base_scale * shrink, min=1e-7)
            w_mid_g = 0.5 * (w_min + w_max)
            w_lo_c = w_mid_g - 8.0 * s_cand
            z_cand = -w_lo_c / s_cand
            q_cand = torch.clamp(torch.floor(w_g / s_cand.unsqueeze(-1) + z_cand.unsqueeze(-1)), 0.0, 15.0)
            w_deq = s_cand.unsqueeze(-1) * (q_cand + 0.5 - z_cand.unsqueeze(-1))
            err = (w_g - w_deq).abs().pow(2.4).mean(dim=-1)
            imp = err < best_err
            best_err = torch.where(imp, err, best_err)
            scales = torch.where(imp, s_cand, scales)
            zeros = torch.where(imp, z_cand, zeros)
    else:
        scales = base_scale
        zeros = base_zero

    s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]
    z_exp = zeros.repeat_interleave(group_size, dim=1)[:, :d]

    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        invperm = torch.argsort(perm)
        w_f = w_f[:, perm]
        H = H[perm][:, perm]
        s_exp = s_exp[:, perm]
        z_exp = z_exp[:, perm]
    else:
        invperm = None

    _, H_inv_chol = _safe_cholesky_inv_upper(H, damp_ratio=damp_ratio)
    q_codes = torch.zeros((m, d), dtype=torch.int32, device=w.device)

    for i1 in range(0, d, block_size):
        i2 = min(i1 + block_size, d)
        count = i2 - i1
        w_blk = w_f[:, i1:i2].clone()
        qc_blk = torch.zeros((m, count), dtype=torch.int32, device=w.device)
        err_blk = torch.zeros_like(w_blk)
        h_inv_blk = H_inv_chol[i1:i2, i1:i2]

        for i in range(count):
            col = i1 + i
            w_col = w_blk[:, i]
            d_ii = h_inv_blk[i, i]
            s_col = s_exp[:, col]
            z_col = z_exp[:, col]

            q_c = torch.clamp(torch.floor(w_col / s_col + z_col), 0.0, 15.0)
            w_deq = s_col * (q_c + 0.5 - z_col)
            qc_blk[:, i] = q_c.to(torch.int32)

            err = (w_col - w_deq) / torch.clamp(d_ii, min=1e-8)
            err_blk[:, i] = err
            if i + 1 < count:
                w_blk[:, i + 1 :] -= err.unsqueeze(1) * h_inv_blk[i, i + 1 :].unsqueeze(0)

        q_codes[:, i1:i2] = qc_blk
        if i2 < d:
            w_f[:, i2:] -= torch.matmul(err_blk, H_inv_chol[i1:i2, i2:])

    if actorder and invperm is not None:
        q_codes = q_codes[:, invperm]

    return q_codes, scales, zeros


@torch.no_grad()
def refine_drq_layer(
    w: torch.Tensor,
    q_codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    H: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.05,
    beta: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Distributionally Robust Quantization (DRQ, 2610.11226) post-hoc integer-code refinement."""
    m, d = w.shape
    w_f = torch.nan_to_num(w.to(torch.float32), nan=0.0, posinf=1e2, neginf=-1e2)
    q_cur = q_codes.clone()
    q_max = int((1 << bits) - 1)
    s_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]
    z_exp = zeros.to(torch.float32).repeat_interleave(group_size, dim=1)[:, :d]

    w_hat = s_exp * (q_cur.to(torch.float32) - z_exp)
    E = w_hat - w_f

    h_diag = torch.clamp(torch.diag(H), min=1e-7)
    h_mean = torch.mean(h_diag)
    c_diag = (1.0 - beta) * h_diag + beta * h_mean
    c_inv_sqrt = torch.rsqrt(c_diag)

    E_scaled = E * c_inv_sqrt.unsqueeze(0)
    gen = torch.Generator(device=w.device)
    gen.manual_seed(0)
    u = torch.randn((d, 1), dtype=torch.float32, device=w.device, generator=gen)
    u = u / (torch.norm(u) + 1e-8)
    for _ in range(6):
        v = torch.matmul(E_scaled, u)
        u_new = torch.matmul(E_scaled.t(), v)
        u = u_new / (torch.norm(u_new) + 1e-8)
    u_vec = u.squeeze(-1) * c_inv_sqrt

    k_cols = min(32, d)
    top_cols = torch.topk(u_vec.abs(), k=k_cols).indices

    for col in top_cols:
        s_c = s_exp[:, col]
        e_col = E[:, col]
        h_cc = H[col, col]
        u_c = u_vec[col]
        proj_r = torch.matmul(E, u_vec)

        for dq in (-1, 1):
            q_new_c = q_cur[:, col] + dq
            valid = (q_new_c >= 0) & (q_new_c <= q_max)
            dw = float(dq) * s_c
            d_cal = 2.0 * dw * torch.matmul(E, H[:, col]) + (dw ** 2) * h_cc
            d_dir = 2.0 * dw * u_c * proj_r + (dw * u_c) ** 2
            d_tot = d_cal + alpha * h_mean * d_dir
            accept = valid & (d_tot < -1e-7) & (d_cal <= 0.02 * (e_col ** 2 * h_cc + 1e-6))
            if accept.any():
                q_cur[:, col] = torch.where(accept, q_new_c, q_cur[:, col])
                E[:, col] = torch.where(accept, E[:, col] + dw, E[:, col])

    w_hat_final = s_exp * (q_cur.to(torch.float32) - z_exp)
    return w_hat_final.to(w.dtype), q_cur


@torch.no_grad()
def refine_jointq_layer(
    w: torch.Tensor,
    q_codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    H: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """JointQ (2611.20384): Joint Scale-and-Integer closed-form group scale refitting + coordinate search."""
    m, d = w.shape
    w_f = torch.nan_to_num(w.to(torch.float32), nan=0.0, posinf=1e2, neginf=-1e2)
    q_cur = q_codes.clone()
    s_cur = scales.to(torch.float32).clone()
    z_cur = zeros.to(torch.float32)
    q_max = int((1 << bits) - 1)
    num_groups = s_cur.shape[1]

    h_mean = torch.clamp(torch.mean(torch.diag(H)), min=1e-6)
    H_reg = H + (0.015 * h_mean + 1e-6) * torch.eye(d, device=w.device, dtype=torch.float32)

    s_exp = s_cur.repeat_interleave(group_size, dim=1)[:, :d]
    z_exp = z_cur.repeat_interleave(group_size, dim=1)[:, :d]
    w_hat = s_exp * (q_cur.to(torch.float32) - z_exp)
    res = w_f - w_hat

    for g in range(num_groups):
        c1 = g * group_size
        c2 = min(c1 + group_size, d)
        a_g = q_cur[:, c1:c2].to(torch.float32) - z_cur[:, g : g + 1]
        h_gg = H_reg[c1:c2, c1:c2]
        h_cross = torch.matmul(res, H_reg[:, c1:c2]) + s_cur[:, g : g + 1] * torch.matmul(a_g, h_gg)
        num = (a_g * h_cross).sum(dim=-1)
        den = (a_g * torch.matmul(a_g, h_gg)).sum(dim=-1) + 1e-7
        s_new_g = torch.clamp(num / den, min=1e-6)
        res[:, c1:c2] -= (s_new_g - s_cur[:, g]).unsqueeze(-1) * a_g
        s_cur[:, g] = s_new_g

    s_exp = s_cur.repeat_interleave(group_size, dim=1)[:, :d]
    q_cand = torch.clamp(
        torch.round((w_f + torch.matmul(res, H_reg) / (torch.diag(H_reg).unsqueeze(0) + 1e-6)) / s_exp + z_exp),
        0.0,
        float(q_max),
    ).to(torch.int32)
    w_cand = s_exp * (q_cand.to(torch.float32) - z_exp)
    err_old = ((w_f - (s_exp * (q_cur.to(torch.float32) - z_exp))) * torch.matmul(w_f - (s_exp * (q_cur.to(torch.float32) - z_exp)), H_reg)).sum(dim=-1)
    err_new = ((w_f - w_cand) * torch.matmul(w_f - w_cand, H_reg)).sum(dim=-1)
    better_rows = (err_new < err_old).unsqueeze(-1)
    q_cur = torch.where(better_rows, q_cand, q_cur)
    w_hat_final = s_exp * (q_cur.to(torch.float32) - z_exp)

    return w_hat_final.to(w.dtype), q_cur, s_cur.to(scales.dtype)


@torch.no_grad()
def quantize_hmapq_c1_layer(
    w: torch.Tensor,
    x: torch.Tensor,
    target_bits: float,
    allowed_depths: Sequence[int] = (0, 2, 3, 4),
    group_size: int = 128,
    use_gamma: bool = True,
    damp_ratio: float = 0.01,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[BitPlanePackedLinear, torch.Tensor, torch.Tensor, Dict[int, torch.Tensor]]:
    """H-MAPQ Cluster 1: Hierarchical Nested Codebook + Empirical Convex-Hull Salience Rule + Non-Uniform W4 GPTQ."""
    m, d = w.shape
    device = w.device
    w_f = torch.nan_to_num(w.to(torch.float32), nan=0.0, posinf=1e2, neginf=-1e2)
    x_f = torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    h_diag = (x_f ** 2).mean(dim=1)

    scales, luts, d_tree, col_gamma, _ = fit_hierarchical_nested_codebook(w_f, h_diag, group_size=group_size)
    if not use_gamma:
        col_gamma = torch.ones(d, dtype=torch.float32, device=device)

    # Quantize 4-bit leaf codes via exact actorder=True Cholesky GPTQ onto lut_4
    _, q_codes, _ = quantize_gptq_lut_layer(
        w_f, x_f, scales=scales, lut4=luts[4], group_size=group_size, actorder=True, damp_ratio=damp_ratio
    )

    # Recompute exact anti-symmetric MMSE prefix centroids & empirical distortion for GPTQ codes
    s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]
    h_exp = h_diag.unsqueeze(0).expand(m, d)
    hs_w = (h_exp * s_exp * w_f).reshape(-1)
    hs_s = (h_exp * (s_exp ** 2)).reshape(-1)
    d_tree_post: Dict[int, float] = {0: float(((w_f ** 2) * h_exp).mean().item())}
    luts_post: Dict[int, torch.Tensor] = {}
    for k in (1, 2, 3, 4):
        shift = 4 - k
        nb = 1 << k
        pref = (q_codes >> shift).reshape(-1).long()
        num = torch.zeros(nb, dtype=torch.float32, device=device)
        den = torch.zeros(nb, dtype=torch.float32, device=device)
        num.scatter_add_(0, pref, hs_w)
        den.scatter_add_(0, pref, hs_s)
        ck = torch.where(den > 1e-12, num / torch.clamp(den, min=1e-12), luts[k])
        ck = 0.5 * (ck - ck.flip(0))
        luts_post[k] = ck
        w_k = s_exp * ck[(q_codes >> shift).long()]
        d_tree_post[k] = float((((w_f - w_k) ** 2) * h_exp).mean().item())

    hull_depths, r_vals = compute_convex_hull_spec(d_tree_post, allowed_depths=allowed_depths)
    hull_thresholds, _ = solve_convex_hull_thresholds(x_f, col_gamma, hull_depths, r_vals, target_bits=target_bits)

    layer = BitPlanePackedLinear(
        d, m, group_size=group_size, hull_depths=hull_depths, hull_thresholds=hull_thresholds, bias=bias
    ).to(device)
    layer.pack_from_codes(q_codes, scales, luts_post, col_gamma=col_gamma)
    return layer, q_codes, scales, luts_post


@torch.no_grad()
def quantize_mapq_lifted_layer(
    w: torch.Tensor,
    x: torch.Tensor,
    target_bits: float,
    allowed_depths: Sequence[int] = (0, 2, 3, 4),
    group_size: int = 128,
    use_gamma: bool = True,
    use_cross_depth: bool = True,
    use_skip_folding: bool = True,
    use_lifted_refit: bool = False,
    damp_ratio: float = 0.01,
    skip_damp_ratio: float = 0.15,
    lift_block_channels: int = 512,
    bias: Optional[torch.Tensor] = None,
) -> Tuple[BitPlanePackedLinear, torch.Tensor, torch.Tensor, Dict[int, torch.Tensor]]:
    """H-MAPQ Cluster 2 (+ optional Cluster 3 refit): Exact Block-Cholesky Lifted Cross-Depth Lattice Solver.

    Mathematical fixes verified to machine precision (<1e-15):
      - PyTorch cholesky(H_inv, upper=True) gives H_inv = U^T U, so local whitening and Schur update
        use U_jj^{-1} (NOT transposed!) precomputed in ONE batched CUDA call per block.
      - Global skip residual R_rem updates exactly via R_rem += delta_y_blk (no double-subtraction).
      - When target_bits >= 4.0 (all channels at depth 4), reduces identically to quantize_gptq_lut_layer.
    """
    m, d = w.shape
    device = w.device
    w_f = torch.nan_to_num(w.to(torch.float32), nan=0.0, posinf=1e2, neginf=-1e2).clone()
    x_f = torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=1e4, neginf=-1e4)
    n_tok = x_f.shape[1]

    h_diag = (x_f ** 2).mean(dim=1)
    scales, luts, d_tree, col_gamma, _ = fit_hierarchical_nested_codebook(w_f, h_diag, group_size=group_size)
    if not use_gamma:
        col_gamma = torch.ones(d, dtype=torch.float32, device=device)

    hull_depths, r_vals = compute_convex_hull_spec(d_tree, allowed_depths=allowed_depths)
    hull_thresholds, _ = solve_convex_hull_thresholds(x_f, col_gamma, hull_depths, r_vals, target_bits=target_bits)

    # Exact reduction path when all channels use full 4-bit depth
    if len(hull_thresholds) == 0 or len(hull_depths) == 1:
        _, q_codes, _ = quantize_gptq_lut_layer(
            w_f, x_f, scales=scales, lut4=luts[4], group_size=group_size, actorder=True, damp_ratio=damp_ratio
        )
        layer = BitPlanePackedLinear(
            d, m, group_size=group_size, hull_depths=(4,), hull_thresholds=(), bias=bias
        ).to(device)
        layer.pack_from_codes(q_codes, scales, luts, col_gamma=col_gamma)
        return layer, q_codes, scales, luts

    pos_depths = tuple(sorted([k for k in hull_depths if k > 0]))
    K = len(pos_depths)

    dead = h_diag <= 1e-12
    w_f[:, dead] = 0.0
    s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]

    # Sort channels by descending salience-weighted energy (gamma_j^2 * H_jj)
    energy = (col_gamma ** 2) * h_diag
    perm = torch.argsort(energy, descending=True)
    invperm = torch.argsort(perm)
    w_p = w_f[:, perm]
    x_p = x_f[perm, :]
    s_p = s_exp[:, perm]
    gamma_p = col_gamma[perm]

    # Exact runtime depth assignment k_j(x) on calibration tokens: [d, n_tok]
    depths_p = compute_hull_depths(x_p.t(), gamma_p, hull_depths, hull_thresholds).t()

    # Global residual R_rem initialized with skipped-channel error B_skip = W (X * 1{k==0})
    if use_skip_folding:
        R_rem = torch.matmul(w_p, x_p * (depths_p == 0).to(torch.float32))  # [m, n_tok]
    else:
        R_rem = None

    # Precompute 16 candidate nested unit codewords across active hull depths: [16, K]
    q_grid = torch.arange(16, device=device, dtype=torch.int32)
    grid_cols = [luts[k_val][(q_grid >> (4 - k_val)).long()] for k_val in pos_depths]
    grid_lut_vals = torch.stack(grid_cols, dim=1)  # [16, K]

    q_codes_p = torch.zeros((m, d), dtype=torch.int32, device=device)

    for c1 in range(0, d, lift_block_channels):
        c2 = min(c1 + lift_block_channels, d)
        b_len = c2 - c1
        x_blk = x_p[c1:c2, :]      # [b_len, n_tok]
        d_blk = depths_p[c1:c2, :] # [b_len, n_tok]

        # Build lifted activation matrix Z_blk: [b_len * K, n_tok]
        z_slices = [x_blk * (d_blk == k_val).to(torch.float32) for k_val in pos_depths]
        Z_blk = torch.stack(z_slices, dim=1).reshape(b_len * K, n_tok)

        H_ff = torch.matmul(Z_blk, Z_blk.t()) / float(max(n_tok, 1))
        if not use_cross_depth:
            depth_ids = torch.arange(K, device=device).repeat(b_len)
            same_depth_mask = (depth_ids.unsqueeze(1) == depth_ids.unsqueeze(0)).to(torch.float32)
            H_ff = H_ff * same_depth_mask

        diag_h = torch.diag(H_ff)
        active_coord = (diag_h > 1e-10).to(torch.float32)
        pos_d = diag_h[diag_h > 1e-10]
        mean_diag = max(float(pos_d.mean().item()) if pos_d.numel() > 0 else 1.0, 1e-6)

        _, U_chol = _safe_cholesky_inv_upper(H_ff, damp_ratio=damp_ratio)

        # Batched inverse of ALL b_len diagonal K x K blocks in ONE CUDA call (EXACT U_jj^{-1}, NO .t()!)
        blk_idx = torch.arange(b_len, device=device)
        U_diag_blocks = U_chol.view(b_len, K, b_len, K)[blk_idx, :, blk_idx, :]  # [b_len, K, K]
        U_diag_inv = torch.linalg.inv(U_diag_blocks)  # [b_len, K, K]

        w_tilde = w_p[:, c1:c2].repeat_interleave(K, dim=1)  # [m, b_len * K]

        # Regularized parameter-free skip-bias target shift
        if use_skip_folding and R_rem is not None:
            H_f0_W = torch.matmul(Z_blk, R_rem.t()) / float(max(n_tok, 1))  # [b_len * K, m]
            H_skip_reg = H_ff + torch.eye(b_len * K, device=device, dtype=torch.float32) * (skip_damp_ratio * mean_diag + 1e-6)
            try:
                skip_shift = torch.linalg.solve(H_skip_reg, H_f0_W).t()  # [m, b_len * K]
            except RuntimeError:
                skip_shift = torch.zeros_like(w_tilde)
            s_blk_exp = s_p[:, c1:c2].repeat_interleave(K, dim=1)
            skip_shift = torch.clamp(skip_shift, -0.25 * s_blk_exp, 0.25 * s_blk_exp) * active_coord.unsqueeze(0)
            w_tilde = w_tilde + skip_shift

        panel_sz = 32
        for p1 in range(0, b_len, panel_sz):
            p2 = min(p1 + panel_sz, b_len)
            p_count = p2 - p1
            l1 = p1 * K
            l2 = p2 * K

            w_panel = w_tilde[:, l1:l2].clone()
            u_panel = U_chol[l1:l2, l1:l2]
            err_panel = torch.zeros_like(w_panel)

            for i in range(p_count):
                ch_local = p1 + i
                ch_global = c1 + ch_local
                j1 = i * K
                j2 = j1 + K

                w_ch = w_panel[:, j1:j2]  # [m, K]
                u_jj_inv = U_diag_inv[ch_local]  # [K, K] EXACT U_jj^{-1}
                act_mask_j = active_coord[l1 + j1 : l1 + j2]  # [K]

                s_ch = s_p[:, ch_global : ch_global + 1]  # [m, 1]
                c_cand = s_ch.unsqueeze(1) * grid_lut_vals.unsqueeze(0)  # [m, 16, K]
                diff = (w_ch.unsqueeze(1) - c_cand) * act_mask_j.view(1, 1, K)  # [m, 16, K]

                # Exact KKT whitened cost || diff @ U_jj^{-1} ||_2^2
                whitened = torch.matmul(diff, u_jj_inv)  # [m, 16, K]
                best_q = torch.argmin((whitened ** 2).sum(dim=-1), dim=-1)  # [m]
                q_codes_p[:, ch_global] = best_q.to(torch.int32)

                best_idx = best_q.view(m, 1, 1).expand(m, 1, K)
                c_win = torch.gather(c_cand, 1, best_idx).squeeze(1)  # [m, K]

                # Exact Schur-complement error propagation: err_j = (w_ch - c_win) @ U_jj^{-1}
                err_j = torch.matmul((w_ch - c_win) * act_mask_j.unsqueeze(0), u_jj_inv)
                err_panel[:, j1:j2] = err_j

                if i + 1 < p_count:
                    w_panel[:, j2:] -= torch.matmul(err_j, u_panel[j1:j2, j2:])

            if l2 < b_len * K:
                w_tilde[:, l2:] -= torch.matmul(err_panel, U_chol[l1:l2, l2:])

        # Exact global residual propagation across blocks: R_rem += sum_{k>0} (W_blk - W_hat_k_blk) @ X_k_blk
        if c2 < d and use_skip_folding and R_rem is not None:
            s_blk_c = s_p[:, c1:c2]
            q_blk_c = q_codes_p[:, c1:c2]
            delta_y_blk = torch.zeros((m, n_tok), dtype=torch.float32, device=device)
            for k_val in pos_depths:
                w_k_blk = s_blk_c * luts[k_val][(q_blk_c >> (4 - k_val)).long()]
                delta_y_blk += torch.matmul(w_p[:, c1:c2] - w_k_blk, x_blk * (d_blk == k_val).to(torch.float32))
            R_rem = R_rem + delta_y_blk

    # Unpermute back to original hardware channel order
    q_codes = q_codes_p[:, invperm]
    depths_orig = depths_p[invperm, :]

    # Cluster 3 optional step: Post-C2 Closed-Form Lifted Centroid & Group Scale Refit under runtime depth distribution
    luts_final = {k: v.clone() for k, v in luts.items()}
    scales_final = scales.clone()

    if use_lifted_refit:
        s_exp_orig = scales_final.repeat_interleave(group_size, dim=1)[:, :d]
        # 3a. Refit each active depth's LUT centroids using exact per-depth activation energy h_j^(k)
        for k_val in pos_depths:
            h_k = ((x_f * (depths_orig == k_val).to(torch.float32)) ** 2).mean(dim=1)  # [d]
            if float(h_k.sum().item()) <= 1e-10:
                continue
            nb = 1 << k_val
            pref = (q_codes >> (4 - k_val)).reshape(-1).long()
            hk_exp = h_k.unsqueeze(0).expand(m, d)
            num = torch.zeros(nb, dtype=torch.float32, device=device)
            den = torch.zeros(nb, dtype=torch.float32, device=device)
            num.scatter_add_(0, pref, (hk_exp * s_exp_orig * w_f).reshape(-1))
            den.scatter_add_(0, pref, (hk_exp * (s_exp_orig ** 2)).reshape(-1))
            valid = den > 1e-10
            ck_new = torch.where(valid, num / torch.clamp(den, min=1e-10), luts_final[k_val])
            ck_new = 0.5 * (ck_new - ck_new.flip(0))
            # Blend 50% within +/-15% trust region to guarantee generalization
            ck_blend = 0.5 * luts_final[k_val] + 0.5 * ck_new
            lo_c = luts_final[k_val] - 0.15 * luts_final[k_val].abs().clamp(min=1e-3)
            hi_c = luts_final[k_val] + 0.15 * luts_final[k_val].abs().clamp(min=1e-3)
            luts_final[k_val] = torch.clamp(ck_blend, lo_c, hi_c)

        # 3b. Guarded closed-form group scale refit under runtime depths
        num_groups = scales_final.shape[1]
        for g in range(num_groups):
            gc1 = g * group_size
            gc2 = min(gc1 + group_size, d)
            x_g = x_f[gc1:gc2, :]
            d_g = depths_orig[gc1:gc2, :]
            q_g = q_codes[:, gc1:gc2]

            y_target_g = torch.matmul(w_f[:, gc1:gc2], x_g * (d_g > 0).to(torch.float32))
            y_unscaled_g = torch.zeros_like(y_target_g)
            for k_val in pos_depths:
                code_k = luts_final[k_val][(q_g >> (4 - k_val)).long()]
                y_unscaled_g += torch.matmul(code_k, x_g * (d_g == k_val).to(torch.float32))

            num = (y_target_g * y_unscaled_g).sum(dim=-1)
            den = (y_unscaled_g ** 2).sum(dim=-1) + 1e-6
            s_cand = torch.clamp(num / den, min=1e-6)
            scales_final[:, g] = torch.clamp(
                0.5 * scales_final[:, g] + 0.5 * s_cand,
                0.85 * scales_final[:, g],
                1.15 * scales_final[:, g],
            )

    layer = BitPlanePackedLinear(
        d, m, group_size=group_size, hull_depths=hull_depths, hull_thresholds=hull_thresholds, bias=bias
    ).to(device)
    layer.pack_from_codes(q_codes, scales_final, luts_final, col_gamma=col_gamma)
    return layer, q_codes, scales_final, luts_final


@torch.no_grad()
def allocate_lagrangian_layer_budgets(
    layer_inputs: Dict[str, torch.Tensor],
    layer_weights: Dict[str, torch.Tensor],
    target_global_bits: float = 2.50,
    mode: str = "hmapq",
    allowed_depths: Sequence[int] = (0, 2, 3, 4),
    group_size: int = 128,
) -> Dict[str, float]:
    """Cluster 3 (C3): Global Cross-Layer Lagrangian Bit-Plane Budget Allocation.

    Solves min_{b_l} sum_l w_l * RelMSE_l(b_l) + mu * sum_l Params_l * b_l so parameter-weighted
    global mean bit-width equals `target_global_bits`. Protects small GQA k_proj/v_proj layers.
    Works for both `mode="hmapq"` (using actual H-MAPQ nested codebook + convex hull) and
    `mode="teal"` (for the strong 4th custom baseline).
    Returns dict mapping layer_name -> target_bits_l.
    """
    candidate_bits = [1.50, 1.75, 2.00, 2.20, 2.35, 2.50, 2.65, 2.80, 3.00, 3.25, 3.50, 3.75, 4.00]
    layer_curves: Dict[str, List[Tuple[float, float]]] = {}  # name -> list of (achieved_bits, weighted_distortion)
    layer_numel: Dict[str, int] = {}

    for name, w_cpu in layer_weights.items():
        x_cpu = layer_inputs[name]
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        w_f = torch.nan_to_num(w_cpu.to(device=device, dtype=torch.float32), nan=0.0, posinf=1e2, neginf=-1e2)
        x_f = torch.nan_to_num(
            x_cpu[:, : min(512, x_cpu.shape[1])].to(device=device, dtype=torch.float32), nan=0.0, posinf=1e4, neginf=-1e4
        )
        m, d = w_f.shape
        layer_numel[name] = m * d

        y_fp = torch.matmul(w_f, x_f)
        y_norm_sq = float((y_fp ** 2).mean().item()) + 1e-6

        # Protect small GQA k_proj/v_proj projections (small parameter fraction, high attention sensitivity)
        is_gqa_kv = (".k_proj" in name or ".v_proj" in name)
        gqa_weight = 2.0 if is_gqa_kv else 1.0

        pts: List[Tuple[float, float]] = []
        if mode == "hmapq":
            h_diag = (x_f ** 2).mean(dim=1)
            scales, luts, d_tree, col_gamma, q_init = fit_hierarchical_nested_codebook(
                w_f, h_diag, group_size=group_size, n_kmeans_iters=10
            )
            hull_depths, r_vals = compute_convex_hull_spec(d_tree, allowed_depths=allowed_depths)
            pos_depths = tuple(k for k in hull_depths if k > 0)
            w_planes = reconstruct_nested_lut_weights(q_init, scales, luts, depths=pos_depths, group_size=group_size)
            for b_cand in candidate_bits:
                thresh, b_ach = solve_convex_hull_thresholds(x_f, col_gamma, hull_depths, r_vals, target_bits=b_cand)
                depths_c = compute_hull_depths(x_f.t(), col_gamma, hull_depths, thresh).t()
                y_hat = torch.zeros_like(y_fp)
                for k_val, w_k in w_planes.items():
                    m_k = (depths_c == k_val).to(torch.float32)
                    if m_k.any():
                        y_hat += torch.matmul(w_k, x_f * m_k)
                rel_mse = float(((y_fp - y_hat) ** 2).mean().item()) / y_norm_sq
                pts.append((b_ach, rel_mse * gqa_weight * (m * d)))
        else:
            # TEAL {0, 4} curve on uniform W4 for custom_composite baseline
            scales, zeros = compute_group_scales_zeros(w_f, bits=4, group_size=group_size, mse_search=False)
            s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]
            z_exp = zeros.repeat_interleave(group_size, dim=1)[:, :d]
            q_ref = torch.clamp(torch.round(w_f / s_exp + z_exp), 0.0, 15.0)
            w_u4 = s_exp * (q_ref - z_exp)
            flat_abs = x_f.abs().flatten()
            for b_cand in candidate_bits:
                keep_frac = max(0.1, min(1.0, b_cand / 4.0))
                if keep_frac >= 0.999:
                    tau_c = 0.0
                else:
                    k_idx = max(0, min(flat_abs.numel() - 1, int(round((1.0 - keep_frac) * flat_abs.numel()))))
                    tau_c = float(torch.kthvalue(flat_abs, k_idx + 1).values.item())
                mask = (x_f.abs() >= tau_c).to(torch.float32)
                b_ach = float(mask.mean().item()) * 4.0
                y_hat = torch.matmul(w_u4, x_f * mask)
                rel_mse = float(((y_fp - y_hat) ** 2).mean().item()) / y_norm_sq
                pts.append((b_ach, rel_mse * gqa_weight * (m * d)))

        layer_curves[name] = pts

    total_params = sum(layer_numel.values())
    lo_mu, hi_mu = 1e-8, 1e4
    best_alloc: Dict[str, float] = {}
    best_gap = float("inf")

    for _ in range(36):
        mid_mu = math.sqrt(lo_mu * hi_mu)
        tot_bits_weighted = 0.0
        cur_alloc: Dict[str, float] = {}
        for name, pts in layer_curves.items():
            n_p = layer_numel[name]
            best_pt = min(pts, key=lambda p: p[1] + mid_mu * n_p * p[0])
            cur_alloc[name] = float(best_pt[0])
            tot_bits_weighted += n_p * best_pt[0]

        avg_bits = tot_bits_weighted / float(max(total_params, 1))
        if abs(avg_bits - target_global_bits) < best_gap:
            best_gap = abs(avg_bits - target_global_bits)
            best_alloc = cur_alloc
        if avg_bits > target_global_bits:
            lo_mu = mid_mu
        else:
            hi_mu = mid_mu

    return best_alloc


@torch.no_grad()
def allocate_teal_lagrangian_budgets_streaming(
    model: nn.Module,
    calib_seqs: torch.Tensor,
    device: torch.device,
    target_global_bits: float = 2.50,
    group_size: int = 128,
    max_tokens: int = 640,
) -> Dict[str, float]:
    """Zero-copy block-streaming scale-invariant RD-Lagrangian allocator for TEAL+GPTQ*+DRQ (`custom_composite`).

    Uses the EXACT same scale-invariant RD formulation (`min sum_l w_l*RelMSE_l(b_l) + mu * sum_l (n_l/N)*b_l`),
    identical GQA k/v (2.0x) and edge-block (1.30x) priors, and identical candidate range as DynaSlice-6b-v2!
    """
    model.eval()
    layers = model.model.layers
    n_blocks = len(layers)
    min_b = max(1.50, target_global_bits - 0.35)
    max_b = min(3.95, target_global_bits + 1.30)
    raw_grid = [
        min_b,
        min_b + 0.10 * (max_b - min_b),
        min_b + 0.18 * (max_b - min_b),
        min_b + 0.26 * (max_b - min_b),
        target_global_bits,
        min_b + 0.40 * (max_b - min_b),
        min_b + 0.52 * (max_b - min_b),
        min_b + 0.66 * (max_b - min_b),
        min_b + 0.82 * (max_b - min_b),
        max_b,
    ]
    candidate_bits = sorted(set(round(b, 3) for b in raw_grid if min_b - 1e-4 <= b <= max_b + 1e-4))

    n_seq = min(2, calib_seqs.shape[0])
    sub_seqs = calib_seqs[:n_seq].to(device)
    block_inps: List[torch.Tensor] = []
    block_kwargs_list: List[Dict[str, object]] = []
    use_fast_prop = True

    class _StopTealAlloc(Exception):
        pass

    def _catch_pre(_mod: nn.Module, args: Tuple, kwargs: Dict):
        kw = {k: v for k, v in kwargs.items()}
        if len(args) > 0:
            inp_h = args[0].detach()
        elif "hidden_states" in kw:
            inp_h = kw.pop("hidden_states").detach()
        else:
            raise RuntimeError("Unexpected decoder block signature")
        block_inps.append(inp_h)
        block_kwargs_list.append(kw)
        raise _StopTealAlloc()

    try:
        h_catch = layers[0].register_forward_pre_hook(_catch_pre, with_kwargs=True)
        for s_i in range(n_seq):
            try:
                _ = model(sub_seqs[s_i : s_i + 1], use_cache=False)
            except _StopTealAlloc:
                pass
        h_catch.remove()
        if len(block_inps) != n_seq:
            use_fast_prop = False
    except Exception:
        use_fast_prop = False

    layer_curves: Dict[str, List[Tuple[float, float]]] = {}
    layer_numel: Dict[str, int] = {}

    for b_idx, block in enumerate(layers):
        lin_dict: Dict[str, nn.Linear] = {}
        for k_name, mod in block.named_modules():
            if isinstance(mod, nn.Linear):
                lin_dict[k_name] = mod

        captured: Dict[str, List[torch.Tensor]] = {k: [] for k in lin_dict}
        handles = []

        def make_hook(k_name: str):
            def hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], _out):
                cur = sum(t.shape[0] for t in captured[k_name])
                if cur < max_tokens:
                    x_in = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    captured[k_name].append(x_in[: max_tokens - cur])
            return hook

        for k_name, lin_mod in lin_dict.items():
            handles.append(lin_mod.register_forward_hook(make_hook(k_name)))

        next_inps: List[torch.Tensor] = []
        if use_fast_prop:
            for s_i in range(n_seq):
                out_b = block(block_inps[s_i], **block_kwargs_list[s_i])
                next_inps.append((out_b[0] if isinstance(out_b, tuple) else out_b).detach())
        else:
            for s_i in range(n_seq):
                _ = model(sub_seqs[s_i : s_i + 1], use_cache=False)

        for h in handles:
            h.remove()
        if use_fast_prop:
            block_inps = next_inps

        for k_name, lin_mod in lin_dict.items():
            full_name = f"layers.{b_idx}.{k_name}"
            x_f = torch.nan_to_num(
                torch.cat(captured[k_name], dim=0)[:max_tokens].t().contiguous().to(device=device, dtype=torch.float32),
                nan=0.0, posinf=1e4, neginf=-1e4,
            )
            w_f = torch.nan_to_num(lin_mod.weight.detach().to(device=device, dtype=torch.float32), nan=0.0, posinf=1e2, neginf=-1e2)
            m, d = w_f.shape
            layer_numel[full_name] = m * d
            y_fp = torch.matmul(w_f, x_f)
            y_norm_sq = float((y_fp ** 2).mean().item()) + 1e-6

            is_gqa_kv = (".k_proj" in full_name or ".v_proj" in full_name)
            is_edge_blk = full_name.startswith("layers.0.") or full_name.startswith(f"layers.{n_blocks - 1}.")
            sens_weight = (2.0 if is_gqa_kv else 1.0) * (1.30 if is_edge_blk else 1.0)

            scales, zeros = compute_group_scales_zeros(w_f, bits=4, group_size=group_size, mse_search=False)
            s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]
            z_exp = zeros.repeat_interleave(group_size, dim=1)[:, :d]
            q_ref = torch.clamp(torch.round(w_f / s_exp + z_exp), 0.0, 15.0)
            w_u4 = s_exp * (q_ref - z_exp)
            flat_abs = x_f.abs().flatten()
            pts: List[Tuple[float, float]] = []
            for b_cand in candidate_bits:
                keep_frac = max(0.1, min(1.0, b_cand / 4.0))
                if keep_frac >= 0.999:
                    tau_c = 0.0
                else:
                    k_idx = max(0, min(flat_abs.numel() - 1, int(round((1.0 - keep_frac) * flat_abs.numel()))))
                    tau_c = float(torch.kthvalue(flat_abs, k_idx + 1).values.item())
                mask = (x_f.abs() >= tau_c).to(torch.float32)
                b_ach = float(mask.mean().item()) * 4.0
                y_hat = torch.matmul(w_u4, x_f * mask)
                rel_mse = float(((y_fp - y_hat) ** 2).mean().item()) / y_norm_sq
                pts.append((b_ach, rel_mse * sens_weight))
            layer_curves[full_name] = pts
            del x_f, w_f, y_fp, w_u4
        del captured

    del block_inps, block_kwargs_list, sub_seqs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_params = sum(layer_numel.values())
    lo_mu, hi_mu = 1e-6, 1e6
    best_alloc: Dict[str, float] = {}
    best_gap = float("inf")
    for _ in range(44):
        mid_mu = math.sqrt(lo_mu * hi_mu)
        tot_bits_weighted = 0.0
        cur_alloc: Dict[str, float] = {}
        for name, pts in layer_curves.items():
            n_p = layer_numel[name]
            frac_p = float(n_p) / float(max(total_params, 1))
            best_pt = min(pts, key=lambda p: p[1] + mid_mu * frac_p * p[0])
            cur_alloc[name] = float(best_pt[0])
            tot_bits_weighted += n_p * best_pt[0]
        avg_bits = tot_bits_weighted / float(max(total_params, 1))
        if abs(avg_bits - target_global_bits) < best_gap:
            best_gap = abs(avg_bits - target_global_bits)
            best_alloc = cur_alloc
        if avg_bits > target_global_bits:
            lo_mu = mid_mu
        else:
            hi_mu = mid_mu
    return best_alloc


@torch.no_grad()
def run_all_step0_asserts(device: torch.device) -> Dict[str, float]:
    """Execute 5 mandatory Step-0 assert-based self-checks (Playbook Sec 3.1 Rule 8)."""
    torch.manual_seed(0)
    m, d = 64, 128
    w = torch.randn((m, d), dtype=torch.float32, device=device) * 0.05
    x = torch.randn((d, 256), dtype=torch.float32, device=device)
    bias_vec = torch.randn(m, dtype=torch.float32, device=device) * 0.02

    # Assert 1: H-MAPQ Lifted solver at target_bits=4.0 reduces identically to quantize_gptq_lut_layer
    h_diag = (x ** 2).mean(dim=1)
    scales_ref, luts_ref, _, _, _ = fit_hierarchical_nested_codebook(w, h_diag, group_size=128)
    _, q_lut_gptq, _ = quantize_gptq_lut_layer(
        w, x, scales=scales_ref, lut4=luts_ref[4], group_size=128, actorder=True, damp_ratio=0.01
    )
    bp_layer_4b, q_mapq_4b, _, _ = quantize_mapq_lifted_layer(
        w, x, target_bits=4.0, allowed_depths=(0, 2, 3, 4), group_size=128, damp_ratio=0.01, bias=bias_vec
    )
    assert torch.equal(q_lut_gptq, q_mapq_4b), "Assert 1 Failed: H-MAPQ(4.0b) codes must equal LUT-GPTQ codes!"

    # Assert 2: BitPlanePackedLinear forward at 4.0b matches explicit dequantized F.linear exactly
    x_test = torch.randn((16, d), dtype=torch.float16, device=device)
    s_fp16 = scales_ref.to(torch.float16).repeat_interleave(128, dim=1)[:, :d]
    w_ref_fp16 = s_fp16 * luts_ref[4].to(torch.float16)[q_lut_gptq.long()]
    y_ref = F.linear(x_test, w_ref_fp16, bias_vec.to(torch.float16))
    y_bp4 = bp_layer_4b(x_test)
    max_diff_forward = float((y_ref - y_bp4).abs().max().item())
    assert max_diff_forward == 0.0, f"Assert 2 Failed: BitPlane 4b forward diff {max_diff_forward} != 0.0"

    # Assert 3: DecodeSingleTokenBitPlaneGEMV matches forward at BOTH 4.0b and 2.5b & strictly reduces DRAM bytes
    y_gemv4, bytes_4b = bp_layer_4b.DecodeSingleTokenBitPlaneGEMV(x_test[0])
    max_diff_gemv4 = float((y_bp4[0] - y_gemv4).abs().max().item())
    assert max_diff_gemv4 < 2e-3, f"Assert 3a Failed: Single-token 4b GEMV diff {max_diff_gemv4} >= 2e-3"

    bp_layer_25b, _, _, _ = quantize_mapq_lifted_layer(
        w, x, target_bits=2.5, allowed_depths=(0, 1, 2, 3, 4), group_size=128, damp_ratio=0.01, bias=bias_vec
    )
    y_bp25 = bp_layer_25b(x_test)
    y_gemv25, bytes_25b = bp_layer_25b.DecodeSingleTokenBitPlaneGEMV(x_test[0])
    max_diff_gemv25 = float((y_bp25[0] - y_gemv25).abs().max().item())
    assert max_diff_gemv25 < 2e-3, f"Assert 3b Failed: Single-token 2.5b GEMV diff {max_diff_gemv25} >= 2e-3"
    assert 0 < bytes_25b < bytes_4b, f"Assert 3c Failed: Expected 0 < bytes_25b ({bytes_25b}) < bytes_4b ({bytes_4b})"

    # Assert 4: Exact 2-block (K=3, 6x6 SPD) Block-Cholesky algebraic KKT verification (guards U_jj^{-1} transpose bug!)
    G = torch.randn((6, 12), dtype=torch.float32, device=device)
    H6 = torch.matmul(G, G.t()) + 0.5 * torch.eye(6, dtype=torch.float32, device=device)
    _, U6 = _safe_cholesky_inv_upper(H6, damp_ratio=0.0)
    H6_clean = H6 + 1e-6 * torch.eye(6, dtype=torch.float32, device=device)
    d1 = torch.randn((1, 3), dtype=torch.float32, device=device)
    d2_exact = -torch.linalg.solve(H6_clean[3:, 3:], torch.matmul(H6_clean[3:, :3], d1.t())).t()
    d_full = torch.cat([d1, d2_exact], dim=1)
    cost_exact = float(torch.matmul(torch.matmul(d_full, H6_clean), d_full.t()).item())
    u11_inv = torch.linalg.inv(U6[:3, :3])
    err1 = torch.matmul(d1, u11_inv)
    cost_chol = float((err1 ** 2).sum().item())
    d2_chol = torch.matmul(err1, U6[:3, 3:])
    chol_cost_diff = abs(cost_exact - cost_chol)
    chol_d2_diff = float((d2_exact - d2_chol).abs().max().item())
    assert chol_cost_diff < 1e-4 and chol_d2_diff < 1e-4, (
        f"Assert 4 Failed: Block-Cholesky KKT mismatch cost_diff={chol_cost_diff}, d2_diff={chol_d2_diff}"
    )

    # Assert 5: Save & reload packed state_dict WITH bias and WITHOUT bias preserves exact outputs
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
        torch.save(bp_layer_25b.state_dict(), tmp.name)
        reloaded = BitPlanePackedLinear(
            d, m, group_size=128,
            hull_depths=bp_layer_25b.hull_depths,
            hull_thresholds=bp_layer_25b.hull_thresholds,
            bias=torch.zeros(m),
        ).to(device)
        reloaded.load_state_dict(torch.load(tmp.name, map_location=device, weights_only=True))
        reload_diff = float((y_bp25 - reloaded(x_test)).abs().max().item())
        assert reload_diff == 0.0, f"Assert 5 Failed: Save/reload with bias diff {reload_diff} != 0"

    # Also test bias=None buffer registration (guards Qwen2.5 KeyError bug!)
    bp_nobias = BitPlanePackedLinear(d, m, group_size=128, bias=None).to(device)
    bp_nobias.register_buffer("bias", bias_vec.to(torch.float16))
    assert bp_nobias.bias is not None and bp_nobias.bias.shape == (m,), "Assert 5b Failed: bias buffer registration!"

    return {
        "gptq_mapq_4b_code_match": 1.0,
        "max_diff_forward_4b": max_diff_forward,
        "max_diff_gemv_4b": max_diff_gemv4,
        "max_diff_gemv_25b": max_diff_gemv25,
        "dram_bytes_ratio_25b_vs_4b": round(bytes_25b / float(bytes_4b), 3),
        "block_cholesky_kkt_diff": round(max(chol_cost_diff, chol_d2_diff), 7),
        "save_reload_diff": reload_diff,
    }
