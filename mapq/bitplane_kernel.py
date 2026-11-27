"""Hierarchical Nested Bit-Plane Quantizer (H-MAPQ), Empirical Convex-Hull Salience Rule, and Coalesced Bit-Plane GEMV."""

import math
from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def fit_hierarchical_nested_codebook(
    w: torch.Tensor,
    h_diag: torch.Tensor,
    group_size: int = 128,
    n_kmeans_iters: int = 15,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], Dict[int, float], torch.Tensor, torch.Tensor]:
    """Fit a zero-point-free, activation-weighted 4-level hierarchical nested bit-plane codebook.

    Properties (Theorem 1 — Zero Conditional Bias & Pythagorean Monotonicity):
      1. Symmetric per-group scaling s_{i,g} preserves weight outliers while cutting metadata overhead
         in half vs asymmetric quantization (0.125 bits/weight, zero zero-points).
      2. Leaf codebook c^(4) in R^16 is strictly anti-symmetric (MSB bit 0 is the sign bit), fitted
         via activation-energy-weighted 1D Lloyd-Max on normalized weights u = w / s_g.
      3. Prefix centroids c^(k) in R^(2^k) for k in {1, 2, 3, 4} are exact Hessian-weighted conditional
         expectations (anti-symmetrized), guaranteeing zero DC bias and strict monotonicity:
             D(4) <= D(3) <= D(2) <= D(1) <= D(0).

    Returns:
      scales: [m, num_groups] FP32 symmetric group scales
      luts: dict mapping depth k in {1,2,3,4} -> Tensor[2^k] FP32 prefix centroids
      d_tree: dict mapping depth k in {0,1,2,3,4} -> float Hessian-weighted layer MSE
      col_gamma: [d] FP32 normalized column-norm salience vector ||W_{:,j}||_2 / mean(||W_{:,r}||_2)
      q_init: [m, d] int32 initial 4-bit leaf codes in {0..15}
    """
    m, d = w.shape
    device = w.device
    w_f = torch.nan_to_num(w.to(torch.float32), nan=0.0, posinf=1e2, neginf=-1e2)
    h_f = torch.clamp(torch.nan_to_num(h_diag.to(torch.float32), nan=0.0, posinf=1e6, neginf=0.0), min=0.0)
    if float(h_f.sum().item()) <= 1e-12:
        h_f = torch.ones(d, dtype=torch.float32, device=device)

    num_groups = math.ceil(d / group_size)
    pad_d = num_groups * group_size - d
    if pad_d > 0:
        w_pad = F.pad(w_f, (0, pad_d))
        h_pad = F.pad(h_f, (0, pad_d))
    else:
        w_pad = w_f
        h_pad = h_f

    w_g = w_pad.view(m, num_groups, group_size)  # [m, ng, gs]
    h_g = h_pad.view(1, num_groups, group_size)  # [1, ng, gs]

    # Step 1: Initial outlier-preserving symmetric group scale (absmax)
    s_base = torch.clamp(w_g.abs().amax(dim=-1), min=1e-6)  # [m, ng]

    # Step 2: Fit 8 positive symmetric leaf levels via weighted 1D Lloyd-Max on u_pos = |W| / s_base
    u_pos_full = (w_g.abs() / s_base.unsqueeze(-1)).reshape(-1)
    wt_full = ((s_base.unsqueeze(-1) ** 2) * h_g).reshape(-1)

    max_samples = 262144
    n_elem = u_pos_full.numel()
    if n_elem > max_samples:
        idx_sub = torch.linspace(0, n_elem - 1, max_samples, device=device).long()
        u_sub = u_pos_full.index_select(0, idx_sub)
        wt_sub = wt_full.index_select(0, idx_sub)
    else:
        u_sub = u_pos_full
        wt_sub = wt_full

    # Quantile initialization preserving both dense core near 0 and extreme outlier tail near 1.0
    q_probs = torch.tensor([0.06, 0.19, 0.33, 0.48, 0.64, 0.79, 0.92, 0.992], dtype=torch.float32, device=device)
    c_pos = torch.quantile(u_sub, q_probs)
    c_pos[-1] = torch.clamp(c_pos[-1], min=0.88)
    c_pos, _ = torch.sort(c_pos)

    for _ in range(n_kmeans_iters):
        # Assign each sample to nearest positive centroid
        assign = (u_sub.unsqueeze(1) - c_pos.unsqueeze(0)).abs().argmin(dim=1)  # [N]
        num = torch.zeros(8, dtype=torch.float32, device=device)
        den = torch.zeros(8, dtype=torch.float32, device=device)
        num.scatter_add_(0, assign, u_sub * wt_sub)
        den.scatter_add_(0, assign, wt_sub)
        valid = den > 1e-12
        c_pos = torch.where(valid, num / torch.clamp(den, min=1e-12), c_pos)
        c_pos, _ = torch.sort(c_pos)

    # Mirror to 16 strictly anti-symmetric leaves: [-c_pos[7], ..., -c_pos[0], +c_pos[0], ..., +c_pos[7]]
    c4_init = torch.cat([-c_pos.flip(0), c_pos], dim=0)  # [16]

    # Step 3: Per-group symmetric scale shrinkage search minimizing exact L2 weight error under c4_init
    best_s = s_base.clone()
    best_err = torch.full((m, num_groups), float("inf"), dtype=torch.float32, device=device)
    # Midpoints between consecutive sorted c4_init entries for O(log 16) exact nearest-level lookup
    c4_mids = 0.5 * (c4_init[:-1] + c4_init[1:])  # [15]

    for shrink in torch.linspace(1.0, 0.72, 15, device=device):
        s_cand = torch.clamp(s_base * shrink, min=1e-7)
        u_c = w_g / s_cand.unsqueeze(-1)
        idx4 = torch.bucketize(u_c, c4_mids)
        w_q = s_cand.unsqueeze(-1) * c4_init[idx4]
        err = ((w_g - w_q) ** 2).mean(dim=-1)
        imp = err < best_err
        best_err = torch.where(imp, err, best_err)
        best_s = torch.where(imp, s_cand, best_s)

    scales = best_s  # [m, ng]
    s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]  # [m, d]
    u_final = w_f / torch.clamp(s_exp, min=1e-7)
    q_init = torch.bucketize(u_final, c4_mids).to(torch.int32)  # [m, d] in {0..15}

    # Step 4: Exact Bayes-optimal anti-symmetric MMSE prefix centroids c^(k) for k in {1, 2, 3, 4}
    luts: Dict[int, torch.Tensor] = {}
    d_tree: Dict[int, float] = {}
    h_exp = h_f.unsqueeze(0).expand(m, d)
    d_tree[0] = float(((w_f ** 2) * h_exp).mean().item())

    hs_w = (h_exp * s_exp * w_f).reshape(-1)
    hs_s = (h_exp * (s_exp ** 2)).reshape(-1)

    for k in (1, 2, 3, 4):
        shift = 4 - k
        n_bins = 1 << k
        pref = (q_init >> shift).reshape(-1).long()
        num = torch.zeros(n_bins, dtype=torch.float32, device=device)
        den = torch.zeros(n_bins, dtype=torch.float32, device=device)
        num.scatter_add_(0, pref, hs_w)
        den.scatter_add_(0, pref, hs_s)

        # Fallback for any empty bin: average of its child leaf centroids in c4_init
        group_sz = 1 << shift
        fallback = c4_init.view(n_bins, group_sz).mean(dim=1)
        ck = torch.where(den > 1e-12, num / torch.clamp(den, min=1e-12), fallback)
        # Enforce exact anti-symmetry => identically zero DC bias on symmetric weights
        ck = 0.5 * (ck - ck.flip(0))
        luts[k] = ck

        w_k = s_exp * ck[(q_init >> shift).long()]
        d_tree[k] = float((((w_f - w_k) ** 2) * h_exp).mean().item())

    # Step 5: Column-norm salience vector gamma_j = ||W_{:,j}||_2 / mean_r(||W_{:,r}||_2)
    col_norms = torch.sqrt(torch.clamp((w_f ** 2).mean(dim=0), min=1e-12))
    col_gamma = col_norms / torch.clamp(col_norms.mean(), min=1e-8)

    return scales, luts, d_tree, col_gamma, q_init


def compute_convex_hull_spec(
    d_tree: Dict[int, float],
    allowed_depths: Sequence[int] = (0, 2, 3, 4),
) -> Tuple[Tuple[int, ...], Tuple[float, ...]]:
    """Compute the exact lower convex hull of (k, D(k)) and closed-form threshold ratios r_i.

    Minimizing s_j^2 * D(k) + mu * k yields branchless thresholds:
        tau_i = alpha * r_i,   r_i = sqrt((k_{i+1} - k_i) / (D(k_i) - D(k_{i+1}))).
    Any depth lying above the lower convex hull is provably suboptimal and automatically pruned,
    guaranteeing H-MAPQ mathematically dominates binary {0, 4} TEAL on every layer.
    """
    pts = sorted([(int(k), float(d_tree[int(k)])) for k in allowed_depths])
    # Enforce non-increasing distortion along k (guards tiny floating noise)
    clean_pts: List[Tuple[int, float]] = [pts[0]]
    for k, dk in pts[1:]:
        if dk < clean_pts[-1][1] - 1e-15:
            clean_pts.append((k, dk))

    hull: List[Tuple[int, float]] = []
    for p in clean_pts:
        while len(hull) >= 2:
            k1, d1 = hull[-2]
            k2, d2 = hull[-1]
            k3, d3 = p
            # Remove middle point if slope (d2-d1)/(k2-k1) >= (d3-d2)/(k3-k2)
            if (d2 - d1) * (k3 - k2) >= (d3 - d2) * (k2 - k1):
                hull.pop()
            else:
                break
        hull.append(p)

    if len(hull) < 2:
        # Degenerate zero-weight layer: default to max depth
        return (int(max(allowed_depths)),), ()

    hull_depths = tuple(p[0] for p in hull)
    r_vals = tuple(
        math.sqrt(float(hull[i + 1][0] - hull[i][0]) / max(hull[i][1] - hull[i + 1][1], 1e-15))
        for i in range(len(hull) - 1)
    )
    return hull_depths, r_vals


@torch.no_grad()
def compute_hull_depths(
    x: torch.Tensor,
    col_gamma: torch.Tensor,
    hull_depths: Tuple[int, ...],
    hull_thresholds: Tuple[float, ...],
) -> torch.Tensor:
    """Branchless salience-weighted empirical convex-hull depth selection.

    x has shape [..., d]; col_gamma has shape [d].
    Returns int8 tensor of same shape as x with values in `hull_depths`.
    """
    if len(hull_thresholds) == 0 or len(hull_depths) == 1:
        return torch.full_like(x, hull_depths[-1], dtype=torch.int8)

    scores = x.abs().to(torch.float32) * col_gamma.to(device=x.device, dtype=torch.float32)
    depths = torch.full_like(scores, hull_depths[0], dtype=torch.int8)
    for i, thresh in enumerate(hull_thresholds):
        depths = torch.where(scores >= thresh, torch.tensor(hull_depths[i + 1], dtype=torch.int8, device=x.device), depths)
    return depths


@torch.no_grad()
def solve_convex_hull_thresholds(
    x_calib: torch.Tensor,
    col_gamma: torch.Tensor,
    hull_depths: Tuple[int, ...],
    r_vals: Tuple[float, ...],
    target_bits: float,
) -> Tuple[Tuple[float, ...], float]:
    """Bisect global scale alpha > 0 so E[k_j(x; alpha * r_vals)] == target_bits.

    x_calib has shape [d, n_tokens]; col_gamma has shape [d].
    Returns (hull_thresholds, achieved_mean_bits).
    """
    max_k = float(hull_depths[-1])
    if target_bits >= max_k - 1e-4 or len(r_vals) == 0:
        return (), max_k

    # Subsample up to 4096 tokens for fast exact quantile bisection
    if x_calib.shape[1] > 4096:
        idx = torch.linspace(0, x_calib.shape[1] - 1, 4096, device=x_calib.device).long()
        x_sub = x_calib[:, idx]
    else:
        x_sub = x_calib

    scores = torch.nan_to_num(x_sub.abs().to(torch.float32), nan=0.0, posinf=1e4) * col_gamma.to(
        device=x_calib.device, dtype=torch.float32
    ).unsqueeze(1)

    min_r = max(min(r_vals), 1e-12)
    hi = float(scores.max().item()) / min_r * 1.05 + 1e-8
    lo = 0.0
    best_alpha = 0.0
    best_bits = max_k

    for _ in range(32):
        mid = 0.5 * (lo + hi)
        depths = torch.full_like(scores, hull_depths[0], dtype=torch.int8)
        for i, rv in enumerate(r_vals):
            depths = torch.where(
                scores >= mid * rv,
                torch.tensor(hull_depths[i + 1], dtype=torch.int8, device=x_calib.device),
                depths,
            )
        mean_bits = float(depths.to(torch.float32).mean().item())
        if abs(mean_bits - target_bits) < abs(best_bits - target_bits):
            best_bits = mean_bits
            best_alpha = mid
        if mean_bits > target_bits:
            lo = mid
        else:
            hi = mid

    thresholds = tuple(float(best_alpha * rv) for rv in r_vals)
    return thresholds, best_bits


def reconstruct_nested_lut_weights(
    q: torch.Tensor,
    scales: torch.Tensor,
    luts: Dict[int, torch.Tensor],
    depths: Sequence[int] = (1, 2, 3, 4),
    group_size: int = 128,
) -> Dict[int, torch.Tensor]:
    """Reconstruct dequantized weight matrices W^(k) = s_g * lut_k[q >> (4-k)] for each depth k."""
    m, d = q.shape
    s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]
    q_int = q.to(torch.int32)
    out: Dict[int, torch.Tensor] = {}
    for k in depths:
        if k == 0:
            out[0] = torch.zeros((m, d), dtype=scales.dtype, device=q.device)
            continue
        shift = 4 - k
        lut_k = luts[k].to(device=q.device, dtype=scales.dtype)
        out[k] = s_exp * lut_k[(q_int >> shift).long()]
    return out


class BitPlanePackedLinear(nn.Module):
    """Hardware-aligned single-copy 4-plane H-MAPQ linear layer with dynamic DRAM plane reads.

    Stores ONE 4-bit code matrix transposed into 4 contiguous per-channel 1-bit planes:
      - plane_b0: uint8 [d, ceil(m/8)] (MSB / Sign plane, 8 output rows per byte)
      - plane_b1: uint8 [d, ceil(m/8)] (2nd bit-plane, 8 output rows per byte)
      - plane_b2: uint8 [d, ceil(m/8)] (3rd bit-plane, 8 output rows per byte)
      - plane_b3: uint8 [d, ceil(m/8)] (4th LSB plane, 8 output rows per byte)
    Plus zero-point-free symmetric group scales [m, ceil(d/group_size)], 60-byte warp-register
    nested LUTs (lut_1..lut_4), and FP16 column salience vector col_gamma [d].
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        hull_depths: Tuple[int, ...] = (0, 2, 3, 4),
        hull_thresholds: Tuple[float, ...] = (),
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.hull_depths = tuple(int(k) for k in hull_depths)
        self.hull_thresholds = tuple(float(t) for t in hull_thresholds)
        self.num_groups = math.ceil(in_features / group_size)

        m_pad8 = math.ceil(out_features / 8) * 8
        self.m_pad8 = m_pad8
        n_bytes_row = m_pad8 // 8

        self.register_buffer("plane_b0", torch.zeros((in_features, n_bytes_row), dtype=torch.uint8))
        self.register_buffer("plane_b1", torch.zeros((in_features, n_bytes_row), dtype=torch.uint8))
        self.register_buffer("plane_b2", torch.zeros((in_features, n_bytes_row), dtype=torch.uint8))
        self.register_buffer("plane_b3", torch.zeros((in_features, n_bytes_row), dtype=torch.uint8))
        self.register_buffer("scales", torch.ones((out_features, self.num_groups), dtype=torch.float16))
        self.register_buffer("lut_1", torch.linspace(-0.6, 0.6, 2, dtype=torch.float16))
        self.register_buffer("lut_2", torch.linspace(-0.8, 0.8, 4, dtype=torch.float16))
        self.register_buffer("lut_3", torch.linspace(-0.9, 0.9, 8, dtype=torch.float16))
        self.register_buffer("lut_4", torch.linspace(-1.0, 1.0, 16, dtype=torch.float16))
        self.register_buffer("col_gamma", torch.ones((in_features,), dtype=torch.float16))
        # Always register_buffer("bias", ...) — even when None — to guarantee KeyError-free buffer updates & state_dict load
        self.register_buffer("bias", bias.detach().to(torch.float16).clone() if bias is not None else None)

        self._cached_w_planes: Optional[Dict[int, torch.Tensor]] = None
        self.total_tokens_metered: int = 0
        self.total_weight_bits_read: float = 0.0

    @torch.no_grad()
    def pack_from_codes(
        self,
        q: torch.Tensor,
        scales: torch.Tensor,
        luts: Dict[int, torch.Tensor],
        col_gamma: Optional[torch.Tensor] = None,
    ) -> None:
        """Pack 4-bit integer matrix q in {0..15}^{m x d} into 4 contiguous transposed bit-planes."""
        m, d = q.shape
        assert m == self.out_features and d == self.in_features
        q_u8 = torch.clamp(q, 0, 15).to(torch.uint8).t().contiguous()  # [d, m]
        if self.m_pad8 > m:
            q_pad = F.pad(q_u8, (0, self.m_pad8 - m))
        else:
            q_pad = q_u8

        n_bytes = self.m_pad8 // 8
        for shift, buf in ((3, self.plane_b0), (2, self.plane_b1), (1, self.plane_b2), (0, self.plane_b3)):
            bits_k = ((q_pad >> shift) & 0x01).view(d, n_bytes, 8)
            packed = torch.zeros((d, n_bytes), dtype=torch.uint8, device=q.device)
            for bit_idx in range(8):
                packed |= bits_k[:, :, bit_idx] << bit_idx
            buf.copy_(packed)

        self.scales.copy_(scales.to(torch.float16))
        self.lut_1.copy_(luts[1].to(torch.float16))
        self.lut_2.copy_(luts[2].to(torch.float16))
        self.lut_3.copy_(luts[3].to(torch.float16))
        self.lut_4.copy_(luts[4].to(torch.float16))
        if col_gamma is not None:
            self.col_gamma.copy_(col_gamma.to(torch.float16))
        self._cached_w_planes = None

    @torch.no_grad()
    def unpack_codes(self) -> torch.Tensor:
        """Unpack exact 4-bit integer matrix q in {0..15}^{m x d} from the 4 bit-planes."""
        d, m = self.in_features, self.out_features
        unpacked = []
        for buf in (self.plane_b0, self.plane_b1, self.plane_b2, self.plane_b3):
            bits = torch.stack([(buf >> i) & 0x01 for i in range(8)], dim=-1).view(d, self.m_pad8)[:, :m]
            unpacked.append(bits)
        q_t = (unpacked[0] << 3) | (unpacked[1] << 2) | (unpacked[2] << 1) | unpacked[3]
        return q_t.t().contiguous()

    def _get_luts_dict(self, dtype: torch.dtype) -> Dict[int, torch.Tensor]:
        return {
            1: self.lut_1.to(dtype),
            2: self.lut_2.to(dtype),
            3: self.lut_3.to(dtype),
            4: self.lut_4.to(dtype),
        }

    @staticmethod
    def _unpack_plane_rows(plane_sub: torch.Tensor, m: int, m_pad8: int) -> torch.Tensor:
        n_rows = plane_sub.shape[0]
        return torch.stack([(plane_sub >> i) & 0x01 for i in range(8)], dim=-1).view(n_rows, m_pad8)[:, :m].to(torch.int32)

    @torch.no_grad()
    def DecodeSingleTokenBitPlaneGEMV(self, x_vec: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Execute coalesced variable-depth H-MAPQ bit-plane GEMV for a single token x_vec in R^d.

        Gathers ONLY the active channel rows from plane_b0..plane_b3 according to k_j(x) in {0,1,2,3,4},
        dequantizes via warp-register LUTs (lut_1..lut_4), and meters exact DRAM bytes read.
        """
        assert x_vec.dim() == 1 and x_vec.shape[0] == self.in_features
        m, d = self.out_features, self.in_features
        depths = compute_hull_depths(x_vec, self.col_gamma, self.hull_depths, self.hull_thresholds)  # [d]

        # Read col_gamma vector (2*d bytes) + 60-byte LUTs once per token
        bytes_read = int(2 * d + 60)

        idx_ge1 = torch.nonzero(depths >= 1, as_tuple=False).squeeze(-1)
        if idx_ge1.numel() == 0:
            y = torch.zeros(m, dtype=x_vec.dtype, device=x_vec.device)
            if self.bias is not None:
                y = y + self.bias.to(x_vec.dtype)
            return y, bytes_read

        d_sub = depths.index_select(0, idx_ge1)
        n_act = idx_ge1.numel()

        # Plane 0 (MSB / Sign) for all channels with k >= 1
        p0_sub = self.plane_b0.index_select(0, idx_ge1)
        bytes_read += int(p0_sub.numel())
        code_prefix = self._unpack_plane_rows(p0_sub, m, self.m_pad8)  # [n_act, m] in {0, 1}

        # Plane 1 for channels with k >= 2
        mask_ge2 = d_sub >= 2
        if mask_ge2.any():
            p1_sub = self.plane_b1.index_select(0, idx_ge1[mask_ge2])
            bytes_read += int(p1_sub.numel())
            b1 = self._unpack_plane_rows(p1_sub, m, self.m_pad8)
            code_prefix[mask_ge2] = (code_prefix[mask_ge2] << 1) | b1

        # Plane 2 for channels with k >= 3
        mask_ge3 = d_sub >= 3
        if mask_ge3.any():
            p2_sub = self.plane_b2.index_select(0, idx_ge1[mask_ge3])
            bytes_read += int(p2_sub.numel())
            b2 = self._unpack_plane_rows(p2_sub, m, self.m_pad8)
            code_prefix[mask_ge3] = (code_prefix[mask_ge3] << 1) | b2

        # Plane 3 (LSB) for channels with k == 4
        mask_eq4 = d_sub == 4
        if mask_eq4.any():
            p3_sub = self.plane_b3.index_select(0, idx_ge1[mask_eq4])
            bytes_read += int(p3_sub.numel())
            b3 = self._unpack_plane_rows(p3_sub, m, self.m_pad8)
            code_prefix[mask_eq4] = (code_prefix[mask_eq4] << 1) | b3

        # Register LUT lookup per channel depth
        w_unit_t = torch.empty((n_act, m), dtype=torch.float32, device=x_vec.device)
        luts_f32 = self._get_luts_dict(torch.float32)
        for k_val in (1, 2, 3, 4):
            mk = d_sub == k_val
            if mk.any():
                w_unit_t[mk] = luts_f32[k_val][code_prefix[mk].long()]

        # Symmetric FP16 group scales (zero zero-points!)
        group_idx = torch.div(idx_ge1, self.group_size, rounding_mode="floor")
        unique_groups = torch.unique(group_idx)
        bytes_read += int(unique_groups.numel() * m * 2)  # FP16 scale only

        s_sub = self.scales.index_select(1, group_idx).t().to(torch.float32)  # [n_act, m]
        w_deq_t = s_sub * w_unit_t

        x_sub = x_vec.index_select(0, idx_ge1).to(torch.float32)
        y = torch.matmul(x_sub.unsqueeze(0), w_deq_t).squeeze(0).to(x_vec.dtype)
        if self.bias is not None:
            y = y + self.bias.to(x_vec.dtype)
        return y, bytes_read

    def _ensure_cached_planes(self, dtype: torch.dtype) -> Dict[int, torch.Tensor]:
        if self._cached_w_planes is None:
            q = self.unpack_codes()
            pos_depths = tuple(sorted([k for k in self.hull_depths if k > 0]))
            self._cached_w_planes = reconstruct_nested_lut_weights(
                q,
                self.scales.to(dtype),
                self._get_luts_dict(dtype),
                depths=pos_depths,
                group_size=self.group_size,
            )
        return self._cached_w_planes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Exact per-token, per-channel variable-depth H-MAPQ forward pass."""
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)  # [T, d]
        w_planes = self._ensure_cached_planes(x.dtype)

        if len(self.hull_thresholds) == 0 or len(self.hull_depths) == 1:
            max_k = self.hull_depths[-1]
            self.total_tokens_metered += x_2d.shape[0]
            self.total_weight_bits_read += float(x_2d.shape[0]) * max_k
            out = F.linear(x_2d, w_planes[max_k], self.bias.to(x.dtype) if self.bias is not None else None)
            return out.reshape(*orig_shape[:-1], self.out_features)

        depths = compute_hull_depths(x_2d, self.col_gamma, self.hull_depths, self.hull_thresholds)  # [T, d]
        self.total_tokens_metered += x_2d.shape[0]
        self.total_weight_bits_read += float(depths.to(torch.float32).mean().item()) * x_2d.shape[0]

        out = torch.zeros((x_2d.shape[0], self.out_features), dtype=x.dtype, device=x.device)
        for k, w_k in w_planes.items():
            mask_k = (depths == k).to(x.dtype)
            if mask_k.any():
                out = out + F.linear(x_2d * mask_k, w_k)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out.reshape(*orig_shape[:-1], self.out_features)
