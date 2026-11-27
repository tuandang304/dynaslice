"""Faithful WINA (ICLR 2026, arXiv:2505.19427) External Baseline Implementation.

Implements:
  1. WINASparseW4Linear: Weight-informed Top-K neuron activation gating (|x_j| * ||W_{:,j}||_2)
     paired with 4-bit GPTQ* (actorder=True, mse_search=True).
  2. apply_wina_tensor_transform: Exact RMSNorm-invariant sequential SVD orthogonal transformation
     (Q_k = V_k, Q_gate = V_gate) with residual shortcut rotations attn_shortcut_Q & mlp_shortcut_Q
     matching microsoft/wina/utils/tensor_transform.py + wina/decoder_layer.py (with tie_word_embeddings
     untied cleanly and verified numerically before sparsification).
  3. allocate_wina_lagrangian_budgets_streaming: Scale-invariant streaming RD-Lagrangian allocation
     matching DynaSlice-6b-v2 & Custom-Composite priors for an even stronger WINA+RD control.
"""

from __future__ import annotations

import math
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class WINASparseW4Linear(nn.Module):
    """WINA (ICLR 2026) Weight-Informed Top-K Sparse Activation + 4-bit GPTQ* Linear Layer."""

    def __init__(
        self,
        w_hat: torch.Tensor,
        col_norms: torch.Tensor,
        keep_frac: float,
        bias: Optional[torch.Tensor] = None,
        extra_shortcut_bits_per_wt: float = 0.0,
    ):
        super().__init__()
        m, d = w_hat.shape
        self.in_features = int(d)
        self.out_features = int(m)
        self.keep_frac = float(max(0.0, min(1.0, keep_frac)))
        self.extra_shortcut_bits_per_wt = float(extra_shortcut_bits_per_wt)
        self.register_buffer("w_hat", w_hat.to(torch.float16).contiguous())
        self.register_buffer("col_norms", col_norms.to(torch.float16).contiguous())
        self.register_buffer("bias", bias.detach().to(torch.float16).clone() if bias is not None else None)
        self.total_tokens_metered = 0
        self.total_weight_bits_read = 0.0
        self._gpu_bits_read: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        T, d = x_2d.shape
        k_keep = max(1, min(d, int(round(self.keep_frac * d))))
        eff_raw_b = 4.0 * float(k_keep) / float(d)
        self.total_tokens_metered += T
        self.total_weight_bits_read += eff_raw_b * T

        w_use = self.w_hat.to(x.dtype)
        b_use = self.bias.to(x.dtype) if self.bias is not None else None
        if k_keep >= d:
            out = F.linear(x_2d, w_use, b_use)
            return out.reshape(*orig_shape[:-1], self.out_features)

        norms = self.col_norms.to(device=x.device, dtype=torch.float32).unsqueeze(0)

        def _run_chunk(xc: torch.Tensor) -> torch.Tensor:
            scores = xc.abs().to(torch.float32) * norms
            _, top_idx = torch.topk(scores, k_keep, dim=-1, sorted=False)
            mask = torch.zeros_like(xc)
            mask.scatter_(1, top_idx, 1.0)
            return F.linear(xc * mask, w_use, b_use)

        chunk_t = 2048
        if T <= chunk_t:
            out = _run_chunk(x_2d)
        else:
            out = torch.cat([_run_chunk(x_2d[t0 : t0 + chunk_t]) for t0 in range(0, T, chunk_t)], dim=0)
        return out.reshape(*orig_shape[:-1], self.out_features)


def _fuse_rmsnorm_into_linears(rmsnorm: nn.Module, linears: Sequence[nn.Linear]) -> None:
    """Fold RMSNorm scale gamma into downstream linear weights so RMSNorm becomes orthogonal-invariant."""
    gamma = rmsnorm.weight.detach().to(torch.float64)
    for lin in linears:
        dt = lin.weight.dtype
        w64 = lin.weight.detach().to(torch.float64)
        lin.weight.data.copy_((w64 * gamma.unsqueeze(0)).to(dt))
    rmsnorm.weight.data.fill_(1.0)


def _wina_decoder_forward_with_shortcuts(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Any] = None,
    past_key_values: Optional[Any] = None,
    output_attentions: Optional[bool] = False,
    use_cache: Optional[bool] = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
):
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    # Support both transformers v4 (past_key_value) and v5 (past_key_values) signatures cleanly
    attn_kw = dict(kwargs)
    if past_key_values is not None:
        attn_kw["past_key_values"] = past_key_values
    elif past_key_value is not None:
        attn_kw["past_key_value"] = past_key_value

    attn_out = self.self_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        position_ids=position_ids,
        output_attentions=output_attentions,
        use_cache=use_cache,
        cache_position=cache_position,
        position_embeddings=position_embeddings,
        **attn_kw,
    )
    hidden_states = attn_out[0] if isinstance(attn_out, tuple) else attn_out

    if getattr(self, "attn_shortcut_Q", None) is not None:
        q_a = self.attn_shortcut_Q.to(device=residual.device, dtype=residual.dtype)
        hidden_states = torch.matmul(residual, q_a) + hidden_states
    else:
        hidden_states = residual + hidden_states

    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)

    if getattr(self, "mlp_shortcut_Q", None) is not None:
        q_m = self.mlp_shortcut_Q.to(device=residual.device, dtype=residual.dtype)
        hidden_states = torch.matmul(residual, q_m) + hidden_states
    else:
        hidden_states = residual + hidden_states

    if getattr(self, "_wina_return_tuple", False):
        if isinstance(attn_out, tuple):
            return (hidden_states,) + attn_out[1:] if output_attentions else (hidden_states,)
        return (hidden_states,)
    return hidden_states


@torch.no_grad()
def apply_wina_tensor_transform(model: nn.Module, device: torch.device) -> Dict[str, float]:
    """Apply exact RMSNorm-invariant sequential SVD orthogonal transform (WINA --transform).

    Returns telemetry including exact functional equivalence check and extra shortcut-Q read bits/weight.
    """
    model.eval()
    # Probe original decoder return type (Tensor in transformers v5 vs tuple in v4) & logits BEFORE transform
    probe_ids = torch.tensor([[1, 42, 128, 256, 512]], dtype=torch.long, device=device)
    _blk_returns_tuple = [False]

    def _detect_ret(_m, _inp, out):
        _blk_returns_tuple[0] = isinstance(out, tuple)

    h_det = model.model.layers[0].register_forward_hook(_detect_ret)
    logits_before = model(probe_ids, use_cache=False).logits.detach().to(torch.float32)
    h_det.remove()

    # Untie lm_head from embed_tokens so embed_tokens rotates by Q_0 and lm_head rotates by Q_L!
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())

    layers = model.model.layers
    # Step 1: Fold RMSNorm weights into adjacent projections (exact for RMSNorm, NO mean subtraction!)
    for blk in layers:
        _fuse_rmsnorm_into_linears(
            blk.input_layernorm,
            [blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj],
        )
        _fuse_rmsnorm_into_linears(
            blk.post_attention_layernorm,
            [blk.mlp.gate_proj, blk.mlp.up_proj],
        )
    _fuse_rmsnorm_into_linears(model.model.norm, [model.lm_head])

    def _svd_v(w_mat: torch.Tensor) -> torch.Tensor:
        _, _, vh = torch.linalg.svd(w_mat.detach().to(device=device, dtype=torch.float64), full_matrices=True)
        return vh.t().contiguous()  # [D, D] orthogonal

    dt_model = model.model.embed_tokens.weight.dtype
    q_cur = _svd_v(layers[0].self_attn.k_proj.weight)

    # Rotate embed_tokens: E' = E @ Q_0
    emb_w = model.model.embed_tokens.weight.detach().to(device=device, dtype=torch.float64)
    model.model.embed_tokens.weight.data.copy_(torch.matmul(emb_w, q_cur).to(dtype=dt_model))

    shortcut_elems = 0
    quant_elems = 0
    n_blocks = len(layers)
    for idx, blk in enumerate(layers):
        for lin in (
            blk.self_attn.q_proj,
            blk.self_attn.k_proj,
            blk.self_attn.v_proj,
            blk.self_attn.o_proj,
            blk.mlp.gate_proj,
            blk.mlp.up_proj,
            blk.mlp.down_proj,
        ):
            quant_elems += lin.weight.numel()

        q_attn_in = q_cur
        # Right-rotate Q, K, V by q_attn_in
        for lin in (blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj):
            w64 = lin.weight.detach().to(device=device, dtype=torch.float64)
            lin.weight.data.copy_(torch.matmul(w64, q_attn_in).to(dtype=dt_model))

        # Compute Q_gate from gate_proj
        q_gate = _svd_v(blk.mlp.gate_proj.weight)
        attn_sc = torch.matmul(q_attn_in.t(), q_gate).to(dtype=dt_model)
        blk.register_buffer("attn_shortcut_Q", attn_sc)
        shortcut_elems += attn_sc.numel()

        # Left-rotate o_proj (and bias) by q_gate^T
        wo64 = blk.self_attn.o_proj.weight.detach().to(device=device, dtype=torch.float64)
        blk.self_attn.o_proj.weight.data.copy_(torch.matmul(q_gate.t(), wo64).to(dtype=dt_model))
        if blk.self_attn.o_proj.bias is not None:
            bo64 = blk.self_attn.o_proj.bias.detach().to(device=device, dtype=torch.float64)
            blk.self_attn.o_proj.bias.data.copy_(torch.matmul(q_gate.t(), bo64).to(dtype=dt_model))

        # Right-rotate gate_proj & up_proj by q_gate
        for lin in (blk.mlp.gate_proj, blk.mlp.up_proj):
            w64 = lin.weight.detach().to(device=device, dtype=torch.float64)
            lin.weight.data.copy_(torch.matmul(w64, q_gate).to(dtype=dt_model))

        # Next block's Q_k (or keep q_gate on final block)
        if idx < n_blocks - 1:
            q_next = _svd_v(layers[idx + 1].self_attn.k_proj.weight)
            mlp_sc = torch.matmul(q_gate.t(), q_next).to(dtype=dt_model)
            blk.register_buffer("mlp_shortcut_Q", mlp_sc)
            shortcut_elems += mlp_sc.numel()
        else:
            q_next = q_gate
            blk.mlp_shortcut_Q = None

        # Left-rotate down_proj (and bias) by q_next^T
        wd64 = blk.mlp.down_proj.weight.detach().to(device=device, dtype=torch.float64)
        blk.mlp.down_proj.weight.data.copy_(torch.matmul(q_next.t(), wd64).to(dtype=dt_model))
        if blk.mlp.down_proj.bias is not None:
            bd64 = blk.mlp.down_proj.bias.detach().to(device=device, dtype=torch.float64)
            blk.mlp.down_proj.bias.data.copy_(torch.matmul(q_next.t(), bd64).to(dtype=dt_model))

        blk._wina_return_tuple = _blk_returns_tuple[0]
        blk.forward = types.MethodType(_wina_decoder_forward_with_shortcuts, blk)
        q_cur = q_next

    # Right-rotate lm_head by final q_cur
    wh64 = model.lm_head.weight.detach().to(device=device, dtype=torch.float64)
    model.lm_head.weight.data.copy_(torch.matmul(wh64, q_cur).to(dtype=dt_model))

    logits_after = model(probe_ids, use_cache=False).logits.detach().to(torch.float32)
    max_logit_diff = float((logits_before - logits_after).abs().max().item())
    rel_logit_l2 = float(
        torch.norm(logits_before - logits_after).item() / max(float(torch.norm(logits_before).item()), 1e-8)
    )
    # Exact FP16 shortcut rotation overhead amortized per quantized linear weight (per SpAx p.14!)
    shortcut_fp16_bits_per_wt = (16.0 * float(shortcut_elems)) / float(max(quant_elems, 1))
    print(
        f"[wina_transform] max_logit_diff={max_logit_diff:.5f} rel_l2={rel_logit_l2:.6f} "
        f"shortcut_fp16_bits_per_wt={shortcut_fp16_bits_per_wt:.4f}",
        flush=True,
    )
    assert rel_logit_l2 < 5e-2, f"WINA tensor_transform broke functional equivalence! rel_l2={rel_logit_l2}"
    return {
        "wina_transform_max_diff": round(max_logit_diff, 5),
        "wina_transform_rel_l2": round(rel_logit_l2, 6),
        "wina_shortcut_fp16_bits_per_wt": round(shortcut_fp16_bits_per_wt, 4),
    }


@torch.no_grad()
def allocate_wina_lagrangian_budgets_streaming(
    model: nn.Module,
    calib_seqs: torch.Tensor,
    device: torch.device,
    target_global_bits: float = 2.50,
    group_size: int = 128,
    max_tokens: int = 640,
) -> Dict[str, float]:
    """Scale-invariant streaming RD-Lagrangian allocation for WINA Top-K + W4 (exact DynaSlice priors)."""
    from mapq.dynaslice6 import _build_rd_candidate_grid, _solve_rd_lagrangian_bisect
    from mapq.solvers import compute_group_scales_zeros

    model.eval()
    layers = model.model.layers
    n_blocks = len(layers)
    candidate_bits = _build_rd_candidate_grid(target_global_bits, None, None)

    n_seq = min(2, calib_seqs.shape[0])
    sub_seqs = calib_seqs[:n_seq].to(device)
    block_inps: List[torch.Tensor] = []
    block_kwargs_list: List[Dict[str, Any]] = []
    use_fast = True

    class _StopWina(Exception):
        pass

    def _catch(_mod, args, kwargs):
        kw = {k: v for k, v in kwargs.items()}
        inp_h = args[0].detach() if len(args) > 0 else kw.pop("hidden_states").detach()
        block_inps.append(inp_h)
        block_kwargs_list.append(kw)
        raise _StopWina()

    try:
        hc = layers[0].register_forward_pre_hook(_catch, with_kwargs=True)
        for s_i in range(n_seq):
            try:
                _ = model(sub_seqs[s_i : s_i + 1], use_cache=False)
            except _StopWina:
                pass
        hc.remove()
        if len(block_inps) != n_seq:
            use_fast = False
    except Exception:
        use_fast = False

    layer_curves: Dict[str, List[Tuple[float, float]]] = {}
    layer_numel: Dict[str, int] = {}

    for b_idx, block in enumerate(layers):
        lin_dict = {k: m for k, m in block.named_modules() if isinstance(m, nn.Linear)}
        captured: Dict[str, List[torch.Tensor]] = {k: [] for k in lin_dict}
        handles = []

        def make_hk(kn: str):
            def hk(_m, inp, _out):
                cur = sum(t.shape[0] for t in captured[kn])
                if cur < max_tokens:
                    captured[kn].append(inp[0].detach().reshape(-1, inp[0].shape[-1])[: max_tokens - cur])
            return hk

        for kn, lm in lin_dict.items():
            handles.append(lm.register_forward_hook(make_hk(kn)))

        next_inps = []
        if use_fast:
            for s_i in range(n_seq):
                ob = block(block_inps[s_i], **block_kwargs_list[s_i])
                next_inps.append((ob[0] if isinstance(ob, tuple) else ob).detach())
            block_inps = next_inps
        else:
            for s_i in range(n_seq):
                _ = model(sub_seqs[s_i : s_i + 1], use_cache=False)
        for h in handles:
            h.remove()

        for kn, lm in lin_dict.items():
            full_name = f"layers.{b_idx}.{kn}"
            w_f = lm.weight.detach().to(device=device, dtype=torch.float32)
            x_f = torch.cat(captured[kn], dim=0)[:max_tokens].to(device=device, dtype=torch.float32)  # [T, D]
            m, d = w_f.shape
            layer_numel[full_name] = m * d
            y_fp = F.linear(x_f, w_f)
            y_norm_sq = float((y_fp ** 2).mean().item()) + 1e-6

            scales, zeros = compute_group_scales_zeros(w_f, bits=4, group_size=group_size, mse_search=False)
            s_exp = scales.repeat_interleave(group_size, dim=1)[:, :d]
            z_exp = zeros.repeat_interleave(group_size, dim=1)[:, :d]
            q_ref = torch.clamp(torch.round(w_f / s_exp + z_exp), 0.0, 15.0)
            w_rtn = s_exp * (q_ref - z_exp)
            col_norms = torch.norm(w_rtn, dim=0).unsqueeze(0)  # [1, D]
            scores = x_f.abs() * col_norms
            _, order = torch.sort(scores, dim=-1, descending=True)

            is_kv = (".k_proj" in full_name or ".v_proj" in full_name)
            is_edge = (b_idx == 0 or b_idx == n_blocks - 1)
            sens_w = (2.0 if is_kv else 1.0) * (1.30 if is_edge else 1.0)

            pts: List[Tuple[float, float]] = []
            for bc in candidate_bits:
                kf = max(0.05, min(1.0, float(bc) / 4.0))
                k_keep = max(1, min(d, int(round(kf * d))))
                b_ach = 4.0 * float(k_keep) / float(d)
                mask = torch.zeros_like(x_f)
                mask.scatter_(1, order[:, :k_keep], 1.0)
                y_hat = F.linear(x_f * mask, w_rtn)
                rel_mse = float(((y_fp - y_hat) ** 2).mean().item()) / y_norm_sq
                pts.append((b_ach, rel_mse * sens_w))
            layer_curves[full_name] = pts
        del captured

    return _solve_rd_lagrangian_bisect(layer_curves, layer_numel, target_global_bits)
