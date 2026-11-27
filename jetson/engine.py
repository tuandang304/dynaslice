"""Batch-1 decode engine with real packed weights: custom CUDA GEMVs + glue kernels, one CUDA graph per token."""

import importlib
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

PROJS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
_EXT = None


def load_ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        src = (Path(__file__).parent / "kernels.cu").read_text()
        decl = """
void embed(torch::Tensor emb, torch::Tensor tok, torch::Tensor h);
void rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps);
void finalize(torch::Tensor acc, torch::Tensor bias, torch::Tensor out, int64_t residual);
void finalize_logits(torch::Tensor acc, torch::Tensor out);
void silu_mul(torch::Tensor g, torch::Tensor u, torch::Tensor out);
void rope_kv(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor pos,
             torch::Tensor kc, torch::Tensor vc, int64_t nh, int64_t nkv, int64_t hd, int64_t Lmax);
void attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pos, torch::Tensor out, int64_t nkv, int64_t hd,
          int64_t grp, int64_t Lmax, double scale);
void gemv_f16(torch::Tensor W, torch::Tensor x, torch::Tensor acc);
void gemv_w4(torch::Tensor Q, torch::Tensor S, torch::Tensor Z, torch::Tensor x, torch::Tensor acc);
void prologue_ds(torch::Tensor x, torch::Tensor perm, torch::Tensor ieq, torch::Tensor gam, torch::Tensor th, torch::Tensor hd,
                 int64_t nth, int64_t n_heavy, torch::Tensor lj, torch::Tensor lx, torch::Tensor ld, torch::Tensor cnt,
                 torch::Tensor meter);
void prologue_teal(torch::Tensor x, double tau, torch::Tensor lj, torch::Tensor lx, torch::Tensor ld, torch::Tensor cnt,
                   torch::Tensor meter);
void gemv_cm(int64_t mode, torch::Tensor lj, torch::Tensor lx, torch::Tensor ld, torch::Tensor cnt, torch::Tensor p0,
             torch::Tensor p1, torch::Tensor p2, torch::Tensor p3, torch::Tensor S, torch::Tensor Z, torch::Tensor luts,
             torch::Tensor acc, int64_t M, int64_t G, int64_t bx, int64_t by, int64_t gy);
"""
        fns = ["embed", "rmsnorm", "finalize", "finalize_logits", "silu_mul", "rope_kv", "attn", "gemv_f16", "gemv_w4",
               "prologue_ds", "prologue_teal", "gemv_cm"]
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.7")
        _EXT = load_inline(name="dynaslice_e2e_v19", cpp_sources=decl, cuda_sources=src, functions=fns,
                           extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
    return _EXT


_EMPTY: Dict[str, torch.Tensor] = {}


def empty(dtype=torch.uint8):
    key = str(dtype)
    if key not in _EMPTY:
        _EMPTY[key] = torch.empty(0, dtype=dtype, device="cuda")
    return _EMPTY[key]


class Proj:
    """One linear layer in its deployment format. kind: f16 | w4 (dense, row-major) | teal | ds."""

    def __init__(self, spec: Dict[str, Any], name: str):
        self.name, self.kind = name, spec["kind"]
        self.M, self.D = int(spec["M"]), int(spec["D"])
        b = spec.get("bias")
        self.bias = b.to("cuda", torch.float16).contiguous() if b is not None else empty(torch.float16)
        self.G = self.D // 128
        if self.kind == "f16":
            self.W = spec["W"].to("cuda", torch.float16).contiguous()
        elif self.kind in ("w4", "teal"):
            q = spec["q"]  # uint8 [M, D/2], col 2i in the low nibble
            S, Z = spec["S"].to(torch.float16), spec["Z"].to(torch.float16)
            # dense W4 runs the TEAL kernel with tau = 0 (every channel kept): one column-major kernel for both, as in v18
            codes = torch.stack([q & 15, q >> 4], dim=2).reshape(self.M, self.D)  # [M, D]
            ct = codes.t().contiguous()                                           # [D, M]
            self.Q = (ct[:, 0::2] | (ct[:, 1::2] << 4)).contiguous().cuda()      # [D, M/2]
            self.S, self.Z = S.t().contiguous().cuda(), Z.t().contiguous().cuda()  # [G, M]
            self.tau = float(spec["tau"]) if self.kind == "teal" else 0.0
        elif self.kind == "ds":
            for k in ("W_s2", "W_b2", "W_b3", "W_r2"):
                setattr(self, k, spec[k].contiguous().cuda())
            self.S = spec["scales"].to(torch.float16).contiguous().cuda()           # [G, M]
            self.luts = torch.cat([spec["lut2"], spec["lut4"], spec["lut_res"]]).float().cuda()
            self.perm = spec["perm"].to(torch.int32).cuda()
            self.ieq = spec["inv_eq_d"].to(torch.float16).cuda()
            self.gam = spec["col_gamma"].to(torch.float16).cuda()
            hd = [int(k) for k in spec["hull_depths"]]
            th = [float(t) for t in spec["hull_thresholds"]]
            assert set(hd) <= {0, 2, 4, 6}, f"{name}: kernel supports depths 0/2/4/6, got {hd}"
            self.nth = len(th) if len(hd) > 1 else 0
            self.hd_t = torch.tensor(hd + [0] * (5 - len(hd)), dtype=torch.int32, device="cuda")
            self.th_t = torch.tensor(th + [0.0] * (4 - len(th)), dtype=torch.float32, device="cuda")
            self.n_heavy = int(spec["n_heavy"])
        else:
            raise ValueError(self.kind)
        m16 = self.M // 16
        self.bx = min(64, m16)
        self.by = max(1, min(8, 256 // self.bx))
        gx = (m16 + self.bx - 1) // self.bx
        self.gy = max(1, min(self.G, (96 + gx - 1) // gx))

    def stored_bytes(self) -> int:
        if self.kind == "f16":
            return self.M * self.D * 2
        if self.kind in ("w4", "teal"):
            return self.M * self.D // 2 + 4 * self.M * self.G
        return sum(t.numel() for t in (self.W_s2, self.W_b2, self.W_b3, self.W_r2)) + 2 * self.M * self.G + 6 * self.D + 96

    def prologue(self, e: "Engine", x: torch.Tensor, meter: torch.Tensor):
        ext, sc = e.ext, e.scr
        if self.kind == "ds":
            ext.prologue_ds(x, self.perm, self.ieq, self.gam, self.th_t, self.hd_t, self.nth, self.n_heavy,
                            sc["lj"], sc["lx"], sc["ld"], sc["cnt"], meter)
        else:
            ext.prologue_teal(x, self.tau, sc["lj"], sc["lx"], sc["ld"], sc["cnt"], meter)

    def gemv(self, e: "Engine", x: torch.Tensor):
        ext, sc, acc = e.ext, e.scr, e.acc
        if self.kind == "f16":
            ext.gemv_f16(self.W, x, acc)
        elif self.kind in ("w4", "teal"):
            ext.gemv_cm(1, sc["lj"], sc["lx"], sc["ld"], sc["cnt"], self.Q, empty(), empty(), empty(), self.S, self.Z,
                        empty(torch.float32), acc, self.M, self.G, self.bx, self.by, self.gy)
        else:
            ext.gemv_cm(0, sc["lj"], sc["lx"], sc["ld"], sc["cnt"], self.W_s2, self.W_b2, self.W_b3, self.W_r2, self.S,
                        empty(torch.float16), self.luts, acc, self.M, self.G, self.bx, self.by, self.gy)


def rotary_tables(cfg, Lmax: int):
    mt = cfg.model_type
    mod = importlib.import_module(f"transformers.models.{mt}.modeling_{mt}")
    cls = getattr(mod, [n for n in dir(mod) if n.endswith("RotaryEmbedding")][0])
    rot = cls(config=cfg).to("cuda")  # transformers 5.x: no device kwarg
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    x = torch.zeros(1, Lmax, hd, dtype=torch.float16, device="cuda")
    cos, sin = rot(x, torch.arange(Lmax, device="cuda").unsqueeze(0))
    return cos[0].contiguous(), sin[0].contiguous()


class Engine:
    def __init__(self, cfg, tensors: Dict[str, torch.Tensor], layer_specs: List[Dict[str, Dict[str, Any]]],
                 head_spec: Dict[str, Any], Lmax: int):
        self.ext = load_ext()
        self.cfg, self.Lmax = cfg, Lmax
        self.D = cfg.hidden_size
        self.nh, self.nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or self.D // self.nh
        self.grp = self.nh // self.nkv
        self.eps = float(cfg.rms_norm_eps)
        self.I = cfg.intermediate_size
        self.V = int(head_spec["M"])
        dev = "cuda"
        self.emb = tensors["model.embed_tokens.weight"]
        self.norm_w = tensors["model.norm.weight"]
        self.layers = []
        for i, specs in enumerate(layer_specs):
            L = {p: Proj(specs[p], f"layers.{i}.{p}") for p in PROJS}
            L["ln1"] = tensors[f"model.layers.{i}.input_layernorm.weight"]
            L["ln2"] = tensors[f"model.layers.{i}.post_attention_layernorm.weight"]
            self.layers.append(L)
        self.head = Proj(head_spec, "lm_head")
        h = lambda n: torch.zeros(n, dtype=torch.float16, device=dev)
        self.h, self.xn = h(self.D), h(self.D)
        self.q, self.k, self.v = h(self.nh * self.hd), h(self.nkv * self.hd), h(self.nkv * self.hd)
        self.ao = h(self.nh * self.hd)
        self.gb, self.ub, self.mid = h(self.I), h(self.I), h(self.I)
        self.acc = torch.zeros(max(self.V, self.I, self.D * 4), dtype=torch.float32, device=dev)
        self.logits = torch.zeros(self.V, dtype=torch.float32, device=dev)
        self.tok = torch.zeros(1, dtype=torch.int64, device=dev)
        self.pos = torch.zeros(1, dtype=torch.int32, device=dev)
        nl = len(self.layers)
        self.kc = torch.zeros(nl, self.nkv, Lmax, self.hd, dtype=torch.float16, device=dev)
        self.vc = torch.zeros_like(self.kc)
        self.cos, self.sin = rotary_tables(cfg, Lmax)
        dmax = max(self.D, self.I, self.nh * self.hd)
        self.scr = {"lj": torch.zeros(dmax, dtype=torch.int32, device=dev),
                    "lx": torch.zeros(dmax, dtype=torch.float32, device=dev),
                    "ld": torch.zeros(dmax, dtype=torch.int8, device=dev),
                    "cnt": torch.zeros(dmax // 128, dtype=torch.int32, device=dev)}
        # one meter slot per prologue call: (D, sum of M of the GEMVs that use its list, is_head)
        self.slots: List[Dict[str, Any]] = []
        self._plan_slots()
        self.meter = torch.zeros(max(1, len(self.slots)), 2, dtype=torch.int64, device=dev)
        self.record: Optional[Dict[str, torch.Tensor]] = None
        self.graph = None

    # ---- prologue sharing: TEAL q/k/v (and gate/up) read the same x with the same tau -> one shared list
    def _groups(self, L, names):
        projs = [L[n] for n in names]
        if all(p.kind in ("w4", "teal") for p in projs) and len({p.tau for p in projs}) == 1:
            return [projs]
        return [[p] for p in projs]

    def _plan_slots(self):
        self._slot_of = {}
        for L in self.layers:
            for names in (PROJS[:3], PROJS[3:4], PROJS[4:6], PROJS[6:]):
                for grp in self._groups(L, names):
                    if grp[0].kind in ("w4", "teal", "ds"):
                        self._slot_of[id(grp[0])] = len(self.slots)
                        self.slots.append({"D": grp[0].D, "M": sum(p.M for p in grp), "head": False, "projs": grp})
        if self.head.kind in ("w4", "teal", "ds"):
            self._slot_of[id(self.head)] = len(self.slots)
            self.slots.append({"D": self.head.D, "M": self.head.M, "head": True, "projs": [self.head]})

    def _run(self, L, names, x, outs, residual):
        for grp in self._groups(L, names):
            if grp[0].kind in ("w4", "teal", "ds"):
                grp[0].prologue(self, x, self.meter[self._slot_of[id(grp[0])]])
            for p in grp:
                if self.record is not None:
                    self.record[p.name] = x.clone()
                p.gemv(self, x)
                self.ext.finalize(self.acc, p.bias, outs[names.index(p.name.split(".", 2)[2])], residual)

    def step(self):
        e = self.ext
        e.embed(self.emb, self.tok, self.h)
        for i, L in enumerate(self.layers):
            e.rmsnorm(self.h, L["ln1"], self.xn, self.eps)
            self._run(L, PROJS[:3], self.xn, [self.q, self.k, self.v], 0)
            e.rope_kv(self.q, self.k, self.v, self.cos, self.sin, self.pos, self.kc[i], self.vc[i],
                      self.nh, self.nkv, self.hd, self.Lmax)
            e.attn(self.q, self.kc[i], self.vc[i], self.pos, self.ao, self.nkv, self.hd, self.grp, self.Lmax,
                   1.0 / math.sqrt(self.hd))
            self._run(L, PROJS[3:4], self.ao, [self.h], 1)
            e.rmsnorm(self.h, L["ln2"], self.xn, self.eps)
            self._run(L, PROJS[4:6], self.xn, [self.gb, self.ub], 0)
            e.silu_mul(self.gb, self.ub, self.mid)
            self._run(L, PROJS[6:], self.mid, [self.h], 1)
        e.rmsnorm(self.h, self.norm_w, self.xn, self.eps)
        if self.head.kind in ("w4", "teal", "ds"):
            self.head.prologue(self, self.xn, self.meter[self._slot_of[id(self.head)]])
        if self.record is not None:
            self.record["lm_head"] = self.xn.clone()
        self.head.gemv(self, self.xn)
        e.finalize_logits(self.acc, self.logits)
        torch.argmax(self.logits, dim=0, keepdim=True, out=self.tok)
        self.pos.add_(1)

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.step()
        torch.cuda.synchronize()
        self.reset()

    def reset(self, pos: int = 0):
        self.pos.fill_(pos)
        self.meter.zero_()
        self.acc.zero_()

    def replay(self):
        self.graph.replay()

    # ---- metering: weight-plane bits actually selected per weight, and bytes the kernels load per token
    def metered(self, n_tokens: int) -> Dict[str, float]:
        m = self.meter.cpu().double()
        body_bits = body_w = head_bits = head_w = 0.0
        bytes_tok = 0.0
        for i, s in enumerate(self.slots):
            dsum, ngrp = float(m[i, 0]) / n_tokens, float(m[i, 1]) / n_tokens
            bits = dsum * s["M"]            # sum over active channels of depth, times rows
            plane_b = bits / 8.0
            kind = s["projs"][0].kind
            scale_b = ngrp * s["M"] * (2 if kind == "ds" else 4)
            meta_b = 6 * s["D"] if kind == "ds" else 0
            bytes_tok += plane_b + scale_b + meta_b
            if s["head"]:
                head_bits, head_w = head_bits + bits, head_w + s["M"] * s["D"]
            else:
                body_bits, body_w = body_bits + bits, body_w + s["M"] * s["D"]
        # dense formats (not metered: fixed reads)
        for L in self.layers:
            for p in PROJS:
                pr = L[p]
                if pr.kind == "f16":
                    b = 16.0
                    body_bits += b * pr.M * pr.D
                    body_w += pr.M * pr.D
                    bytes_tok += pr.stored_bytes()
        if self.head.kind == "f16":
            b = 16.0
            head_bits, head_w = head_bits + b * self.head.M * self.head.D, head_w + self.head.M * self.head.D
            bytes_tok += self.head.stored_bytes()
        return {"body_read_bits_per_w": body_bits / max(body_w, 1), "head_read_bits_per_w": head_bits / max(head_w, 1),
                "all_read_bits_per_w": (body_bits + head_bits) / max(body_w + head_w, 1),
                "weight_bytes_per_tok_MB": bytes_tok / 1e6}


def load_hf_tensors(model_id: str, names: List[str]) -> Dict[str, torch.Tensor]:
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    path = Path(snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"]))
    out = {}
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k in names:
                    out[k] = sf.get_tensor(k).to("cuda", torch.float16)
    return out


def load_hf_tensors_cpu(model_id: str, want) -> Dict[str, torch.Tensor]:
    """Checkpoint tensors whose name satisfies want(name), on the CPU in their stored dtype."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    path = Path(snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"]))
    out = {}
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if want(k):
                    out[k] = sf.get_tensor(k)
    return out
