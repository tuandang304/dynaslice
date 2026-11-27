// Batch-1 decode kernels for the Jetson end-to-end benchmark (sm_87).
// Every launch goes on torch's current stream so the whole decode step can be captured in a CUDA graph.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>  // not ATen/cuda/CUDAContext.h: it needs cusparse.h, absent on JetPack
#include <cuda_fp16.h>
#include <stdint.h>

#define STREAM c10::cuda::getCurrentCUDAStream().stream()
#define FULL 0xffffffffu

__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  return v;
}
// exact float(n) for n < 2^23 via the 2^23 magic number (avoids the slow int->float convert)
__device__ __forceinline__ float u2f(uint32_t n) { return __uint_as_float(0x4B000000u | n) - 8388608.f; }
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
  return v;
}

// ---------------------------------------------------------------- glue ----
__global__ void embed_k(const half* __restrict__ emb, const int64_t* __restrict__ tok, half* __restrict__ h, int D) {
  const half* row = emb + (size_t)tok[0] * D;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < D; i += gridDim.x * blockDim.x) h[i] = row[i];
}

// HF LlamaRMSNorm / Qwen2RMSNorm: w * fp16(x * rsqrt(mean(x^2) + eps))
__global__ void rmsnorm_k(const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ y, int D, float eps) {
  __shared__ float red[32];
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = __half2float(x[i]); ss += v * v; }
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
    t = warp_sum(t);
    if (threadIdx.x == 0) red[0] = t;
  }
  __syncthreads();
  float r = rsqrtf(red[0] / (float)D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = __hmul(w[i], __float2half(__half2float(x[i]) * r));
}

// out = fp16(acc + bias) (or out += that, the residual add); acc is reset to 0 for the next GEMV.
__global__ void finalize_k(float* __restrict__ acc, const half* __restrict__ bias, half* __restrict__ out, int M, int residual) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M) return;
  float a = acc[i];
  acc[i] = 0.f;
  if (bias) a += __half2float(bias[i]);
  half y = __float2half(a);
  out[i] = residual ? __hadd(out[i], y) : y;
}
// logits = float(fp16(acc)) (HF returns fp16 logits)
__global__ void finalize_logits_k(float* __restrict__ acc, float* __restrict__ out, int M) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M) return;
  out[i] = __half2float(__float2half(acc[i]));
  acc[i] = 0.f;
}

__global__ void silu_mul_k(const half* __restrict__ g, const half* __restrict__ u, half* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = __half2float(g[i]);
  out[i] = __hmul(__float2half(x / (1.f + __expf(-x))), u[i]);
}

// HF apply_rotary_pos_emb (rotate_half convention) on q in place and k into the cache; v copied into the cache.
__global__ void rope_kv_k(half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
                          const half* __restrict__ cos_t, const half* __restrict__ sin_t, const int* __restrict__ pos_ptr,
                          half* __restrict__ kc, half* __restrict__ vc, int nh, int nkv, int hd, int Lmax) {
  int p = *pos_ptr;
  int hh = hd / 2;
  const half* c = cos_t + (size_t)p * hd;
  const half* s = sin_t + (size_t)p * hd;
  int tid = blockIdx.x * blockDim.x + threadIdx.x, nt = gridDim.x * blockDim.x;
  for (int idx = tid; idx < (nh + nkv) * hh; idx += nt) {
    int head = idx / hh, d = idx % hh;
    const half* src = head < nh ? q + head * hd : k + (head - nh) * hd;
    float x1 = __half2float(src[d]), x2 = __half2float(src[d + hh]);
    float o1 = x1 * __half2float(c[d]) - x2 * __half2float(s[d]);
    float o2 = x2 * __half2float(c[d + hh]) + x1 * __half2float(s[d + hh]);
    half* dst = head < nh ? q + head * hd : kc + ((size_t)(head - nh) * Lmax + p) * hd;
    dst[d] = __float2half(o1);
    dst[d + hh] = __float2half(o2);
  }
  for (int idx = tid; idx < nkv * hd; idx += nt) {
    int kh = idx / hd, d = idx % hd;
    vc[((size_t)kh * Lmax + p) * hd + d] = v[idx];
  }
}

// GQA decode attention over cache positions [0, pos]; one block per KV head, all its q heads together.
__global__ void attn_k(const half* __restrict__ q, const half* __restrict__ kc, const half* __restrict__ vc,
                       const int* __restrict__ pos_ptr, half* __restrict__ out, int hd, int grp, int Lmax, float scale) {
  extern __shared__ float sm[];
  float* qs = sm;              // grp*hd
  float* sc = sm + grp * hd;   // grp*Lmax
  int kvh = blockIdx.x, L = *pos_ptr + 1;
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int i = threadIdx.x; i < grp * hd; i += blockDim.x) qs[i] = __half2float(q[(size_t)kvh * grp * hd + i]);
  __syncthreads();
  for (int t = warp; t < L; t += nw) {
    const half* kt = kc + ((size_t)kvh * Lmax + t) * hd;
    float kv[4];
#pragma unroll
    for (int u = 0; u < 4; u++) kv[u] = (lane + 32 * u < hd) ? __half2float(kt[lane + 32 * u]) : 0.f;
    for (int i = 0; i < grp; i++) {
      float d = 0.f;
#pragma unroll
      for (int u = 0; u < 4; u++) if (lane + 32 * u < hd) d += qs[i * hd + lane + 32 * u] * kv[u];
      d = warp_sum(d);
      if (lane == 0) sc[i * Lmax + t] = d * scale;
    }
  }
  __syncthreads();
  for (int i = warp; i < grp; i += nw) {
    float m = -INFINITY;
    for (int t = lane; t < L; t += 32) m = fmaxf(m, sc[i * Lmax + t]);
    m = warp_max(m);
    float s = 0.f;
    for (int t = lane; t < L; t += 32) { float e = __expf(sc[i * Lmax + t] - m); sc[i * Lmax + t] = e; s += e; }
    s = warp_sum(s);
    float inv = 1.f / s;
    for (int t = lane; t < L; t += 32) sc[i * Lmax + t] *= inv;
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < grp * hd; idx += blockDim.x) {
    int i = idx / hd, d = idx % hd;
    const float* p = sc + i * Lmax;
    const half* vb = vc + (size_t)kvh * Lmax * hd + d;
    float a = 0.f;
    for (int t = 0; t < L; t++) a += p[t] * __half2float(vb[(size_t)t * hd]);
    out[((size_t)kvh * grp + i) * hd + d] = __float2half(a);
  }
}

// ------------------------------------------------------ dense GEMVs ----
// FP16 row-major W[M, D]; one warp per row; x staged in shared memory.
__global__ void gemv_f16_k(const half* __restrict__ W, const half* __restrict__ x, float* __restrict__ acc, int M, int D) {
  extern __shared__ uint4 xs4[];
  for (int i = threadIdx.x; i < D / 8; i += blockDim.x) xs4[i] = reinterpret_cast<const uint4*>(x)[i];
  __syncthreads();
  int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  for (int row = blockIdx.x * nw + (threadIdx.x >> 5); row < M; row += gridDim.x * nw) {
  const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t)row * D);
  float s = 0.f;
#pragma unroll 4
  for (int c = lane; c < D / 8; c += 32) {
    uint4 wv = __ldg(wr + c), xv = xs4[c];
    const half2* wh = reinterpret_cast<const half2*>(&wv);
    const half2* xh = reinterpret_cast<const half2*>(&xv);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float2 a = __half22float2(wh[k]), b = __half22float2(xh[k]);
      s = fmaf(a.x, b.x, s); s = fmaf(a.y, b.y, s);
    }
  }
  s = warp_sum(s);
  if (lane == 0) acc[row] = s;
  }
}

// GPTQ W4 g128 row-major: Q[M, D/8] u32 (col c at nibble c%8 of word c/8), S/Z [M, G] fp16; w = s * (q - z).
__global__ void gemv_w4_k(const uint32_t* __restrict__ Q, const half* __restrict__ S, const half* __restrict__ Z,
                          const half* __restrict__ x, float* __restrict__ acc, int M, int D, int G) {
  extern __shared__ float xf[];
  for (int i = threadIdx.x; i < D; i += blockDim.x) xf[i] = __half2float(x[i]);
  __syncthreads();
  int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  for (int row = blockIdx.x * nw + (threadIdx.x >> 5); row < M; row += gridDim.x * nw) {
  const uint4* qr = reinterpret_cast<const uint4*>(Q + (size_t)row * (D / 8));
  float s = 0.f;
#pragma unroll 2
  for (int c = lane; c < D / 32; c += 32) {
    uint4 qv = __ldg(qr + c);
    int g = c >> 2;
    float sc = __half2float(S[(size_t)row * G + g]), z = __half2float(Z[(size_t)row * G + g]);
    const float4* xv = reinterpret_cast<const float4*>(xf + c * 32);
    uint32_t w[4] = {qv.x, qv.y, qv.z, qv.w};
    float sq = 0.f, sx = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      float4 x0 = xv[2 * k], x1 = xv[2 * k + 1];
      float xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int i = 0; i < 8; i++) { sq = fmaf(u2f((w[k] >> (4 * i)) & 15u), xa[i], sq); sx += xa[i]; }
    }
    s = fmaf(sc, sq - z * sx, s);
  }
  s = warp_sum(s);
  if (lane == 0) acc[row] = s;
  }
}

// ------------------------------------------- sparse-input prologues ----
// Per 128-channel group: compact the channels that are read (depth > 0) into lists; meter depth bits.
// meter[0] += sum of depths (weight bits read per output row), meter[1] += number of groups touched.
__device__ __forceinline__ void compact_store(int g, int t, int dep, int j, float xv, int* lj, float* lx, int8_t* ld,
                                              int* cnt, unsigned long long* meter) {
  __shared__ int wtot[4];
  __shared__ int wdep[4];
  int lane = t & 31, warp = t >> 5;
  unsigned m = __ballot_sync(FULL, dep > 0);
  int pre = __popc(m & ((1u << lane) - 1u));
  int dsum = dep;
  for (int o = 16; o > 0; o >>= 1) dsum += __shfl_xor_sync(FULL, dsum, o);
  if (lane == 0) { wtot[warp] = __popc(m); wdep[warp] = dsum; }
  __syncthreads();
  int off = 0;
  for (int w = 0; w < warp; w++) off += wtot[w];
  if (dep > 0) {
    int idx = g * 128 + off + pre;
    lj[idx] = j; lx[idx] = xv; ld[idx] = (int8_t)dep;
  }
  if (t == 0) {
    int n = wtot[0] + wtot[1] + wtot[2] + wtot[3];
    cnt[g] = n;
    atomicAdd(&meter[0], (unsigned long long)(wdep[0] + wdep[1] + wdep[2] + wdep[3]));
    if (n > 0) atomicAdd(&meter[1], 1ull);
  }
}

// DynaSlice6Linear.forward semantics: x_eq = x[perm] * inv_eq_d (fp16); score = |x_eq| * col_gamma (fp32);
// depth from hull thresholds; channels >= n_heavy capped at depth 4.
__global__ void prologue_ds_k(const half* __restrict__ x, const int* __restrict__ perm, const half* __restrict__ ieq,
                              const half* __restrict__ gam, const float* __restrict__ th, const int* __restrict__ hd,
                              int nth, int n_heavy, int D, int* lj, float* lx, int8_t* ld, int* cnt, unsigned long long* meter) {
  int g = blockIdx.x, t = threadIdx.x, j = g * 128 + t;
  int dep = 0; float xv = 0.f;
  if (j < D) {
    half xe = __hmul(x[perm[j]], ieq[j]);
    xv = __half2float(xe);
    if (nth == 0) {
      int base = hd[0];
      dep = base < 4 ? base : 4;
      if (base >= 6 && j < n_heavy) dep = 6;
    } else {
      float s = fabsf(xv) * __half2float(gam[j]);
      dep = hd[0];
      for (int i = 0; i < nth; i++) if (s >= th[i]) dep = hd[i + 1];
      if (j >= n_heavy && dep > 4) dep = 4;
    }
  }
  compact_store(g, t, dep, j, xv, lj, lx, ld, cnt, meter);
}

// TEALSparseW4Linear semantics: keep channel j iff |x_j| >= tau (compared in fp16).
__global__ void prologue_teal_k(const half* __restrict__ x, float tau, int D, int* lj, float* lx, int8_t* ld, int* cnt,
                                unsigned long long* meter) {
  int g = blockIdx.x, t = threadIdx.x, j = g * 128 + t;
  int dep = 0; float xv = 0.f;
  if (j < D) {
    half xh = x[j];
    xv = __half2float(xh);
    dep = __hge(__habs(xh), __float2half(tau)) ? 4 : 0;
  }
  compact_store(g, t, dep, j, xv, lj, lx, ld, cnt, meter);
}

// --------------------------------- column-major sparse-input GEMV ----
// Each thread owns 16 consecutive output rows; blockDim.y slices split each group's channel list.
// MODE 0 = DynaSlice planes (W_s2 [D,M/4], W_b2/W_b3 [D,M/8], W_r2 [Dh,M/4]; scales [G,M]; luts = lut2|lut4|lut_res)
// MODE 1 = W4 column-major (Qcm [D, M/2], row r at nibble r of a 64-bit word per 16 rows; S/Z [G,M]).
template <int MODE>
__global__ void gemv_cm_k(const int* __restrict__ lj, const float* __restrict__ lx, const int8_t* __restrict__ ld,
                          const int* __restrict__ cnt, const uint8_t* __restrict__ P0, const uint8_t* __restrict__ P1,
                          const uint8_t* __restrict__ P2, const uint8_t* __restrict__ P3, const half* __restrict__ S,
                          const half* __restrict__ Z, const float* __restrict__ luts, float* __restrict__ acc, int M, int G) {
  __shared__ float lut[24];
  extern __shared__ float red[];
  int tx = threadIdx.x, ty = threadIdx.y, TY = blockDim.y;
  if (MODE == 0 && ty == 0) for (int i = tx; i < 24; i += blockDim.x) lut[i] = luts[i];
  __syncthreads();
  int m0 = (blockIdx.x * blockDim.x + tx) * 16;
  bool ok = m0 < M;
  int M16 = M >> 4, c16 = m0 >> 4;
  float out[16];
#pragma unroll
  for (int r = 0; r < 16; r++) out[r] = 0.f;
  if (ok) {
    for (int g = blockIdx.y; g < G; g += gridDim.y) {
      int n = cnt[g];
      if (n <= ty) continue;
      float a[16];
#pragma unroll
      for (int r = 0; r < 16; r++) a[r] = 0.f;
      float sx = 0.f;
      for (int e = ty; e < n; e += TY) {
        int idx = g * 128 + e;
        int j = lj[idx];
        float xv = lx[idx];
        size_t o = (size_t)j * M16 + c16;
        if (MODE == 0) {
          int k = ld[idx];
          uint32_t s2 = __ldg(reinterpret_cast<const uint32_t*>(P0) + o);
          if (k == 2) {
#pragma unroll
            for (int r = 0; r < 16; r++) a[r] = fmaf(xv, lut[(s2 >> (2 * r)) & 3u], a[r]);
          } else {
            uint32_t b2 = __ldg(reinterpret_cast<const uint16_t*>(P1) + o);
            uint32_t b3 = __ldg(reinterpret_cast<const uint16_t*>(P2) + o);
            if (k == 6) {
              uint32_t r2 = __ldg(reinterpret_cast<const uint32_t*>(P3) + o);
#pragma unroll
              for (int r = 0; r < 16; r++) {
                uint32_t q4 = (((s2 >> (2 * r)) & 3u) << 2) | (((b2 >> r) & 1u) << 1) | ((b3 >> r) & 1u);
                a[r] = fmaf(xv, lut[4 + q4] + lut[20 + ((r2 >> (2 * r)) & 3u)], a[r]);
              }
            } else {
#pragma unroll
              for (int r = 0; r < 16; r++) {
                uint32_t q4 = (((s2 >> (2 * r)) & 3u) << 2) | (((b2 >> r) & 1u) << 1) | ((b3 >> r) & 1u);
                a[r] = fmaf(xv, lut[4 + q4], a[r]);
              }
            }
          }
        } else {
          uint2 q = __ldg(reinterpret_cast<const uint2*>(P0) + o);
#pragma unroll
          for (int r = 0; r < 8; r++) {
            a[r] = fmaf(xv, u2f((q.x >> (4 * r)) & 15u), a[r]);
            a[8 + r] = fmaf(xv, u2f((q.y >> (4 * r)) & 15u), a[8 + r]);
          }
          sx += xv;
        }
      }
      const uint4* sp = reinterpret_cast<const uint4*>(S + (size_t)g * M + m0);
      uint4 sv[2] = {__ldg(sp), __ldg(sp + 1)};
      const half* sh = reinterpret_cast<const half*>(sv);
      if (MODE == 0) {
#pragma unroll
        for (int r = 0; r < 16; r++) out[r] = fmaf(__half2float(sh[r]), a[r], out[r]);
      } else {
        const uint4* zp = reinterpret_cast<const uint4*>(Z + (size_t)g * M + m0);
        uint4 zv[2] = {__ldg(zp), __ldg(zp + 1)};
        const half* zh = reinterpret_cast<const half*>(zv);
#pragma unroll
        for (int r = 0; r < 16; r++) out[r] = fmaf(__half2float(sh[r]), a[r] - __half2float(zh[r]) * sx, out[r]);
      }
    }
  }
  if (TY > 1) {
    int bx = blockDim.x;
    if (ty > 0) {
#pragma unroll
      for (int r = 0; r < 16; r++) red[((ty - 1) * 16 + r) * bx + tx] = out[r];
    }
    __syncthreads();
    if (ty == 0) {
      for (int y = 1; y < TY; y++) {
#pragma unroll
        for (int r = 0; r < 16; r++) out[r] += red[((y - 1) * 16 + r) * bx + tx];
      }
    }
  }
  if (ty == 0 && ok) {
#pragma unroll
    for (int r = 0; r < 16; r++) atomicAdd(acc + m0 + r, out[r]);
  }
}

// ------------------------------------------------------- launchers ----
#define P(t, T) reinterpret_cast<T*>((t).data_ptr())
#define CP(t, T) reinterpret_cast<const T*>((t).data_ptr())

void embed(torch::Tensor emb, torch::Tensor tok, torch::Tensor h) {
  int D = h.numel();
  embed_k<<<(D + 255) / 256, 256, 0, STREAM>>>(CP(emb, half), CP(tok, int64_t), P(h, half), D);
}
void rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor y, double eps) {
  rmsnorm_k<<<1, 1024, 0, STREAM>>>(CP(x, half), CP(w, half), P(y, half), x.numel(), (float)eps);
}
void finalize(torch::Tensor acc, torch::Tensor bias, torch::Tensor out, int64_t residual) {
  int M = out.numel();
  finalize_k<<<(M + 255) / 256, 256, 0, STREAM>>>(P(acc, float), bias.numel() ? CP(bias, half) : nullptr, P(out, half), M, (int)residual);
}
void finalize_logits(torch::Tensor acc, torch::Tensor out) {
  int M = out.numel();
  finalize_logits_k<<<(M + 255) / 256, 256, 0, STREAM>>>(P(acc, float), P(out, float), M);
}
void silu_mul(torch::Tensor g, torch::Tensor u, torch::Tensor out) {
  int n = out.numel();
  silu_mul_k<<<(n + 255) / 256, 256, 0, STREAM>>>(CP(g, half), CP(u, half), P(out, half), n);
}
void rope_kv(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor pos,
             torch::Tensor kc, torch::Tensor vc, int64_t nh, int64_t nkv, int64_t hd, int64_t Lmax) {
  rope_kv_k<<<8, 256, 0, STREAM>>>(P(q, half), CP(k, half), CP(v, half), CP(cos_t, half), CP(sin_t, half), CP(pos, int),
                                   P(kc, half), P(vc, half), nh, nkv, hd, Lmax);
}
void attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pos, torch::Tensor out, int64_t nkv, int64_t hd,
          int64_t grp, int64_t Lmax, double scale) {
  size_t smem = (size_t)(grp * hd + grp * Lmax) * sizeof(float);
  attn_k<<<nkv, 256, smem, STREAM>>>(CP(q, half), CP(kc, half), CP(vc, half), CP(pos, int), P(out, half), hd, grp, Lmax, (float)scale);
}
void gemv_f16(torch::Tensor W, torch::Tensor x, torch::Tensor acc) {
  int M = W.size(0), D = W.size(1);
  gemv_f16_k<<<std::min((M + 7) / 8, 384), 256, D * 2, STREAM>>>(CP(W, half), CP(x, half), P(acc, float), M, D);
}
void gemv_w4(torch::Tensor Q, torch::Tensor S, torch::Tensor Z, torch::Tensor x, torch::Tensor acc) {
  int M = Q.size(0), D = Q.size(1) * 8, G = S.size(1);
  gemv_w4_k<<<std::min((M + 7) / 8, 384), 256, D * 4, STREAM>>>(CP(Q, uint32_t), CP(S, half), CP(Z, half), CP(x, half), P(acc, float), M, D, G);
}
void prologue_ds(torch::Tensor x, torch::Tensor perm, torch::Tensor ieq, torch::Tensor gam, torch::Tensor th, torch::Tensor hd,
                 int64_t nth, int64_t n_heavy, torch::Tensor lj, torch::Tensor lx, torch::Tensor ld, torch::Tensor cnt,
                 torch::Tensor meter) {
  int D = perm.numel();
  prologue_ds_k<<<D / 128, 128, 0, STREAM>>>(CP(x, half), CP(perm, int), CP(ieq, half), CP(gam, half), CP(th, float), CP(hd, int),
                                            nth, n_heavy, D, P(lj, int), P(lx, float), P(ld, int8_t), P(cnt, int),
                                            P(meter, unsigned long long));
}
void prologue_teal(torch::Tensor x, double tau, torch::Tensor lj, torch::Tensor lx, torch::Tensor ld, torch::Tensor cnt,
                   torch::Tensor meter) {
  int D = x.numel();
  prologue_teal_k<<<D / 128, 128, 0, STREAM>>>(CP(x, half), (float)tau, D, P(lj, int), P(lx, float), P(ld, int8_t), P(cnt, int),
                                              P(meter, unsigned long long));
}
static void cm_launch(int mode, torch::Tensor lj, torch::Tensor lx, torch::Tensor ld, torch::Tensor cnt, torch::Tensor p0,
                      torch::Tensor p1, torch::Tensor p2, torch::Tensor p3, torch::Tensor S, torch::Tensor Z, torch::Tensor luts,
                      torch::Tensor acc, int64_t M, int64_t G, int64_t bx, int64_t by, int64_t gy) {
  dim3 block(bx, by), grid((M / 16 + bx - 1) / bx, gy);
  size_t smem = by > 1 ? (size_t)(by - 1) * 16 * bx * sizeof(float) : 0;
  const uint8_t* q1 = p1.numel() ? CP(p1, uint8_t) : nullptr;
  const uint8_t* q2 = p2.numel() ? CP(p2, uint8_t) : nullptr;
  const uint8_t* q3 = p3.numel() ? CP(p3, uint8_t) : nullptr;
  const half* z = Z.numel() ? CP(Z, half) : nullptr;
  const float* l = luts.numel() ? CP(luts, float) : nullptr;
  if (mode == 0)
    gemv_cm_k<0><<<grid, block, smem, STREAM>>>(CP(lj, int), CP(lx, float), CP(ld, int8_t), CP(cnt, int), CP(p0, uint8_t), q1, q2, q3,
                                                CP(S, half), z, l, P(acc, float), M, G);
  else
    gemv_cm_k<1><<<grid, block, smem, STREAM>>>(CP(lj, int), CP(lx, float), CP(ld, int8_t), CP(cnt, int), CP(p0, uint8_t), q1, q2, q3,
                                                CP(S, half), z, l, P(acc, float), M, G);
}
void gemv_cm(int64_t mode, torch::Tensor lj, torch::Tensor lx, torch::Tensor ld, torch::Tensor cnt, torch::Tensor p0,
             torch::Tensor p1, torch::Tensor p2, torch::Tensor p3, torch::Tensor S, torch::Tensor Z, torch::Tensor luts,
             torch::Tensor acc, int64_t M, int64_t G, int64_t bx, int64_t by, int64_t gy) {
  cm_launch((int)mode, lj, lx, ld, cnt, p0, p1, p2, p3, S, Z, luts, acc, M, G, bx, by, gy);
}
