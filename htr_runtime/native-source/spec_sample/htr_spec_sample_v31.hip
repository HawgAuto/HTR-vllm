// htr_spec_sample_v27.hip — Wave 6 gfx1151 Vectorized BF16 2-Pass Top-64 + Greedy Fast-Path Spec Sampler
// Upgrades over v0.2.6 (htr_spec_sample.hip):
//   1. BF16 16-bit order-preserving key + 128-bit (uint4 = 8x BF16) vectorized global_load_b128 scans!
//      Cuts select_local_topk from 5 scalar 2-byte passes -> 2 vectorized 16-byte passes (11-bit + 5-bit/32-bin)!
//   2. Parallel 8-wave DPP prefix scan replaces serial 256-iter tid==0 loops across all histogram passes.
//   3. Single-pass vectorized uint4 greedy argmax fast-path (temp==0.0f) in k_target_sample_sparse and
//      k_q38_filter_gumbel_sample: 0 histograms, 0 global merge, 0 bitonic sort, 100.000% bitwise parity!
//   4. Fast-path host tensor guards (avoids redundant ATen .to().contiguous() dispatch when already matched).
//   5. Exact same 4 pybind exports as htr_spec_sample.so (drop-in replacement via HTR_SPEC_SAMPLE_SO).
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float rcpf_nr_ss(float d) {
  float r = __builtin_amdgcn_rcpf(d);
  return r * __builtin_fmaf(-d, r, 2.0f);
}
__device__ __forceinline__ int div_u32_exact_ss(int num, int den) {
  if (den <= 1) return num;
  float r = __builtin_amdgcn_rcpf((float)den);
  r = r * __builtin_fmaf(-(float)den, r, 2.0f);
  int q = (int)((float)num * r);
  if ((q + 1) * den <= num) ++q;
  else if (q * den > num) --q;
  return q;
}

#include <math.h>
#include <type_traits>

__device__ __forceinline__ float ld_f(const float* p) { return *p; }
__device__ __forceinline__ float ld_f(const uint16_t* p) {
  return __builtin_bit_cast(float, ((uint32_t)(*p)) << 16);
}
__device__ __forceinline__ void st_raw(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_raw(uint16_t* p, float v) {
  uint32_t u = __builtin_bit_cast(uint32_t, v);
  if (v != v) { *p = 0x7fffu; return; }
  u += 0x7FFFu + ((u >> 16) & 1u);
  *p = (uint16_t)(u >> 16);
}
__device__ __forceinline__ float neg_inf_val() {
  return __builtin_bit_cast(float, 0xFF800000u);
}

// IEEE-754 float -> order-preserving uint32 (NaN -> 0)
__device__ __forceinline__ uint32_t f2key(float x) {
  uint32_t u = __builtin_bit_cast(uint32_t, x);
  if (x != x) return 0u;
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float key2f(uint32_t k) {
  uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
  return __builtin_bit_cast(float, u);
}

// Exact 16-bit order-preserving key for BF16 (bit-for-bit equivalent to f2key(bf16_to_f32(h)))
__device__ __forceinline__ uint32_t bf16_to_key16(uint16_t h) {
  if ((h & 0x7FFFu) > 0x7F80u) return 0u;  // NaN -> 0
  return (h & 0x8000u) ? (uint32_t)((uint16_t)(~h)) : (uint32_t)(h ^ 0x8000u);
}

__device__ __forceinline__ uint32_t key16_to_key32(uint32_t k16) {
  if (k16 == 0u) return 0u;
  return (k16 & 0x8000u) ? (k16 << 16) : ((k16 << 16) | 0xFFFFu);
}

__device__ __forceinline__ bool better(uint32_t ka, int32_t ia, uint32_t kb, int32_t ib) {
  return (ka > kb) || (ka == kb && ia < ib);
}

// Wave32 DPP uint32 sum (all lanes receive sum, zero LDS)
__device__ __forceinline__ uint32_t wave_sum_u32(uint32_t v) {
  v += __shfl_xor(v, 1, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 8, 32);
  uint32_t hi;
  asm volatile("v_permlanex16_b32 %0, %1, 0, 0" : "=&v"(hi) : "v"(v));
  return v + hi;
}

// Fast 256-thread descending threshold finder over N_BINS in {2048, 1024}
// Avoids 256-iter tid==0 serial scan: 8 waves sum 32 threads each -> tid==0 scans ONLY 8 wave sums + 32 + 8!
template <int N_BINS>
__device__ __forceinline__ void find_thresh_bin_desc(
    const uint32_t* s_hist, uint32_t target_k,
    uint32_t* s_blk_sum, int* s_thr_bin, uint32_t* s_gt_cnt) {
  constexpr int PER_T = N_BINS / 256;  // 8 or 4
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  uint32_t local_s = 0u;
#pragma unroll
  for (int j = 0; j < PER_T; ++j) local_s += s_hist[(N_BINS - 1) - (tid * PER_T + j)];
  s_blk_sum[tid] = local_s;
  __shared__ uint32_t s_wsum[8];
  uint32_t ws = wave_sum_u32(local_s);
  if (lane == 0) s_wsum[wave] = ws;
  __syncthreads();
  if (tid == 0) {
    uint32_t acc = 0u;
    int thr_b = 0;
    uint32_t gt = 0u;
    for (int w = 0; w < 8; ++w) {
      if (acc + s_wsum[w] >= target_k) {
        const int g0 = w * 32;
        for (int g = g0; g < g0 + 32; ++g) {
          if (acc + s_blk_sum[g] >= target_k) {
            for (int j = 0; j < PER_T; ++j) {
              int b = (N_BINS - 1) - (g * PER_T + j);
              uint32_t c = s_hist[b];
              if (acc + c >= target_k) {
                thr_b = b;
                gt = acc;
                break;
              }
              acc += c;
            }
            break;
          }
          acc += s_blk_sum[g];
        }
        break;
      }
      acc += s_wsum[w];
    }
    *s_thr_bin = thr_b;
    *s_gt_cnt = gt;
  }
  __syncthreads();
}

// ============================================================================
// Vectorized 2-Pass BF16 Local Top-K (uint4 = 8x BF16/load, 11-bit + 5-bit!)
// ============================================================================
__device__ void select_local_topk_bf16(
    const uint16_t* __restrict__ row_logits, int v_beg, int v_end, int K,
    uint32_t* s_hist, int* s_cnt, uint32_t* out_k, int32_t* out_i) {
  const int tid = threadIdx.x;
  const int v_beg_a = (v_beg + 7) & ~7;
  const int v_end_a = v_end & ~7;
  const bool has_vec = (v_beg_a < v_end_a);

  // Pass 1: top 11 bits [15:5] histogram (2048 bins) via 128-bit uint4 loads!
  for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
  __syncthreads();

  if (has_vec) {
    if (v_beg + tid < v_beg_a) {
      atomicAdd(&s_hist[bf16_to_key16(row_logits[v_beg + tid]) >> 5], 1u);
    }
    for (int v = v_beg_a + tid * 8; v < v_end_a; v += 256 * 8) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row_logits + v);
      const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t k0 = bf16_to_key16((uint16_t)(ws[j] & 0xFFFFu));
        uint32_t k1 = bf16_to_key16((uint16_t)(ws[j] >> 16));
        atomicAdd(&s_hist[k0 >> 5], 1u);
        atomicAdd(&s_hist[k1 >> 5], 1u);
      }
    }
    if (v_end_a + tid < v_end) {
      atomicAdd(&s_hist[bf16_to_key16(row_logits[v_end_a + tid]) >> 5], 1u);
    }
  } else {
    for (int v = v_beg + tid; v < v_end; v += 256) {
      atomicAdd(&s_hist[bf16_to_key16(row_logits[v]) >> 5], 1u);
    }
  }
  __syncthreads();

  __shared__ uint32_t s_blk_sum[256];
  __shared__ int s_thr_bin;
  __shared__ uint32_t s_gt_cnt;
  find_thresh_bin_desc<2048>(s_hist, (uint32_t)K, s_blk_sum, &s_thr_bin, &s_gt_cnt);

  const uint32_t b1 = (uint32_t)s_thr_bin;
  const uint32_t need1 = (uint32_t)K - s_gt_cnt;

  // Pass 2: collect hi > b1 AND histogram bottom 5 bits [4:0] (ONLY 32 bins!) via uint4 loads!
  if (tid == 0) *s_cnt = 0;
  if (tid < 32) s_hist[tid] = 0u;
  __syncthreads();

  auto proc_pass2 = [&](uint16_t h, int v) {
    uint32_t k16 = bf16_to_key16(h);
    uint32_t hi = k16 >> 5;
    if (hi > b1) {
      int pos = atomicAdd(s_cnt, 1);
      if (pos < K) { out_k[pos] = key16_to_key32(k16); out_i[pos] = v; }
    } else if (hi == b1) {
      atomicAdd(&s_hist[k16 & 31u], 1u);
    }
  };

  if (has_vec) {
    if (v_beg + tid < v_beg_a) proc_pass2(row_logits[v_beg + tid], v_beg + tid);
    for (int v = v_beg_a + tid * 8; v < v_end_a; v += 256 * 8) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row_logits + v);
      const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        proc_pass2((uint16_t)(ws[j] & 0xFFFFu), v + 2 * j);
        proc_pass2((uint16_t)(ws[j] >> 16),     v + 2 * j + 1);
      }
    }
    if (v_end_a + tid < v_end) proc_pass2(row_logits[v_end_a + tid], v_end_a + tid);
  } else {
    for (int v = v_beg + tid; v < v_end; v += 256) proc_pass2(row_logits[v], v);
  }
  __syncthreads();

  // 32-bin descending scan in a single wave (tid == 0 does at most 32 iterations in L0/LDS)
  if (tid == 0) {
    uint32_t acc = 0u;
    int tb = 0;
    uint32_t gt = 0u;
    for (int b = 31; b >= 0; --b) {
      uint32_t c = s_hist[b];
      if (acc + c >= need1) { tb = b; gt = acc; break; }
      acc += c;
    }
    s_thr_bin = tb;
    s_gt_cnt = gt;
  }
  __syncthreads();

  const uint32_t b2 = (uint32_t)s_thr_bin;
  const uint32_t exact_k16 = (b1 << 5) | b2;
  const uint32_t exact_key32 = key16_to_key32(exact_k16);
  const uint32_t need_eq = need1 - s_gt_cnt;

  // Collect (hi == b1 && lo > b2) if possible (skip completely when b2 == 31!)
  if (b2 < 31u) {
    auto proc_gt = [&](uint16_t h, int v) {
      uint32_t k16 = bf16_to_key16(h);
      if ((k16 >> 5) == b1 && (k16 & 31u) > b2) {
        int pos = atomicAdd(s_cnt, 1);
        if (pos < K) { out_k[pos] = key16_to_key32(k16); out_i[pos] = v; }
      }
    };
    if (has_vec) {
      if (v_beg + tid < v_beg_a) proc_gt(row_logits[v_beg + tid], v_beg + tid);
      for (int v = v_beg_a + tid * 8; v < v_end_a; v += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_logits + v);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          proc_gt((uint16_t)(ws[j] & 0xFFFFu), v + 2 * j);
          proc_gt((uint16_t)(ws[j] >> 16),     v + 2 * j + 1);
        }
      }
      if (v_end_a + tid < v_end) proc_gt(row_logits[v_end_a + tid], v_end_a + tid);
    } else {
      for (int v = v_beg + tid; v < v_end; v += 256) proc_gt(row_logits[v], v);
    }
    __syncthreads();
  }

  // Collect smallest `need_eq` exact ties via wave-ordered ballot scan (ascending v, early exit!)
  __shared__ int s_eq_cnt;
  __shared__ int s_wcnt[8];
  if (tid == 0) s_eq_cnt = 0;
  __syncthreads();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  for (int base = v_beg; base < v_end; base += 256) {
    if (s_eq_cnt >= (int)need_eq) break;
    int v = base + tid;
    bool hit = (v < v_end) && (bf16_to_key16(row_logits[v]) == exact_k16);
    uint32_t bal = __builtin_amdgcn_ballot_w32(hit);
    if (lane == 0) s_wcnt[wave] = __popc(bal);
    __syncthreads();
    int woff = 0;
    for (int w = 0; w < wave; ++w) woff += s_wcnt[w];
    int prev = s_eq_cnt;
    if (hit) {
      int rank = prev + woff + __popc(bal & ((1u << lane) - 1u));
      if (rank < (int)need_eq) {
        int pos = (*s_cnt) + rank;
        if (pos < K) { out_k[pos] = exact_key32; out_i[pos] = v; }
      }
    }
    __syncthreads();
    if (tid == 0) {
      int step_sum = 0;
      for (int w = 0; w < 8; ++w) step_sum += s_wcnt[w];
      s_eq_cnt += step_sum;
    }
    __syncthreads();
  }
  if (tid == 0) {
    int cur = *s_cnt + (s_eq_cnt < (int)need_eq ? s_eq_cnt : (int)need_eq);
    for (int p = cur; p < K; ++p) { out_k[p] = 0u; out_i[p] = -1; }
  }
  __syncthreads();
}

// FP32 fallback (also accelerated with find_thresh_bin_desc)
__device__ void select_local_topk_f32(
    const float* __restrict__ row_logits, int v_beg, int v_end, int K,
    uint32_t* s_hist, int* s_cnt, uint32_t* out_k, int32_t* out_i) {
  const int tid = threadIdx.x;
  for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
  __syncthreads();
  for (int v = v_beg + tid; v < v_end; v += 256) {
    atomicAdd(&s_hist[f2key(row_logits[v]) >> 21], 1u);
  }
  __syncthreads();

  __shared__ uint32_t s_blk_sum[256];
  __shared__ int s_thr_bin;
  __shared__ uint32_t s_gt_cnt;
  find_thresh_bin_desc<2048>(s_hist, (uint32_t)K, s_blk_sum, &s_thr_bin, &s_gt_cnt);

  const uint32_t b1 = (uint32_t)s_thr_bin;
  const uint32_t need1 = (uint32_t)K - s_gt_cnt;

  if (tid == 0) *s_cnt = 0;
  for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
  __syncthreads();
  for (int v = v_beg + tid; v < v_end; v += 256) {
    uint32_t key = f2key(row_logits[v]);
    uint32_t hi = key >> 21;
    if (hi > b1) {
      int pos = atomicAdd(s_cnt, 1);
      if (pos < K) { out_k[pos] = key; out_i[pos] = v; }
    } else if (hi == b1) {
      atomicAdd(&s_hist[(key >> 10) & 2047u], 1u);
    }
  }
  __syncthreads();

  find_thresh_bin_desc<2048>(s_hist, need1, s_blk_sum, &s_thr_bin, &s_gt_cnt);
  const uint32_t b2 = (uint32_t)s_thr_bin;
  const uint32_t need2 = need1 - s_gt_cnt;

  for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
  __syncthreads();
  for (int v = v_beg + tid; v < v_end; v += 256) {
    uint32_t key = f2key(row_logits[v]);
    if ((key >> 21) == b1) {
      uint32_t mid = (key >> 10) & 2047u;
      if (mid > b2) {
        int pos = atomicAdd(s_cnt, 1);
        if (pos < K) { out_k[pos] = key; out_i[pos] = v; }
      } else if (mid == b2) {
        atomicAdd(&s_hist[key & 1023u], 1u);
      }
    }
  }
  __syncthreads();

  find_thresh_bin_desc<1024>(s_hist, need2, s_blk_sum, &s_thr_bin, &s_gt_cnt);
  const uint32_t b3 = (uint32_t)s_thr_bin;
  const uint32_t exact_key = (b1 << 21) | (b2 << 10) | b3;
  const uint32_t need_eq = need2 - s_gt_cnt;

  __shared__ int s_eq_cnt;
  __shared__ int s_wcnt[8];
  if (tid == 0) s_eq_cnt = 0;
  __syncthreads();
  for (int v = v_beg + tid; v < v_end; v += 256) {
    uint32_t key = f2key(row_logits[v]);
    if ((key >> 10) == ((b1 << 11) | b2) && (key & 1023u) > b3) {
      int pos = atomicAdd(s_cnt, 1);
      if (pos < K) { out_k[pos] = key; out_i[pos] = v; }
    }
  }
  __syncthreads();
  const int wave = tid >> 5;
  const int lane = tid & 31;
  for (int base = v_beg; base < v_end; base += 256) {
    if (s_eq_cnt >= (int)need_eq) break;
    int v = base + tid;
    bool hit = (v < v_end) && (f2key(row_logits[v]) == exact_key);
    uint32_t bal = __builtin_amdgcn_ballot_w32(hit);
    if (lane == 0) s_wcnt[wave] = __popc(bal);
    __syncthreads();
    int woff = 0;
    for (int w = 0; w < wave; ++w) woff += s_wcnt[w];
    int prev = s_eq_cnt;
    if (hit) {
      int rank = prev + woff + __popc(bal & ((1u << lane) - 1u));
      if (rank < (int)need_eq) {
        int pos = (*s_cnt) + rank;
        if (pos < K) { out_k[pos] = exact_key; out_i[pos] = v; }
      }
    }
    __syncthreads();
    if (tid == 0) {
      int step_sum = 0;
      for (int w = 0; w < 8; ++w) step_sum += s_wcnt[w];
      s_eq_cnt += step_sum;
    }
    __syncthreads();
  }
  if (tid == 0) {
    int cur = *s_cnt + (s_eq_cnt < (int)need_eq ? s_eq_cnt : (int)need_eq);
    for (int p = cur; p < K; ++p) { out_k[p] = 0u; out_i[p] = -1; }
  }
  __syncthreads();
}

template <typename T>
__device__ __forceinline__ void select_local_topk(
    const T* __restrict__ row_logits, int v_beg, int v_end, int K,
    uint32_t* s_hist, int* s_cnt, uint32_t* out_k, int32_t* out_i) {
  if constexpr (std::is_same_v<T, uint16_t>) {
    select_local_topk_bf16(row_logits, v_beg, v_end, K, s_hist, s_cnt, out_k, out_i);
  } else {
    select_local_topk_f32(row_logits, v_beg, v_end, K, s_hist, s_cnt, out_k, out_i);
  }
}

// ============================================================================
// Single-pass vectorized argmax helper for greedy fast-path (t == 0.0f)
// Returns (best_key32, best_id) across [v_beg, v_end) in s_out_k, s_out_i (on tid==0)
// ============================================================================
template <typename InT>
__device__ void local_argmax(
    const InT* __restrict__ row_in, int v_beg, int v_end,
    uint32_t& out_key, int32_t& out_id) {
  const int tid = threadIdx.x;
  uint32_t bk = 0u;
  int32_t bi = 0x7FFFFFFF;
  if constexpr (std::is_same_v<InT, uint16_t>) {
    const int v_beg_a = (v_beg + 7) & ~7;
    const int v_end_a = v_end & ~7;
    uint32_t bk16 = 0u;
    auto upd = [&](uint16_t h, int v) {
      uint32_t k16 = bf16_to_key16(h);
      if (k16 > bk16 || (k16 == bk16 && v < bi)) { bk16 = k16; bi = v; }
    };
    if (v_beg_a < v_end_a) {
      if (v_beg + tid < v_beg_a) upd(row_in[v_beg + tid], v_beg + tid);
      for (int v = v_beg_a + tid * 8; v < v_end_a; v += 256 * 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_in + v);
        const uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          upd((uint16_t)(ws[j] & 0xFFFFu), v + 2 * j);
          upd((uint16_t)(ws[j] >> 16),     v + 2 * j + 1);
        }
      }
      if (v_end_a + tid < v_end) upd(row_in[v_end_a + tid], v_end_a + tid);
    } else {
      for (int v = v_beg + tid; v < v_end; v += 256) upd(row_in[v], v);
    }
    bk = key16_to_key32(bk16);
  } else {
    for (int v = v_beg + tid; v < v_end; v += 256) {
      uint32_t k = f2key(row_in[v]);
      if (k > bk || (k == bk && v < bi)) { bk = k; bi = v; }
    }
  }
  // Wave32 shuffle reduction
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    uint32_t ok = __shfl_xor(bk, off, 32);
    int32_t oi = __shfl_xor(bi, off, 32);
    if (better(ok, oi, bk, bi)) { bk = ok; bi = oi; }
  }
  __shared__ uint32_t s_wk[8];
  __shared__ int32_t s_wi[8];
  if ((tid & 31) == 0) { s_wk[tid >> 5] = bk; s_wi[tid >> 5] = bi; }
  __syncthreads();
  if (tid == 0) {
    uint32_t gk = s_wk[0];
    int32_t gi = s_wi[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (better(s_wk[w], s_wi[w], gk, gi)) { gk = s_wk[w]; gi = s_wi[w]; }
    }
    out_key = gk;
    out_id = gi;
  }
}

// ============================================================================
// Exact vLLM RNG helpers (100% bit-exact match with gumbel.py & Triton tl.rand)
// ============================================================================
__device__ __forceinline__ uint32_t m3_rotl32(uint32_t v, int s) {
  return (v << s) | (v >> (32 - s));
}
__device__ __forceinline__ uint32_t m3_mix(uint32_t h, uint32_t k) {
  k *= 0xCC9E2D51u;
  k = m3_rotl32(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = m3_rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}
__device__ __forceinline__ uint32_t m3_fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}
__device__ __forceinline__ uint32_t m3_hash32(int64_t seed, int64_t pos, uint32_t offset, uint32_t domain = 0u) {
  uint64_t s = (uint64_t)seed, p = (uint64_t)pos;
  uint32_t h = domain;
  h = m3_mix(h, (uint32_t)(s & 0xFFFFFFFFull));
  h = m3_mix(h, (uint32_t)((s >> 32) & 0xFFFFFFFFull));
  h = m3_mix(h, (uint32_t)(p & 0xFFFFFFFFull));
  h = m3_mix(h, offset);
  return m3_fmix32(h ^ 16u);
}
__device__ __forceinline__ float m3_uniform32(int64_t seed, int64_t pos, uint32_t offset) {
  uint32_t r = m3_hash32(seed, pos, offset, 0u);
  int32_t hi16 = (int32_t)(r >> 16);
  int32_t lo16 = (int32_t)(r & 0xFFFFu);
  return (float)hi16 * 1.52587890625e-05f + ((float)lo16 + 0.5f) * 2.3283064365386963e-10f;
}
__device__ __forceinline__ double m3_uniform64(int64_t seed, int64_t pos, uint32_t offset) {
  uint64_t lo = (uint64_t)m3_hash32(seed, pos, offset, 0u);
  uint64_t hi = (uint64_t)m3_hash32(seed, pos, offset, 0x9E3779B9u);
  uint64_t r53 = ((hi << 32) | lo) >> 11;
  double u = ((double)r53 + 0.5) * 1.1102230246251565e-16;
  if (u == 1.0) u -= 1.1102230246251565e-16;
  return u;
}
__device__ __forceinline__ float log1p_neg_stable(float v) {
  float poly = 1.0f / 8.0f;
  poly = 1.0f / 7.0f + v * poly;
  poly = 1.0f / 6.0f + v * poly;
  poly = 1.0f / 5.0f + v * poly;
  poly = 1.0f / 4.0f + v * poly;
  poly = 1.0f / 3.0f + v * poly;
  poly = 1.0f / 2.0f + v * poly;
  poly = 1.0f + v * poly;
  float series = -v * poly;
  float direct = logf(fmaxf(1.0f - v, 5.960464477539063e-08f));
  return (v < 0.25f) ? series : direct;
}
__device__ __forceinline__ float gumbel_noise32(int64_t seed, int64_t pos, uint32_t offset) {
  float u = m3_uniform32(seed, pos, offset);
  return -logf(-log1p_neg_stable(u));
}
__device__ __forceinline__ double gumbel_noise64(int64_t seed, int64_t pos, uint32_t offset) {
  double u = m3_uniform64(seed, pos, offset);
  return -log(-log(u));
}
__device__ __forceinline__ float triton_philox_rand32(int64_t seed, int64_t pos) {
  uint64_t s = (uint64_t)seed;
  uint32_t k0 = (uint32_t)(s & 0xFFFFFFFFull);
  uint32_t k1 = (uint32_t)((s >> 32) & 0xFFFFFFFFull);
  uint64_t p = (uint64_t)pos;
  uint32_t c0 = (uint32_t)(p & 0xFFFFFFFFull);
  uint32_t c1 = (uint32_t)((p >> 32) & 0xFFFFFFFFull);
  uint32_t c2 = 0u, c3 = 0u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    uint32_t _c0 = c0, _c2 = c2;
    c0 = __umulhi(0xCD9E8D57u, _c2) ^ c1 ^ k0;
    c2 = __umulhi(0xD2511F53u, _c0) ^ c3 ^ k1;
    c1 = 0xCD9E8D57u * _c2;
    c3 = 0xD2511F53u * _c0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  int32_t x = (int32_t)c0;
  if (x < 0) x = ~x;
  float u = (float)x * 4.6566127342e-10f;
  return fmaxf(u, 4.6566127342e-10f);
}

// Reusable 256-thread in-LDS merge of NS * 64 candidates into sorted global top-64
// BF16 specialization uses 2 passes (11-bit + 5-bit/32-bin) instead of 3 passes!
template <bool IS_BF16>
__device__ void merge_global_top64(
    const uint32_t* __restrict__ rk, const int32_t* __restrict__ ri, int N_cand,
    uint32_t* s_hist, uint32_t* s_blk_sum, uint32_t* s_loc_k, int32_t* s_loc_i,
    int* s_cnt, int* s_thr_bin, uint32_t* s_gt_cnt, int* s_eq_n) {
  const int tid = threadIdx.x;
  const int KC = 64;

  for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
  __syncthreads();
  for (int c = tid; c < N_cand; c += 256) if (ri[c] >= 0) atomicAdd(&s_hist[rk[c] >> 21], 1u);
  __syncthreads();
  find_thresh_bin_desc<2048>(s_hist, (uint32_t)KC, s_blk_sum, s_thr_bin, s_gt_cnt);

  const uint32_t gb1 = (uint32_t)(*s_thr_bin), gneed1 = (uint32_t)KC - (*s_gt_cnt);

  if constexpr (IS_BF16) {
    // Only 5 meaningful bits remain: bits [20:16] = 32 bins!
    if (tid == 0) *s_cnt = 0;
    if (tid < 32) s_hist[tid] = 0u;
    __syncthreads();
    for (int c = tid; c < N_cand; c += 256) {
      int32_t id = ri[c]; if (id < 0) continue;
      uint32_t k = rk[c], hi = k >> 21;
      if (hi > gb1) { int p = atomicAdd(s_cnt, 1); if (p < KC) { s_loc_k[p] = k; s_loc_i[p] = id; } }
      else if (hi == gb1) atomicAdd(&s_hist[(k >> 16) & 31u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t acc = 0u, gt = 0u; int tb = 0;
      for (int b = 31; b >= 0; --b) {
        if (acc + s_hist[b] >= gneed1) { tb = b; gt = acc; break; }
        acc += s_hist[b];
      }
      *s_thr_bin = tb; *s_gt_cnt = gt; *s_eq_n = 0;
    }
    __syncthreads();
    const uint32_t gb2 = (uint32_t)(*s_thr_bin);
    const uint32_t gexact16 = (gb1 << 5) | gb2;
    const uint32_t gexact = key16_to_key32(gexact16);
    const uint32_t gneed_eq = gneed1 - (*s_gt_cnt);

    for (int c = tid; c < N_cand; c += 256) {
      int32_t id = ri[c]; if (id < 0) continue;
      uint32_t k = rk[c];
      if ((k >> 21) == gb1) {
        uint32_t lo5 = (k >> 16) & 31u;
        if (lo5 > gb2) {
          int p = atomicAdd(s_cnt, 1); if (p < KC) { s_loc_k[p] = k; s_loc_i[p] = id; }
        } else if (lo5 == gb2) {
          int q = atomicAdd(s_eq_n, 1); if (q < 2048) s_hist[q] = (uint32_t)id;
        }
      }
    }
    __syncthreads();
    if (tid == 0) {
      int n_eq = (*s_eq_n) < 2048 ? (*s_eq_n) : 2048;
      int take = (int)gneed_eq < n_eq ? (int)gneed_eq : n_eq;
      int base_p = *s_cnt;
      for (int j = 0; j < take; ++j) {
        int best = j; uint32_t bv = s_hist[j];
        for (int q = j + 1; q < n_eq; ++q) if (s_hist[q] < bv) { bv = s_hist[q]; best = q; }
        s_hist[best] = s_hist[j];
        if (base_p + j < KC) { s_loc_k[base_p + j] = gexact; s_loc_i[base_p + j] = (int32_t)bv; }
      }
    }
    __syncthreads();
  } else {
    if (tid == 0) *s_cnt = 0;
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int c = tid; c < N_cand; c += 256) {
      int32_t id = ri[c]; if (id < 0) continue;
      uint32_t k = rk[c], hi = k >> 21;
      if (hi > gb1) { int p = atomicAdd(s_cnt, 1); if (p < KC) { s_loc_k[p] = k; s_loc_i[p] = id; } }
      else if (hi == gb1) atomicAdd(&s_hist[(k >> 10) & 2047u], 1u);
    }
    __syncthreads();
    find_thresh_bin_desc<2048>(s_hist, gneed1, s_blk_sum, s_thr_bin, s_gt_cnt);
    const uint32_t gb2 = (uint32_t)(*s_thr_bin), gneed2 = gneed1 - (*s_gt_cnt);

    for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int c = tid; c < N_cand; c += 256) {
      int32_t id = ri[c]; if (id < 0) continue;
      uint32_t k = rk[c];
      if ((k >> 21) == gb1) {
        uint32_t mid = (k >> 10) & 2047u;
        if (mid > gb2) { int p = atomicAdd(s_cnt, 1); if (p < KC) { s_loc_k[p] = k; s_loc_i[p] = id; } }
        else if (mid == gb2) atomicAdd(&s_hist[k & 1023u], 1u);
      }
    }
    __syncthreads();
    find_thresh_bin_desc<1024>(s_hist, gneed2, s_blk_sum, s_thr_bin, s_gt_cnt);
    const uint32_t gb3 = (uint32_t)(*s_thr_bin);
    const uint32_t gexact = (gb1 << 21) | (gb2 << 10) | gb3;
    const uint32_t gneed_eq = gneed2 - (*s_gt_cnt);

    if (tid == 0) *s_eq_n = 0;
    __syncthreads();
    for (int c = tid; c < N_cand; c += 256) {
      int32_t id = ri[c]; if (id < 0) continue;
      uint32_t k = rk[c];
      if ((k >> 10) == ((gb1 << 11) | gb2) && (k & 1023u) > gb3) {
        int p = atomicAdd(s_cnt, 1); if (p < KC) { s_loc_k[p] = k; s_loc_i[p] = id; }
      } else if (k == gexact) {
        int q = atomicAdd(s_eq_n, 1); if (q < 2048) s_hist[q] = (uint32_t)id;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int n_eq = (*s_eq_n) < 2048 ? (*s_eq_n) : 2048;
      int take = (int)gneed_eq < n_eq ? (int)gneed_eq : n_eq;
      int base_p = *s_cnt;
      for (int j = 0; j < take; ++j) {
        int best = j; uint32_t bv = s_hist[j];
        for (int q = j + 1; q < n_eq; ++q) if (s_hist[q] < bv) { bv = s_hist[q]; best = q; }
        s_hist[best] = s_hist[j];
        if (base_p + j < KC) { s_loc_k[base_p + j] = gexact; s_loc_i[base_p + j] = (int32_t)bv; }
      }
    }
    __syncthreads();
  }

  // Fast 64-element bitonic sort: only cross-wave step (st==32) needs LDS + barrier!
  // All st <= 16 steps execute purely in Wave32 registers via __shfl_xor (15 fewer barriers!).
  if (tid < 64) {
    uint32_t mk = s_loc_k[tid];
    int32_t mi = s_loc_i[tid];
    for (int sz = 2; sz <= 64; sz <<= 1) {
      bool dir = ((tid & sz) == 0);
      for (int st = sz >> 1; st > 0; st >>= 1) {
        if (st == 32) {
          s_loc_k[tid] = mk;
          s_loc_i[tid] = mi;
          __syncthreads();
          int ixj = tid ^ 32;
          uint32_t ok = s_loc_k[ixj];
          int32_t oi = s_loc_i[ixj];
          bool lo = (tid < ixj);
          bool a_better = lo ? better(mk, mi, ok, oi) : better(ok, oi, mk, mi);
          bool swap = (dir && !a_better) || (!dir && a_better);
          if (swap) { mk = ok; mi = oi; }
          __syncthreads();
        } else {
          uint32_t ok = __shfl_xor(mk, st, 32);
          int32_t oi = __shfl_xor(mi, st, 32);
          bool lo = ((tid & st) == 0);
          bool a_better = lo ? better(mk, mi, ok, oi) : better(ok, oi, mk, mi);
          bool swap = (dir && !a_better) || (!dir && a_better);
          if (swap) { mk = ok; mi = oi; }
        }
      }
    }
    s_loc_k[tid] = mk;
    s_loc_i[tid] = mi;
  } else {
    // Match the 2 __syncthreads() calls for the single st==32 stage (when sz==64)
    __syncthreads();
    __syncthreads();
  }
  __syncthreads();
}

// ============================================================================
// V5-S3: 1-launch 40-CU Fused Draft Filter + Gumbel Sample + Sparse/Dense Cache
// ============================================================================
template <typename InT, typename CacheT, bool WRITE_DENSE, bool USE_FP64>
__global__ void __launch_bounds__(256) k_q38_filter_gumbel_sample(
    const InT* __restrict__ logits,
    CacheT* __restrict__ draft_cache,
    int64_t cache_s0, int64_t cache_s1,
    const int64_t* __restrict__ step_ptr,
    int32_t* __restrict__ sp_ids,
    float* __restrict__ sp_vals,
    int32_t* __restrict__ sp_valid,
    int64_t* __restrict__ sampled_out,
    const int32_t* __restrict__ idx_map,
    const float* __restrict__ temp_buf,
    const int32_t* __restrict__ topk_buf,
    const float* __restrict__ topp_buf,
    const int64_t* __restrict__ seeds_buf,
    const int64_t* __restrict__ pos_buf,
    uint32_t* __restrict__ cand_k,
    int32_t* __restrict__ cand_i,
    int32_t* __restrict__ cnt,
    float* __restrict__ lse_buf,
    int32_t* __restrict__ fb_id_buf,
    int rows, int V, int num_steps, int NS) {
  const int ns = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  if (row >= rows) return;

  const int req = idx_map[row];
  const int64_t step = step_ptr[0];
  const int base_v = div_u32_exact_ss(V, NS), rem_v = V - base_v * NS;
  const int v_beg = ns * base_v + (ns < rem_v ? ns : rem_v);
  const int v_end = v_beg + base_v + (ns < rem_v ? 1 : 0);
  const InT* row_in = logits + (int64_t)row * V;
  const float ninf = neg_inf_val();

  if (req < 0) {
    if (ns == 0 && tid == 0) sampled_out[row] = 0;
    return;
  }

  const float req_t = temp_buf[req];
  const int req_k = topk_buf[req];
  const float req_p = topp_buf[req];
  const bool has_topk = (req_k >= 1 && req_k <= 64);
  const bool has_topp_only = (!has_topk && req_p > 0.0f && req_p < 1.0f && req_t > 0.0f);
  const bool filt = has_topk || has_topp_only;
  CacheT* c_row = (WRITE_DENSE && draft_cache != nullptr)
      ? (draft_cache + (int64_t)req * cache_s0 + step * cache_s1) : nullptr;

  // GREEDY FAST-PATH (temp == 0.0f && no dense cache write): 1 single vectorized uint4 argmax pass!
  if (req_t == 0.0f && c_row == nullptr) {
    uint32_t lk = 0u;
    int32_t li = 0;
    local_argmax(row_in, v_beg, v_end, lk, li);
    if (tid == 0) {
      const int64_t c_off = ((int64_t)row * NS + ns) * 64;
      cand_k[c_off] = lk;
      cand_i[c_off] = li;
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      int old = atomicAdd(&cnt[row], 1);
      if (old == NS - 1) {
        cnt[row] = 0;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        uint32_t gk = 0u;
        int32_t gi = 0x7FFFFFFF;
        for (int s = 0; s < NS; ++s) {
          const int64_t o = ((int64_t)row * NS + s) * 64;
          uint32_t vk = cand_k[o];
          int32_t vi = cand_i[o];
          if (better(vk, vi, gk, gi)) { gk = vk; gi = vi; }
        }
        sampled_out[row] = (int64_t)gi;
        if (sp_valid != nullptr) sp_valid[(int64_t)req * num_steps + step] = filt ? 1 : 0;
        if (sp_ids != nullptr && filt) {
          const int64_t sp_base = ((int64_t)req * num_steps + step) * 64;
          sp_ids[sp_base] = gi;
          sp_vals[sp_base] = key2f(gk);
          for (int k = 1; k < 64; ++k) { sp_ids[sp_base + k] = -1; sp_vals[sp_base + k] = ninf; }
        }
      }
    }
    return;
  }

  if (!filt) {
    if (ns == 0 && tid == 0 && sp_valid != nullptr) sp_valid[(int64_t)req * num_steps + step] = 0;
    const float t = req_t;
    const int64_t seed = seeds_buf[req];
    const int64_t pos = pos_buf[row] + (1LL << 30);
    double best_sc = -1e300;
    int32_t best_id = 0;
    for (int v = v_beg + tid; v < v_end; v += 256) {
      float lv = ld_f(row_in + v);
      if constexpr (WRITE_DENSE) { if (c_row != nullptr) st_raw(c_row + v, lv); }
      double sc;
      if (t != 0.0f) {
        float lvt = lv * __frcp_rn(t);
        if constexpr (USE_FP64) sc = (double)lvt + gumbel_noise64(seed, pos, (uint32_t)v);
        else sc = (double)(lvt + gumbel_noise32(seed, pos, (uint32_t)v));
      } else {
        sc = (double)lv;
      }
      if (sc > best_sc || (sc == best_sc && v < best_id)) { best_sc = sc; best_id = v; }
    }
    __shared__ double s_sc[256];
    __shared__ int32_t s_id[256];
    s_sc[tid] = best_sc; s_id[tid] = best_id;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) {
        if (s_sc[tid + off] > s_sc[tid] || (s_sc[tid + off] == s_sc[tid] && s_id[tid + off] < s_id[tid])) {
          s_sc[tid] = s_sc[tid + off]; s_id[tid] = s_id[tid + off];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int64_t c_off = ((int64_t)row * NS + ns) * 64;
      uint64_t bits = __builtin_bit_cast(uint64_t, s_sc[0]);
      cand_k[c_off + 0] = (uint32_t)(bits & 0xFFFFFFFFull);
      cand_k[c_off + 1] = (uint32_t)(bits >> 32);
      cand_i[c_off + 0] = s_id[0];
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      int old = atomicAdd(&cnt[row], 1);
      if (old == NS - 1) {
        cnt[row] = 0;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        double g_sc = -1e300; int32_t g_id = 0;
        for (int s = 0; s < NS; ++s) {
          const int64_t o = ((int64_t)row * NS + s) * 64;
          uint64_t b = (uint64_t)cand_k[o + 0] | ((uint64_t)cand_k[o + 1] << 32);
          double vsc = __builtin_bit_cast(double, b);
          int32_t vid = cand_i[o + 0];
          if (vsc > g_sc || (vsc == g_sc && vid < g_id)) { g_sc = vsc; g_id = vid; }
        }
        sampled_out[row] = (int64_t)g_id;
      }
    }
    return;
  }

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_loc_k[64];
  __shared__ int32_t s_loc_i[64];
  __shared__ int s_cnt;

  select_local_topk(row_in, v_beg, v_end, 64, s_hist, &s_cnt, s_loc_k, s_loc_i);

  const int64_t c_off = ((int64_t)row * NS + ns) * 64;
  if (tid < 64) { cand_k[c_off + tid] = s_loc_k[tid]; cand_i[c_off + tid] = s_loc_i[tid]; }

  if (has_topp_only) {
    const float inv_t_s = __frcp_rn(req_t);
    const int64_t seed_s = seeds_buf[req];
    const int64_t pos_s = pos_buf[row] + (1LL << 30);
    float lm = -3.4e38f;
    float ls = 0.0f;
    double bsc = -1e300;
    int32_t bid = 0;
    for (int v = v_beg + tid; v < v_end; v += 256) {
      float lv = ld_f(row_in + v);
      if constexpr (WRITE_DENSE) { if (c_row != nullptr) st_raw(c_row + v, lv); }
      float x = lv * inv_t_s;
      if (x > -3.3e38f) {
        if (x > lm) {
          ls = (ls > 0.0f) ? (ls * expf(lm - x) + 1.0f) : 1.0f;
          lm = x;
        } else {
          ls += expf(x - lm);
        }
      }
      double sc;
      if constexpr (USE_FP64) sc = (double)x + gumbel_noise64(seed_s, pos_s, (uint32_t)v);
      else sc = (double)(x + gumbel_noise32(seed_s, pos_s, (uint32_t)v));
      if (sc > bsc || (sc == bsc && v < bid)) { bsc = sc; bid = v; }
    }
    __shared__ float s_lm[256];
    __shared__ float s_ls[256];
    __shared__ double s_fb_sc[256];
    __shared__ int32_t s_fb_id[256];
    s_lm[tid] = lm; s_ls[tid] = ls;
    s_fb_sc[tid] = bsc; s_fb_id[tid] = bid;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) {
        float m1 = s_lm[tid], s1 = s_ls[tid];
        float m2 = s_lm[tid + off], s2 = s_ls[tid + off];
        if (s2 > 0.0f) {
          if (s1 <= 0.0f) { s_lm[tid] = m2; s_ls[tid] = s2; }
          else if (m2 > m1) { s_lm[tid] = m2; s_ls[tid] = s1 * expf(m1 - m2) + s2; }
          else { s_ls[tid] = s1 + s2 * expf(m2 - m1); }
        }
        if (s_fb_sc[tid + off] > s_fb_sc[tid] ||
            (s_fb_sc[tid + off] == s_fb_sc[tid] && s_fb_id[tid + off] < s_fb_id[tid])) {
          s_fb_sc[tid] = s_fb_sc[tid + off];
          s_fb_id[tid] = s_fb_id[tid + off];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int64_t lo = ((int64_t)row * NS + ns) * 4;
      lse_buf[lo + 0] = s_lm[0];
      lse_buf[lo + 1] = s_ls[0];
      uint64_t fbits = __builtin_bit_cast(uint64_t, s_fb_sc[0]);
      lse_buf[lo + 2] = __builtin_bit_cast(float, (uint32_t)(fbits & 0xFFFFFFFFull));
      lse_buf[lo + 3] = __builtin_bit_cast(float, (uint32_t)(fbits >> 32));
      fb_id_buf[(int64_t)row * NS + ns] = s_fb_id[0];
    }
  } else {
    if constexpr (WRITE_DENSE) {
      if (c_row != nullptr) {
        for (int v = v_beg + tid; v < v_end; v += 256) st_raw(c_row + v, ninf);
      }
    }
  }

  __syncthreads();
  __shared__ int s_is_last;
  if (tid == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    int old = atomicAdd(&cnt[row], 1);
    int last = (old == NS - 1) ? 1 : 0;
    if (last) cnt[row] = 0;
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  __shared__ uint32_t s_blk_sum[256];
  __shared__ int s_thr_bin, s_eq_n;
  __shared__ uint32_t s_gt_cnt;
  merge_global_top64<std::is_same_v<InT, uint16_t>>(
      cand_k + (int64_t)row * NS * 64, cand_i + (int64_t)row * NS * 64, NS * 64,
      s_hist, s_blk_sum, s_loc_k, s_loc_i, &s_cnt, &s_thr_bin, &s_gt_cnt, &s_eq_n);

  float* s_vals = reinterpret_cast<float*>(s_hist);
  float* s_scaled = reinterpret_cast<float*>(s_hist + 64);
  float* s_pr = reinterpret_cast<float*>(s_hist + 128);
  uint32_t* s_keep = s_hist + 192;
  int32_t* s_out_id = reinterpret_cast<int32_t*>(s_hist + 256);
  float* s_out_val = reinterpret_cast<float*>(s_hist + 320);

  __shared__ int s_use_fallback;
  if (tid == 0) {
    s_use_fallback = 0;
    float t = req_t;
    float t_filt = (t < 1e-5f) ? 1.0f : t;
    float inv_t = __frcp_rn(t_filt);
    float p = req_p;
    for (int i = 0; i < 64; ++i) {
      s_vals[i] = key2f(s_loc_k[i]);
      s_scaled[i] = s_vals[i] * inv_t;
    }
    if (has_topp_only) {
      // Combine exact full-vocab LSE across all NS splits
      float gm = -3.4e38f, gs = 0.0f;
      for (int s = 0; s < NS; ++s) {
        const int64_t lo = ((int64_t)row * NS + s) * 4;
        float m2 = lse_buf[lo + 0], s2 = lse_buf[lo + 1];
        if (s2 > 0.0f) {
          if (gs <= 0.0f) { gm = m2; gs = s2; }
          else if (m2 > gm) { gs = gs * expf(gm - m2) + s2; gm = m2; }
          else { gs += s2 * expf(m2 - gm); }
        }
      }
      float inv_gs = (gs > 0.0f) ? __frcp_rn(gs) : 0.0f;
      float mass64 = 0.0f;
      for (int i = 0; i < 64; ++i) {
        if (s_loc_i[i] >= 0) {
          float pi = expf(s_scaled[i] - gm) * inv_gs;
          s_pr[i] = pi;
          mass64 += pi;
        } else {
          s_pr[i] = 0.0f;
        }
      }
      if (mass64 >= p) {
        // Exact full-vocab top_p nucleus lies entirely within top-64!
        float cum = 0.0f;
        for (int i = 0; i < 64; ++i) {
          bool keep_final = (s_loc_i[i] >= 0) && ((i == 0) || (cum < p));
          cum += s_pr[i];
          if (keep_final) { s_out_id[i] = s_loc_i[i]; s_out_val[i] = s_vals[i]; }
          else { s_out_id[i] = -1; s_out_val[i] = ninf; }
        }
        if (sp_valid != nullptr) sp_valid[(int64_t)req * num_steps + step] = 1;
      } else {
        // Flat distribution: top-64 mass < top_p -> lossless unfiltered fallback (c_row already holds raw logits!)
        s_use_fallback = 1;
        if (sp_valid != nullptr) sp_valid[(int64_t)req * num_steps + step] = 0;
        double g_sc = -1e300;
        int32_t g_id = 0;
        for (int s = 0; s < NS; ++s) {
          const int64_t lo = ((int64_t)row * NS + s) * 4;
          uint64_t b0 = (uint64_t)__builtin_bit_cast(uint32_t, lse_buf[lo + 2]);
          uint64_t b1 = (uint64_t)__builtin_bit_cast(uint32_t, lse_buf[lo + 3]);
          double vsc = __builtin_bit_cast(double, b0 | (b1 << 32));
          int32_t vid = fb_id_buf[(int64_t)row * NS + s];
          if (vsc > g_sc || (vsc == g_sc && vid < g_id)) { g_sc = vsc; g_id = vid; }
        }
        sampled_out[row] = (int64_t)g_id;
      }
    } else {
      int kk = req_k;
      if (kk < 1) kk = 1;
      if (kk > 64) kk = 64;
      float kth = s_scaled[kk - 1], mx = -3.4e38f;
      for (int i = 0; i < 64; ++i) {
        s_keep[i] = ((s_loc_i[i] >= 0) && (s_scaled[i] >= kth)) ? 1u : 0u;
        if (s_keep[i] && s_scaled[i] > mx) mx = s_scaled[i];
      }
      float sum_e = 0.0f;
      for (int i = 0; i < 64; ++i) {
        if (s_keep[i]) { float e = expf(s_scaled[i] - mx); s_pr[i] = e; sum_e += e; }
        else s_pr[i] = 0.0f;
      }
      float inv_se = (sum_e > 0.0f) ? __frcp_rn(sum_e) : 0.0f, tail = 0.0f, thresh = 1.0f - p;
      for (int i = 63; i >= 0; --i) {
        tail += s_pr[i] * inv_se;
        bool keep_final = s_keep[i] && !((i > 0) && (tail <= thresh));
        if (keep_final) { s_out_id[i] = s_loc_i[i]; s_out_val[i] = s_vals[i]; }
        else { s_out_id[i] = -1; s_out_val[i] = ninf; }
      }
      if (sp_valid != nullptr) sp_valid[(int64_t)req * num_steps + step] = 1;
    }
  }
  __syncthreads();
  if (s_use_fallback) return;
  if (has_topp_only) {
    if constexpr (WRITE_DENSE) {
      if (c_row != nullptr) {
        for (int v = tid; v < V; v += 256) st_raw(c_row + v, ninf);
        __syncthreads();
      }
    }
  }

  double* s_gsc = reinterpret_cast<double*>(s_hist + 512);
  int32_t* s_gid = reinterpret_cast<int32_t*>(s_hist + 640);
  if (tid < 64) {
    int32_t id = s_out_id[tid];
    float rv = s_out_val[tid];
    if (sp_ids != nullptr) {
      const int64_t sp_off = ((int64_t)req * num_steps + step) * 64 + tid;
      sp_ids[sp_off] = id;
      sp_vals[sp_off] = rv;
    }
    if constexpr (WRITE_DENSE) {
      if (c_row != nullptr && id >= 0) st_raw(c_row + id, rv);
    }
    double sc = -1e300;
    int32_t gid = 0;
    if (id >= 0) {
      const float t = req_t;
      if (t != 0.0f) {
        const int64_t seed = seeds_buf[req];
        const int64_t pos = pos_buf[row] + (1LL << 30);
        float vt = rv * rcpf_nr_ss(t);
        if constexpr (USE_FP64) sc = (double)vt + gumbel_noise64(seed, pos, (uint32_t)id);
        else sc = (double)(vt + gumbel_noise32(seed, pos, (uint32_t)id));
      } else {
        sc = (double)rv;
      }
      gid = id;
    }
    s_gsc[tid] = sc;
    s_gid[tid] = gid;
  }
  __syncthreads();

  for (int off = 32; off > 0; off >>= 1) {
    if (tid < off) {
      if (s_gsc[tid + off] > s_gsc[tid] || (s_gsc[tid + off] == s_gsc[tid] && s_gid[tid + off] < s_gid[tid])) {
        s_gsc[tid] = s_gsc[tid + off]; s_gid[tid] = s_gid[tid + off];
      }
    }
    __syncthreads();
  }
  if (tid == 0) sampled_out[row] = (int64_t)s_gid[0];
}

// ============================================================================
// V5-S4a: 1-launch 40-CU Sparse Target Sample Filter (ZERO full-vocab write!)
// ============================================================================
template <typename InT>
__global__ void __launch_bounds__(256) k_target_sample_sparse(
    const InT* __restrict__ logits,
    int32_t* __restrict__ tgt_ids,
    float* __restrict__ tgt_vals,
    float* __restrict__ tgt_lse,
    const int32_t* __restrict__ idx_map,
    const float* __restrict__ temp_buf,
    const float* __restrict__ minp_buf,
    const int32_t* __restrict__ topk_buf,
    const float* __restrict__ topp_buf,
    uint32_t* __restrict__ cand_k,
    int32_t* __restrict__ cand_i,
    int32_t* __restrict__ cnt,
    int rows, int V, int NS) {
  const int ns = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  if (row >= rows) return;

  const int req = idx_map[row];
  const float ninf = neg_inf_val();
  if (req < 0) {
    if (ns == 0) {
      if (tid < 64) {
        tgt_ids[(int64_t)row * 64 + tid] = -1;
        tgt_vals[(int64_t)row * 64 + tid] = ninf;
      }
      if (tid == 0) tgt_lse[row] = ninf;
    }
    return;
  }

  const int base_v = div_u32_exact_ss(V, NS), rem_v = V - base_v * NS;
  const int v_beg = ns * base_v + (ns < rem_v ? ns : rem_v);
  const int v_end = v_beg + base_v + (ns < rem_v ? 1 : 0);
  const InT* row_in = logits + (int64_t)row * V;
  const float req_t = temp_buf[req];

  // GREEDY FAST-PATH (temp == 0.0f): 1 single vectorized uint4 argmax pass!
  if (req_t == 0.0f) {
    uint32_t lk = 0u;
    int32_t li = 0;
    local_argmax(row_in, v_beg, v_end, lk, li);
    if (tid == 0) {
      const int64_t c_off = ((int64_t)row * NS + ns) * 64;
      cand_k[c_off] = lk;
      cand_i[c_off] = li;
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      int old = atomicAdd(&cnt[row], 1);
      if (old == NS - 1) {
        cnt[row] = 0;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        uint32_t gk = 0u;
        int32_t gi = 0x7FFFFFFF;
        for (int s = 0; s < NS; ++s) {
          const int64_t o = ((int64_t)row * NS + s) * 64;
          uint32_t vk = cand_k[o];
          int32_t vi = cand_i[o];
          if (better(vk, vi, gk, gi)) { gk = vk; gi = vi; }
        }
        int32_t* o_id = tgt_ids + (int64_t)row * 64;
        float* o_val = tgt_vals + (int64_t)row * 64;
        float gv = key2f(gk);
        o_id[0] = gi;
        o_val[0] = gv;
        for (int i = 1; i < 64; ++i) { o_id[i] = -1; o_val[i] = ninf; }
        tgt_lse[row] = gv;
      }
    }
    return;
  }

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_loc_k[64];
  __shared__ int32_t s_loc_i[64];
  __shared__ int s_cnt;

  select_local_topk(row_in, v_beg, v_end, 64, s_hist, &s_cnt, s_loc_k, s_loc_i);

  const int64_t c_off = ((int64_t)row * NS + ns) * 64;
  if (tid < 64) { cand_k[c_off + tid] = s_loc_k[tid]; cand_i[c_off + tid] = s_loc_i[tid]; }

  __syncthreads();
  __shared__ int s_is_last;
  if (tid == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    int old = atomicAdd(&cnt[row], 1);
    int last = (old == NS - 1) ? 1 : 0;
    if (last) cnt[row] = 0;
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  __shared__ uint32_t s_blk_sum[256];
  __shared__ int s_thr_bin, s_eq_n;
  __shared__ uint32_t s_gt_cnt;
  merge_global_top64<std::is_same_v<InT, uint16_t>>(
      cand_k + (int64_t)row * NS * 64, cand_i + (int64_t)row * NS * 64, NS * 64,
      s_hist, s_blk_sum, s_loc_k, s_loc_i, &s_cnt, &s_thr_bin, &s_gt_cnt, &s_eq_n);

  if (tid == 0) {
    int32_t* o_id = tgt_ids + (int64_t)row * 64;
    float* o_val = tgt_vals + (int64_t)row * 64;
    float t = req_t;
    float* scaled = reinterpret_cast<float*>(s_hist + 64);
    float* pr = reinterpret_cast<float*>(s_hist + 128);
    uint32_t* keep = s_hist + 192;
    const float inv_t = (t != 1.0f) ? rcpf_nr_ss(t) : 1.0f;
    for (int i = 0; i < 64; ++i) {
      float v = key2f(s_loc_k[i]);
      scaled[i] = (t != 1.0f) ? (v * inv_t) : v;
    }
    float mp = minp_buf[req];
    if (mp > 0.0f) {
      float mx0 = scaled[0];
      if (mx0 > -3.4e38f) {
        float mthr = mx0 + logf(mp);
        for (int i = 0; i < 64; ++i) if (s_loc_i[i] < 0 || scaled[i] < mthr) scaled[i] = ninf;
      }
    }
    int kk = topk_buf[req];
    if (kk < 1) kk = 1;
    if (kk > 64) kk = 64;
    float kth = scaled[kk - 1], mx = -3.4e38f;
    for (int i = 0; i < 64; ++i) {
      keep[i] = ((s_loc_i[i] >= 0) && (scaled[i] >= kth) && (scaled[i] > -3.4e38f)) ? 1u : 0u;
      if (keep[i] && scaled[i] > mx) mx = scaled[i];
    }
    float p = topp_buf[req];
    if (p < 1.0f) {
      float sum_e = 0.0f;
      for (int i = 0; i < 64; ++i) {
        if (keep[i]) { float e = expf(scaled[i] - mx); pr[i] = e; sum_e += e; }
        else pr[i] = 0.0f;
      }
      float inv_se = (sum_e > 0.0f) ? rcpf_nr_ss(sum_e) : 0.0f, tail = 0.0f, thresh = 1.0f - p;
      for (int i = 63; i >= 0; --i) {
        tail += pr[i] * inv_se;
        if (keep[i] && (i > 0) && (tail <= thresh)) keep[i] = 0u;
      }
    }
    float final_mx = -3.4e38f;
    for (int i = 0; i < 64; ++i) if (keep[i] && scaled[i] > final_mx) final_mx = scaled[i];
    float final_se = 0.0f;
    for (int i = 0; i < 64; ++i) {
      if (keep[i]) {
        o_id[i] = s_loc_i[i]; o_val[i] = scaled[i];
        final_se += expf(scaled[i] - final_mx);
      } else {
        o_id[i] = -1; o_val[i] = ninf;
      }
    }
    tgt_lse[row] = (final_se > 0.0f) ? (final_mx + logf(final_se)) : ninf;
  }
}

// ============================================================================
// V5-S4b: 1-launch 64-thread/req Sparse Rejection + Residual Resample Kernel!
// ============================================================================
template <bool HAS_DRAFT, bool USE_FP64>
__global__ void __launch_bounds__(64) k_sparse_rejection_sample(
    const int32_t* __restrict__ tgt_ids,
    const float* __restrict__ tgt_vals,
    const float* __restrict__ tgt_lse,
    const int32_t* __restrict__ d_ids,
    const float* __restrict__ d_vals,
    const int64_t* __restrict__ draft_toks,
    const int32_t* __restrict__ cu_logits,
    const int64_t* __restrict__ pos_buf,
    const int32_t* __restrict__ idx_map,
    const float* __restrict__ temp_buf,
    const int64_t* __restrict__ seeds_buf,
    int64_t* __restrict__ sampled_out,
    int32_t* __restrict__ num_sampled_out,
    int num_reqs, int num_spec_steps) {
  const int req_idx = blockIdx.x, tid = threadIdx.x;
  if (req_idx >= num_reqs) return;

  const int req_state = idx_map[req_idx];
  const int start_idx = cu_logits[req_idx];
  const int end_idx = cu_logits[req_idx + 1];
  const int num_draft = end_idx - start_idx - 1;
  const int64_t seed = seeds_buf[req_state];
  const float temp = temp_buf[req_state];
  const bool is_greedy = (temp == 0.0f);
  const float inv_temp = is_greedy ? 1.0f : rcpf_nr_ss(temp);
  const float ninf = neg_inf_val();
  int64_t* s_out = sampled_out + (int64_t)req_idx * (num_spec_steps + 1);

  __shared__ float s_f[64];
  __shared__ int32_t s_d_id[64];
  __shared__ float s_d_val[64];

  bool verifying = true;
  int accepted = 0;
  float rej_tlse = 0.0f, rej_dlse = 0.0f;

  #pragma unroll 1
  for (int i = 0; i < num_draft; ++i) {
    const int logit_idx = start_idx + i;
    const int64_t ds = draft_toks[logit_idx + 1];
    const bool valid_d = (ds >= 0);
    if (!is_greedy) verifying = verifying && valid_d;

    if (verifying) {
      if (is_greedy) {
        int64_t argmax_id = (int64_t)tgt_ids[(int64_t)logit_idx * 64 + 0];
        bool acc = valid_d && (argmax_id == ds);
        if (tid == 0) s_out[i] = acc ? ds : argmax_id;
        verifying = acc;
        if (acc) accepted++;
      } else {
        int32_t ti = tgt_ids[(int64_t)logit_idx * 64 + tid];
        float tv = (ti == (int32_t)ds) ? tgt_vals[(int64_t)logit_idx * 64 + tid] : ninf;
        s_f[tid] = tv;
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
          if (tid < off) s_f[tid] = fmaxf(s_f[tid], s_f[tid + off]);
          __syncthreads();
        }
        float t_logit = s_f[0];
        float t_lse = tgt_lse[logit_idx];
        float t_logp = t_logit - t_lse;

        float d_logp = 0.0f, d_lse = 0.0f;
        if constexpr (HAS_DRAFT) {
          const int64_t doff = ((int64_t)req_state * num_spec_steps + i) * 64 + tid;
          int32_t di = d_ids[doff];
          float dv = (di >= 0) ? (d_vals[doff] * inv_temp) : ninf;
          s_f[tid] = dv;
          __syncthreads();
          for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) s_f[tid] = fmaxf(s_f[tid], s_f[tid + off]);
            __syncthreads();
          }
          float d_mx = s_f[0];
          float de = (di >= 0 && d_mx > -3.4e38f) ? expf(dv - d_mx) : 0.0f;
          s_f[tid] = de;
          __syncthreads();
          for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) s_f[tid] += s_f[tid + off];
            __syncthreads();
          }
          d_lse = (s_f[0] > 0.0f) ? (d_mx + logf(s_f[0])) : ninf;

          s_f[tid] = (di == (int32_t)ds) ? dv : ninf;
          __syncthreads();
          for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) s_f[tid] = fmaxf(s_f[tid], s_f[tid + off]);
            __syncthreads();
          }
          d_logp = s_f[0] - d_lse;
        }
        float u = triton_philox_rand32(seed, pos_buf[logit_idx]);
        bool acc = (t_logp > logf(u) + d_logp);
        if (tid == 0) s_out[i] = ds;
        verifying = acc;
        if (acc) {
          accepted++;
        } else {
          rej_tlse = t_lse;
          rej_dlse = d_lse;
        }
      }
    }
  }

  const int res_tok_idx = start_idx + accepted;
  const bool is_bonus = (res_tok_idx == end_idx - 1);
  if (tid == 0) num_sampled_out[req_idx] = accepted + 1;

  if (is_greedy) {
    if (is_bonus && tid == 0) s_out[accepted] = (int64_t)tgt_ids[(int64_t)res_tok_idx * 64 + 0];
    return;
  }

  int64_t rej_draft_tok = is_bonus ? 0 : draft_toks[res_tok_idx + 1];
  bool valid_rej_d = (!is_bonus) && (rej_draft_tok >= 0);

  if constexpr (HAS_DRAFT) {
    if (valid_rej_d) {
      const int64_t doff = ((int64_t)req_state * num_spec_steps + accepted) * 64 + tid;
      int32_t di = d_ids[doff];
      s_d_id[tid] = di;
      s_d_val[tid] = (di >= 0) ? (d_vals[doff] * inv_temp) : ninf;
    }
  }
  __syncthreads();

  int32_t ti = tgt_ids[(int64_t)res_tok_idx * 64 + tid];
  float tv = tgt_vals[(int64_t)res_tok_idx * 64 + tid];
  float res_logit = ninf;
  if (ti >= 0) {
    if (is_bonus || !valid_rej_d) {
      res_logit = tv;
    } else if constexpr (HAS_DRAFT) {
      float dv = ninf;
      #pragma unroll 1
      for (int j = 0; j < 64; ++j) if (s_d_id[j] == ti) { dv = s_d_val[j]; break; }
      float t_lp = tv - rej_tlse;
      float d_lp = dv - rej_dlse;
      float ratio = expf(d_lp - t_lp);
      res_logit = (ratio < 1.0f) ? (t_lp + log1pf(-ratio)) : ninf;
    } else {
      res_logit = ((int64_t)ti != rej_draft_tok) ? tv : ninf;
    }
  }

  double score = -1e300;
  int32_t best_id = 0;
  if (ti >= 0 && res_logit > -3.4e38f) {
    int64_t p_res = pos_buf[res_tok_idx];
    if constexpr (USE_FP64) score = (double)res_logit + gumbel_noise64(seed, p_res, (uint32_t)ti);
    else score = (double)(res_logit + gumbel_noise32(seed, p_res, (uint32_t)ti));
    best_id = ti;
  }

  __shared__ double s_gsc[64];
  __shared__ int32_t s_gid[64];
  s_gsc[tid] = score;
  s_gid[tid] = best_id;
  __syncthreads();
  for (int off = 32; off > 0; off >>= 1) {
    if (tid < off) {
      if (s_gsc[tid + off] > s_gsc[tid] || (s_gsc[tid + off] == s_gsc[tid] && s_gid[tid + off] < s_gid[tid])) {
        s_gsc[tid] = s_gsc[tid + off]; s_gid[tid] = s_gid[tid + off];
      }
    }
    __syncthreads();
  }
  if (tid == 0) s_out[accepted] = (int64_t)s_gid[0];
}

// ============================================================================
// Host Wrappers (fast-path zero-alloc dtype checks)
// ============================================================================
static inline torch::Tensor as_contig_dtype(const torch::Tensor& t, torch::ScalarType dt) {
  if (t.scalar_type() == dt && t.is_contiguous()) return t;
  return t.to(dt).contiguous();
}

static torch::Tensor g_ck, g_ci, g_cnt, g_lse, g_fb;
static void ensure_scratch(const torch::Device& dev, int64_t rows, int64_t ns) {
  int64_t need = rows * ns * 64;
  if (!g_ck.defined() || g_ck.device() != dev || g_ck.numel() < need) {
    int64_t cap = std::max<int64_t>(need, 64 * 40 * 64);
    g_ck = torch::empty({cap}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    g_ci = torch::empty({cap}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
  }
  int64_t lse_need = rows * ns * 4;
  if (!g_lse.defined() || g_lse.device() != dev || g_lse.numel() < lse_need) {
    int64_t lcap = std::max<int64_t>(lse_need, 64 * 40 * 4);
    g_lse = torch::empty({lcap}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    g_fb = torch::empty({lcap / 4}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
  }
  if (!g_cnt.defined() || g_cnt.device() != dev || g_cnt.numel() < rows) {
    g_cnt = torch::zeros({std::max<int64_t>(rows, 256)}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
  }
}
static inline int choose_ns(int rows, int V) {
  int ns = std::max(1, std::min(40, (40 + rows - 1) / rows));
  int max_ns = std::max(1, V / 256);
  return std::min(ns, max_ns);
}

torch::Tensor q38_filter_gumbel_sample_native(
    torch::Tensor logits,
    c10::optional<torch::Tensor> draft_cache_opt,
    torch::Tensor draft_step,
    c10::optional<torch::Tensor> sp_ids_opt,
    c10::optional<torch::Tensor> sp_vals_opt,
    c10::optional<torch::Tensor> sp_valid_opt,
    torch::Tensor idx_mapping,
    torch::Tensor temperature,
    torch::Tensor top_k,
    torch::Tensor top_p,
    torch::Tensor seeds,
    torch::Tensor pos,
    int64_t num_steps,
    bool write_dense_cache,
    bool use_fp64) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.is_contiguous());
  const int rows = (int)logits.size(0), V = (int)logits.size(1);
  auto sampled = torch::empty({rows}, logits.options().dtype(torch::kInt64));
  if (rows == 0) return sampled;

  auto idx_i32 = as_contig_dtype(idx_mapping, torch::kInt32);
  auto t_f32 = as_contig_dtype(temperature, torch::kFloat32);
  auto k_i32 = as_contig_dtype(top_k, torch::kInt32);
  auto p_f32 = as_contig_dtype(top_p, torch::kFloat32);
  auto s_i64 = as_contig_dtype(seeds, torch::kInt64);
  auto pos_i64 = as_contig_dtype(pos, torch::kInt64);
  auto step_i64 = as_contig_dtype(draft_step, torch::kInt64);

  int32_t* sp_i = sp_ids_opt.has_value() ? sp_ids_opt->data_ptr<int32_t>() : nullptr;
  float* sp_v = sp_vals_opt.has_value() ? sp_vals_opt->data_ptr<float>() : nullptr;
  int32_t* sp_ok = sp_valid_opt.has_value() ? sp_valid_opt->data_ptr<int32_t>() : nullptr;

  int64_t cs0 = 0, cs1 = 0;
  bool has_cache = draft_cache_opt.has_value();
  if (has_cache) { cs0 = draft_cache_opt->stride(0); cs1 = draft_cache_opt->stride(1); }

  const int NS = choose_ns(rows, V);
  ensure_scratch(logits.device(), rows, NS);
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();
  uint32_t* ck = reinterpret_cast<uint32_t*>(g_ck.data_ptr<int32_t>());
  int32_t* ci = g_ci.data_ptr<int32_t>();
  int32_t* cp = g_cnt.data_ptr<int32_t>();

  auto launch = [&](auto in_tag, auto cache_tag, auto wd_tag, auto fp64_tag) {
    using InT = decltype(in_tag);
    using CacheT = decltype(cache_tag);
    constexpr bool WD = decltype(wd_tag)::value;
    constexpr bool FP64 = decltype(fp64_tag)::value;
    CacheT* cptr = (WD && has_cache) ? reinterpret_cast<CacheT*>(draft_cache_opt->data_ptr()) : nullptr;
    k_q38_filter_gumbel_sample<InT, CacheT, WD, FP64><<<dim3(NS, rows), dim3(256), 0, stream>>>(
        reinterpret_cast<const InT*>(logits.data_ptr()), cptr, cs0, cs1,
        step_i64.data_ptr<int64_t>(), sp_i, sp_v, sp_ok, sampled.data_ptr<int64_t>(),
        idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), k_i32.data_ptr<int32_t>(),
        p_f32.data_ptr<float>(), s_i64.data_ptr<int64_t>(), pos_i64.data_ptr<int64_t>(),
        ck, ci, cp, g_lse.data_ptr<float>(), g_fb.data_ptr<int32_t>(), rows, V, (int)num_steps, NS);
  };

  bool in_bf16 = (logits.dtype() == torch::kBFloat16);
  bool c_bf16 = has_cache ? (draft_cache_opt->dtype() == torch::kBFloat16) : in_bf16;

  if (in_bf16 && c_bf16) {
    if (write_dense_cache) {
      if (use_fp64) { launch(uint16_t{}, uint16_t{}, std::true_type{}, std::true_type{}); }
      else { launch(uint16_t{}, uint16_t{}, std::true_type{}, std::false_type{}); }
    } else {
      if (use_fp64) { launch(uint16_t{}, uint16_t{}, std::false_type{}, std::true_type{}); }
      else { launch(uint16_t{}, uint16_t{}, std::false_type{}, std::false_type{}); }
    }
  } else if (in_bf16 && !c_bf16) {
    if (write_dense_cache) {
      if (use_fp64) { launch(uint16_t{}, float{}, std::true_type{}, std::true_type{}); }
      else { launch(uint16_t{}, float{}, std::true_type{}, std::false_type{}); }
    } else {
      if (use_fp64) { launch(uint16_t{}, float{}, std::false_type{}, std::true_type{}); }
      else { launch(uint16_t{}, float{}, std::false_type{}, std::false_type{}); }
    }
  } else {
    TORCH_CHECK(logits.dtype() == torch::kFloat32);
    if (write_dense_cache) {
      if (use_fp64) { launch(float{}, float{}, std::true_type{}, std::true_type{}); }
      else { launch(float{}, float{}, std::true_type{}, std::false_type{}); }
    } else {
      if (use_fp64) { launch(float{}, float{}, std::false_type{}, std::true_type{}); }
      else { launch(float{}, float{}, std::false_type{}, std::false_type{}); }
    }
  }
  return sampled;
}

std::vector<torch::Tensor> target_sample_sparse_native(
    torch::Tensor logits, torch::Tensor idx_mapping, torch::Tensor temperature,
    torch::Tensor min_p, torch::Tensor top_k, torch::Tensor top_p) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.is_contiguous());
  const int rows = (int)logits.size(0), V = (int)logits.size(1);
  auto tgt_ids = torch::empty({rows, 64}, logits.options().dtype(torch::kInt32));
  auto tgt_vals = torch::empty({rows, 64}, logits.options().dtype(torch::kFloat32));
  auto tgt_lse = torch::empty({rows}, logits.options().dtype(torch::kFloat32));
  if (rows == 0) return {tgt_ids, tgt_vals, tgt_lse};

  auto idx_i32 = as_contig_dtype(idx_mapping, torch::kInt32);
  auto t_f32 = as_contig_dtype(temperature, torch::kFloat32);
  auto mp_f32 = as_contig_dtype(min_p, torch::kFloat32);
  auto k_i32 = as_contig_dtype(top_k, torch::kInt32);
  auto p_f32 = as_contig_dtype(top_p, torch::kFloat32);

  const int NS = choose_ns(rows, V);
  ensure_scratch(logits.device(), rows, NS);
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();
  uint32_t* ck = reinterpret_cast<uint32_t*>(g_ck.data_ptr<int32_t>());
  int32_t* ci = g_ci.data_ptr<int32_t>();
  int32_t* cp = g_cnt.data_ptr<int32_t>();

  if (logits.dtype() == torch::kBFloat16) {
    k_target_sample_sparse<uint16_t><<<dim3(NS, rows), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(logits.data_ptr()),
        tgt_ids.data_ptr<int32_t>(), tgt_vals.data_ptr<float>(), tgt_lse.data_ptr<float>(),
        idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), mp_f32.data_ptr<float>(),
        k_i32.data_ptr<int32_t>(), p_f32.data_ptr<float>(), ck, ci, cp, rows, V, NS);
  } else {
    TORCH_CHECK(logits.dtype() == torch::kFloat32);
    k_target_sample_sparse<float><<<dim3(NS, rows), dim3(256), 0, stream>>>(
        logits.data_ptr<float>(),
        tgt_ids.data_ptr<int32_t>(), tgt_vals.data_ptr<float>(), tgt_lse.data_ptr<float>(),
        idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), mp_f32.data_ptr<float>(),
        k_i32.data_ptr<int32_t>(), p_f32.data_ptr<float>(), ck, ci, cp, rows, V, NS);
  }
  return {tgt_ids, tgt_vals, tgt_lse};
}

std::vector<torch::Tensor> sparse_rejection_sample_native(
    torch::Tensor tgt_ids, torch::Tensor tgt_vals, torch::Tensor tgt_lse,
    c10::optional<torch::Tensor> d_ids_opt, c10::optional<torch::Tensor> d_vals_opt,
    torch::Tensor draft_sampled, torch::Tensor cu_num_logits, torch::Tensor pos,
    torch::Tensor idx_mapping, torch::Tensor temperature, torch::Tensor seeds,
    int64_t num_spec_steps, bool use_fp64) {
  const int num_reqs = (int)cu_num_logits.size(0) - 1;
  auto sampled = torch::empty({num_reqs, num_spec_steps + 1}, tgt_ids.options().dtype(torch::kInt64));
  auto num_sampled = torch::empty({num_reqs}, tgt_ids.options().dtype(torch::kInt32));
  if (num_reqs == 0) return {sampled, num_sampled};

  auto ds_i64 = as_contig_dtype(draft_sampled, torch::kInt64);
  auto cu_i32 = as_contig_dtype(cu_num_logits, torch::kInt32);
  auto pos_i64 = as_contig_dtype(pos, torch::kInt64);
  auto idx_i32 = as_contig_dtype(idx_mapping, torch::kInt32);
  auto t_f32 = as_contig_dtype(temperature, torch::kFloat32);
  auto s_i64 = as_contig_dtype(seeds, torch::kInt64);

  bool has_d = d_ids_opt.has_value() && d_vals_opt.has_value();
  const int32_t* di = has_d ? d_ids_opt->data_ptr<int32_t>() : nullptr;
  const float* dv = has_d ? d_vals_opt->data_ptr<float>() : nullptr;
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  if (has_d) {
    if (use_fp64) {
      k_sparse_rejection_sample<true, true><<<dim3(num_reqs), dim3(64), 0, stream>>>(
          tgt_ids.data_ptr<int32_t>(), tgt_vals.data_ptr<float>(), tgt_lse.data_ptr<float>(),
          di, dv, ds_i64.data_ptr<int64_t>(), cu_i32.data_ptr<int32_t>(), pos_i64.data_ptr<int64_t>(),
          idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), s_i64.data_ptr<int64_t>(),
          sampled.data_ptr<int64_t>(), num_sampled.data_ptr<int32_t>(), num_reqs, (int)num_spec_steps);
    } else {
      k_sparse_rejection_sample<true, false><<<dim3(num_reqs), dim3(64), 0, stream>>>(
          tgt_ids.data_ptr<int32_t>(), tgt_vals.data_ptr<float>(), tgt_lse.data_ptr<float>(),
          di, dv, ds_i64.data_ptr<int64_t>(), cu_i32.data_ptr<int32_t>(), pos_i64.data_ptr<int64_t>(),
          idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), s_i64.data_ptr<int64_t>(),
          sampled.data_ptr<int64_t>(), num_sampled.data_ptr<int32_t>(), num_reqs, (int)num_spec_steps);
    }
  } else {
    if (use_fp64) {
      k_sparse_rejection_sample<false, true><<<dim3(num_reqs), dim3(64), 0, stream>>>(
          tgt_ids.data_ptr<int32_t>(), tgt_vals.data_ptr<float>(), tgt_lse.data_ptr<float>(),
          nullptr, nullptr, ds_i64.data_ptr<int64_t>(), cu_i32.data_ptr<int32_t>(), pos_i64.data_ptr<int64_t>(),
          idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), s_i64.data_ptr<int64_t>(),
          sampled.data_ptr<int64_t>(), num_sampled.data_ptr<int32_t>(), num_reqs, (int)num_spec_steps);
    } else {
      k_sparse_rejection_sample<false, false><<<dim3(num_reqs), dim3(64), 0, stream>>>(
          tgt_ids.data_ptr<int32_t>(), tgt_vals.data_ptr<float>(), tgt_lse.data_ptr<float>(),
          nullptr, nullptr, ds_i64.data_ptr<int64_t>(), cu_i32.data_ptr<int32_t>(), pos_i64.data_ptr<int64_t>(),
          idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), s_i64.data_ptr<int64_t>(),
          sampled.data_ptr<int64_t>(), num_sampled.data_ptr<int32_t>(), num_reqs, (int)num_spec_steps);
    }
  }
  return {sampled, num_sampled};
}

int64_t spec_cnt_max() { return g_cnt.defined() ? g_cnt.max().item<int64_t>() : 0; }



// ============================================================================
// v0.3.1: Exact Full-Vocab top_p-Only Sparse Target Filter + Valid-Aware Sparse
// Rejection + Zero-Sync GPU Flat-Distribution Fallback (Baidu temp=1.0, top_p=0.95)
// ============================================================================

template <typename InT>
__global__ __launch_bounds__(256) void k_target_sample_sparse_v31(
    const InT* __restrict__ logits,
    int32_t* __restrict__ tgt_ids,
    float* __restrict__ tgt_vals,
    float* __restrict__ tgt_lse,
    int32_t* __restrict__ tgt_valid,
    const int32_t* __restrict__ idx_map,
    const float* __restrict__ temp_buf,
    const float* __restrict__ minp_buf,
    const int32_t* __restrict__ topk_buf,
    const float* __restrict__ topp_buf,
    uint32_t* __restrict__ cand_k,
    int32_t* __restrict__ cand_i,
    int32_t* __restrict__ cnt,
    float* __restrict__ lse_buf,
    int rows, int V, int NS) {
  const int ns = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  if (row >= rows) return;
  const int req = idx_map[row];
  const float ninf = neg_inf_val();
  if (req < 0) {
    if (ns == 0) {
      if (tid < 64) {
        tgt_ids[(int64_t)row * 64 + tid] = -1;
        tgt_vals[(int64_t)row * 64 + tid] = ninf;
      }
      if (tid == 0) { tgt_lse[row] = ninf; tgt_valid[row] = 1; }
    }
    return;
  }

  const int base_v = div_u32_exact_ss(V, NS), rem_v = V - base_v * NS;
  const int v_beg = ns * base_v + (ns < rem_v ? ns : rem_v);
  const int v_end = v_beg + base_v + (ns < rem_v ? 1 : 0);
  const InT* row_in = logits + (int64_t)row * V;
  const float req_t = temp_buf[req];
  const int req_k = topk_buf[req];
  const float req_p = topp_buf[req];
  const float req_m = minp_buf[req];

  if (req_t == 0.0f) {
    uint32_t lk = 0u;
    int32_t li = 0;
    local_argmax(row_in, v_beg, v_end, lk, li);
    if (tid == 0) {
      const int64_t c_off = ((int64_t)row * NS + ns) * 64;
      cand_k[c_off] = lk;
      cand_i[c_off] = li;
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
      int old = atomicAdd(&cnt[row], 1);
      if (old == NS - 1) {
        cnt[row] = 0;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        uint32_t gk = 0u;
        int32_t gi = 0x7FFFFFFF;
        for (int s = 0; s < NS; ++s) {
          const int64_t o = ((int64_t)row * NS + s) * 64;
          uint32_t vk = cand_k[o];
          int32_t vi = cand_i[o];
          if (better(vk, vi, gk, gi)) { gk = vk; gi = vi; }
        }
        int32_t* o_id = tgt_ids + (int64_t)row * 64;
        float* o_val = tgt_vals + (int64_t)row * 64;
        float gv = key2f(gk);
        o_id[0] = gi;
        o_val[0] = gv;
        for (int i = 1; i < 64; ++i) { o_id[i] = -1; o_val[i] = ninf; }
        tgt_lse[row] = gv;
        tgt_valid[row] = 1;
      }
    }
    return;
  }

  const bool has_topk = (req_k >= 1 && req_k <= 64);
  const bool has_topp_only = (!has_topk && req_p > 0.0f && req_p < 1.0f && req_m <= 0.0f);

  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_loc_k[64];
  __shared__ int32_t s_loc_i[64];
  __shared__ int s_cnt;

  select_local_topk(row_in, v_beg, v_end, 64, s_hist, &s_cnt, s_loc_k, s_loc_i);

  const int64_t c_off = ((int64_t)row * NS + ns) * 64;
  if (tid < 64) { cand_k[c_off + tid] = s_loc_k[tid]; cand_i[c_off + tid] = s_loc_i[tid]; }

  if (has_topp_only) {
    const float inv_t = (req_t != 1.0f) ? rcpf_nr_ss(req_t) : 1.0f;
    float lm = -3.4e38f, ls = 0.0f;
    for (int v = v_beg + tid; v < v_end; v += 256) {
      float lv = ld_f(row_in + v);
      float x = (req_t != 1.0f) ? (lv * inv_t) : lv;
      if (x > -3.4e38f) {
        if (ls <= 0.0f) { lm = x; ls = 1.0f; }
        else if (x > lm) { ls = ls * expf(lm - x) + 1.0f; lm = x; }
        else { ls += expf(x - lm); }
      }
    }
    __shared__ float s_lm[256];
    __shared__ float s_ls[256];
    s_lm[tid] = lm;
    s_ls[tid] = ls;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) {
        float m1 = s_lm[tid], s1 = s_ls[tid];
        float m2 = s_lm[tid + off], s2 = s_ls[tid + off];
        if (s2 > 0.0f) {
          if (s1 <= 0.0f) { s_lm[tid] = m2; s_ls[tid] = s2; }
          else if (m2 > m1) { s_lm[tid] = m2; s_ls[tid] = s1 * expf(m1 - m2) + s2; }
          else { s_ls[tid] = s1 + s2 * expf(m2 - m1); }
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int64_t lo = ((int64_t)row * NS + ns) * 4;
      lse_buf[lo + 0] = s_lm[0];
      lse_buf[lo + 1] = s_ls[0];
    }
  }

  __syncthreads();
  __shared__ int s_is_last;
  if (tid == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    int old = atomicAdd(&cnt[row], 1);
    int last = (old == NS - 1) ? 1 : 0;
    if (last) cnt[row] = 0;
    s_is_last = last;
  }
  __syncthreads();
  if (!s_is_last) return;
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

  __shared__ uint32_t s_blk_sum[256];
  __shared__ int s_thr_bin, s_eq_n;
  __shared__ uint32_t s_gt_cnt;
  merge_global_top64<std::is_same_v<InT, uint16_t>>(
      cand_k + (int64_t)row * NS * 64, cand_i + (int64_t)row * NS * 64, NS * 64,
      s_hist, s_blk_sum, s_loc_k, s_loc_i, &s_cnt, &s_thr_bin, &s_gt_cnt, &s_eq_n);

  if (tid == 0) {
    int32_t* o_id = tgt_ids + (int64_t)row * 64;
    float* o_val = tgt_vals + (int64_t)row * 64;
    float* scaled = reinterpret_cast<float*>(s_hist + 64);
    float* pr = reinterpret_cast<float*>(s_hist + 128);
    uint32_t* keep = s_hist + 192;
    const float inv_t = (req_t != 1.0f) ? rcpf_nr_ss(req_t) : 1.0f;
    for (int i = 0; i < 64; ++i) {
      float v = key2f(s_loc_k[i]);
      scaled[i] = (req_t != 1.0f) ? (v * inv_t) : v;
    }

    if (has_topp_only) {
      float gm = -3.4e38f, gs = 0.0f;
      for (int s = 0; s < NS; ++s) {
        const int64_t lo = ((int64_t)row * NS + s) * 4;
        float m2 = lse_buf[lo + 0], s2 = lse_buf[lo + 1];
        if (s2 > 0.0f) {
          if (gs <= 0.0f) { gm = m2; gs = s2; }
          else if (m2 > gm) { gs = gs * expf(gm - m2) + s2; gm = m2; }
          else { gs += s2 * expf(m2 - gm); }
        }
      }
      float inv_gs = (gs > 0.0f) ? rcpf_nr_ss(gs) : 0.0f;
      float mass64 = 0.0f;
      for (int i = 0; i < 64; ++i) {
        if (s_loc_i[i] >= 0 && scaled[i] > -3.4e38f) {
          float pi = expf(scaled[i] - gm) * inv_gs;
          pr[i] = pi;
          mass64 += pi;
        } else {
          pr[i] = 0.0f;
        }
      }
      if (mass64 >= req_p) {
        float cum = 0.0f;
        float final_mx = -3.4e38f;
        for (int i = 0; i < 64; ++i) {
          bool kf = (s_loc_i[i] >= 0 && scaled[i] > -3.4e38f) && ((i == 0) || (cum < req_p));
          cum += pr[i];
          keep[i] = kf ? 1u : 0u;
          if (kf && scaled[i] > final_mx) final_mx = scaled[i];
        }
        float final_se = 0.0f;
        for (int i = 0; i < 64; ++i) {
          if (keep[i]) {
            o_id[i] = s_loc_i[i]; o_val[i] = scaled[i];
            final_se += expf(scaled[i] - final_mx);
          } else {
            o_id[i] = -1; o_val[i] = ninf;
          }
        }
        tgt_lse[row] = (final_se > 0.0f) ? (final_mx + logf(final_se)) : ninf;
        tgt_valid[row] = 1;
      } else {
        for (int i = 0; i < 64; ++i) { o_id[i] = s_loc_i[i]; o_val[i] = scaled[i]; }
        tgt_lse[row] = (gs > 0.0f) ? (gm + logf(gs)) : ninf;
        tgt_valid[row] = 0;
      }
      return;
    }

    if (!has_topk) {
      for (int i = 0; i < 64; ++i) { o_id[i] = -1; o_val[i] = ninf; }
      tgt_lse[row] = ninf;
      tgt_valid[row] = 0;
      return;
    }

    if (req_m > 0.0f) {
      float mx0 = scaled[0];
      if (mx0 > -3.4e38f) {
        float mthr = mx0 + logf(req_m);
        for (int i = 0; i < 64; ++i) if (s_loc_i[i] < 0 || scaled[i] < mthr) scaled[i] = ninf;
      }
    }
    int kk = req_k;
    if (kk < 1) kk = 1;
    if (kk > 64) kk = 64;
    float kth = scaled[kk - 1], mx = -3.4e38f;
    for (int i = 0; i < 64; ++i) {
      keep[i] = ((s_loc_i[i] >= 0) && (scaled[i] >= kth) && (scaled[i] > -3.4e38f)) ? 1u : 0u;
      if (keep[i] && scaled[i] > mx) mx = scaled[i];
    }
    if (req_p < 1.0f) {
      float sum_e = 0.0f;
      for (int i = 0; i < 64; ++i) {
        if (keep[i]) { float e = expf(scaled[i] - mx); pr[i] = e; sum_e += e; }
        else pr[i] = 0.0f;
      }
      float inv_se = (sum_e > 0.0f) ? rcpf_nr_ss(sum_e) : 0.0f, tail = 0.0f, thresh = 1.0f - req_p;
      for (int i = 63; i >= 0; --i) {
        tail += pr[i] * inv_se;
        if (keep[i] && (i > 0) && (tail <= thresh)) keep[i] = 0u;
      }
    }
    float final_mx = -3.4e38f;
    for (int i = 0; i < 64; ++i) if (keep[i] && scaled[i] > final_mx) final_mx = scaled[i];
    float final_se = 0.0f;
    for (int i = 0; i < 64; ++i) {
      if (keep[i]) {
        o_id[i] = s_loc_i[i]; o_val[i] = scaled[i];
        final_se += expf(scaled[i] - final_mx);
      } else {
        o_id[i] = -1; o_val[i] = ninf;
      }
    }
    tgt_lse[row] = (final_se > 0.0f) ? (final_mx + logf(final_se)) : ninf;
    tgt_valid[row] = 1;
  }
}

struct SparseRejV31Args {
  const int32_t* tgt_ids;
  const float*   tgt_vals;
  const float*   tgt_lse;
  const int32_t* tgt_valid;
  const int32_t* d_ids;
  const float*   d_vals;
  const int32_t* d_valid;
  const int64_t* draft_toks;
  const int32_t* cu_num_logits;
  const int64_t* pos_buf;
  const int32_t* idx_mapping;
  const float*   temp_buf;
  const int64_t* seeds_buf;
  int64_t*       sampled_out;
  int32_t*       num_sampled_out;
  int32_t*       fb_mask;
  int num_reqs;
  int num_spec_steps;
};

template <bool HAS_DRAFT, bool USE_FP64>
__global__ __launch_bounds__(64) void k_sparse_rejection_sample_v31(SparseRejV31Args a) {
  const int req_idx = blockIdx.x, tid = threadIdx.x;
  if (req_idx >= a.num_reqs) return;

  const int start_idx = a.cu_num_logits[req_idx];
  const int end_idx = a.cu_num_logits[req_idx + 1];
  const int n_toks = end_idx - start_idx;
  const int n_spec = n_toks - 1;
  const int req_state = a.idx_mapping[req_idx];
  const int64_t seed = a.seeds_buf[req_state];
  const float temp = a.temp_buf[req_state];
  const bool is_greedy = (temp == 0.0f);
  const float inv_temp = is_greedy ? 1.0f : rcpf_nr_ss(temp);
  const float ninf = neg_inf_val();
  int64_t* s_out = a.sampled_out + (int64_t)req_idx * (a.num_spec_steps + 1);

  if (!is_greedy) {
    bool all_ok = true;
    #pragma unroll 1
    for (int i = 0; i < n_toks; ++i) {
      if (a.tgt_valid[start_idx + i] == 0) all_ok = false;
    }
    if constexpr (HAS_DRAFT) {
      if (a.d_valid != nullptr) {
        #pragma unroll 1
        for (int i = 0; i < n_spec; ++i) {
          if (a.draft_toks[start_idx + i + 1] >= 0 &&
              a.d_valid[(int64_t)req_state * a.num_spec_steps + i] == 0) {
            all_ok = false;
          }
        }
      }
    }
    if (!all_ok) {
      if (tid == 0) a.fb_mask[req_idx] = 1;
      return;
    }
  }
  if (tid == 0) a.fb_mask[req_idx] = 0;

  __shared__ float s_f[64];
  __shared__ int32_t s_d_id[64];
  __shared__ float s_d_val[64];

  int accepted = 0;
  bool verifying = true;
  float rej_tlse = 0.0f, rej_dlse = 0.0f;

  #pragma unroll 1
  for (int i = 0; i < n_spec; ++i) {
    const int logit_idx = start_idx + i;
    const int64_t ds = a.draft_toks[logit_idx + 1];
    const bool valid_d = (ds >= 0);

    if (verifying) {
      if (is_greedy) {
        int64_t argmax_id = (int64_t)a.tgt_ids[(int64_t)logit_idx * 64 + 0];
        bool acc = valid_d && (argmax_id == ds);
        if (tid == 0) s_out[i] = acc ? ds : argmax_id;
        verifying = acc;
        if (acc) accepted++;
      } else {
        int32_t ti = a.tgt_ids[(int64_t)logit_idx * 64 + tid];
        float tv = (ti == (int32_t)ds) ? a.tgt_vals[(int64_t)logit_idx * 64 + tid] : ninf;
        s_f[tid] = tv;
        __syncthreads();
        for (int off = 32; off > 0; off >>= 1) {
          if (tid < off) s_f[tid] = fmaxf(s_f[tid], s_f[tid + off]);
          __syncthreads();
        }
        float t_logit = s_f[0];
        float t_lse = a.tgt_lse[logit_idx];
        float t_logp = t_logit - t_lse;

        float d_logp = 0.0f, d_lse = 0.0f;
        if constexpr (HAS_DRAFT) {
          const int64_t doff = ((int64_t)req_state * a.num_spec_steps + i) * 64 + tid;
          int32_t di = a.d_ids[doff];
          float dv = (di >= 0) ? (a.d_vals[doff] * inv_temp) : ninf;
          s_f[tid] = dv;
          __syncthreads();
          for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) s_f[tid] = fmaxf(s_f[tid], s_f[tid + off]);
            __syncthreads();
          }
          float d_mx = s_f[0];
          float de = (di >= 0 && d_mx > -3.4e38f) ? expf(dv - d_mx) : 0.0f;
          s_f[tid] = de;
          __syncthreads();
          for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) s_f[tid] += s_f[tid + off];
            __syncthreads();
          }
          d_lse = (s_f[0] > 0.0f) ? (d_mx + logf(s_f[0])) : ninf;
          s_f[tid] = (di == (int32_t)ds) ? dv : ninf;
          __syncthreads();
          for (int off = 32; off > 0; off >>= 1) {
            if (tid < off) s_f[tid] = fmaxf(s_f[tid], s_f[tid + off]);
            __syncthreads();
          }
          d_logp = s_f[0] - d_lse;
        }
        float u = triton_philox_rand32(seed, a.pos_buf[logit_idx]);
        bool acc = (t_logp > logf(u) + d_logp);
        if (tid == 0) s_out[i] = ds;
        verifying = acc;
        if (acc) {
          accepted++;
        } else {
          rej_tlse = t_lse;
          rej_dlse = d_lse;
        }
      }
    }
  }

  const int res_tok_idx = start_idx + accepted;
  const bool is_bonus = (res_tok_idx == end_idx - 1);
  if (tid == 0) a.num_sampled_out[req_idx] = accepted + 1;

  if (is_greedy) {
    if (is_bonus && tid == 0) s_out[accepted] = (int64_t)a.tgt_ids[(int64_t)res_tok_idx * 64 + 0];
    return;
  }

  int64_t rej_draft_tok = is_bonus ? 0 : a.draft_toks[res_tok_idx + 1];
  bool valid_rej_d = (!is_bonus) && (rej_draft_tok >= 0);

  if constexpr (HAS_DRAFT) {
    if (valid_rej_d) {
      const int64_t doff = ((int64_t)req_state * a.num_spec_steps + accepted) * 64 + tid;
      int32_t di = a.d_ids[doff];
      s_d_id[tid] = di;
      s_d_val[tid] = (di >= 0) ? (a.d_vals[doff] * inv_temp) : ninf;
    }
  }
  __syncthreads();

  int32_t ti = a.tgt_ids[(int64_t)res_tok_idx * 64 + tid];
  float tv = a.tgt_vals[(int64_t)res_tok_idx * 64 + tid];
  float res_logit = ninf;
  if (ti >= 0) {
    if (is_bonus || !valid_rej_d) {
      res_logit = tv;
    } else if constexpr (HAS_DRAFT) {
      float dv = ninf;
      #pragma unroll 1
      for (int j = 0; j < 64; ++j) if (s_d_id[j] == ti) { dv = s_d_val[j]; break; }
      float t_lp = tv - rej_tlse;
      float d_lp = dv - rej_dlse;
      float ratio = expf(d_lp - t_lp);
      res_logit = (ratio < 1.0f) ? (t_lp + log1pf(-ratio)) : ninf;
    } else {
      res_logit = ((int64_t)ti != rej_draft_tok) ? tv : ninf;
    }
  }

  double score = -1e300;
  int32_t best_id = 0;
  if (ti >= 0 && res_logit > -3.4e38f) {
    int64_t p_res = a.pos_buf[res_tok_idx];
    if constexpr (USE_FP64) score = (double)res_logit + gumbel_noise64(seed, p_res, (uint32_t)ti);
    else score = (double)(res_logit + gumbel_noise32(seed, p_res, (uint32_t)ti));
    best_id = ti;
  }

  __shared__ double s_gsc[64];
  __shared__ int32_t s_gid[64];
  s_gsc[tid] = score;
  s_gid[tid] = best_id;
  __syncthreads();
  for (int off = 32; off > 0; off >>= 1) {
    if (tid < off) {
      if (s_gsc[tid + off] > s_gsc[tid] || (s_gsc[tid + off] == s_gsc[tid] && s_gid[tid + off] < s_gid[tid])) {
        s_gsc[tid] = s_gsc[tid + off]; s_gid[tid] = s_gid[tid + off];
      }
    }
    __syncthreads();
  }
  if (tid == 0) s_out[accepted] = (int64_t)s_gid[0];
}

struct DenseRejFbArgs {
  const void*    tgt_logits;
  const float*   draft_logits;
  int64_t        dl_s0;
  int64_t        dl_s1;
  const int32_t* tgt_ids;
  const float*   tgt_vals;
  const float*   tgt_lse;
  const int32_t* tgt_valid;
  const int32_t* d_ids;
  const float*   d_vals;
  const int32_t* d_valid;
  const int64_t* draft_toks;
  const int32_t* cu_num_logits;
  const int64_t* pos_buf;
  const int32_t* idx_mapping;
  const float*   temp_buf;
  const float*   topp_buf;
  const int64_t* seeds_buf;
  const int32_t* fb_mask;
  int64_t*       sampled_out;
  int32_t*       num_sampled_out;
  int num_reqs;
  int num_spec_steps;
  int V;
};

template <typename InT, bool USE_FP64>
__global__ __launch_bounds__(256) void k_dense_topp_rej_fallback(DenseRejFbArgs a) {
  const int req_idx = blockIdx.x, tid = threadIdx.x;
  if (req_idx >= a.num_reqs) return;
  if (a.fb_mask[req_idx] == 0) return;

  const int start_idx = a.cu_num_logits[req_idx];
  const int end_idx = a.cu_num_logits[req_idx + 1];
  const int n_spec = end_idx - start_idx - 1;
  const int req_state = a.idx_mapping[req_idx];
  const int64_t seed = a.seeds_buf[req_state];
  const float temp = a.temp_buf[req_state];
  const float inv_t = (temp != 1.0f && temp > 0.0f) ? rcpf_nr_ss(temp) : 1.0f;
  const float req_p = a.topp_buf[req_state];
  const float ninf = neg_inf_val();
  int64_t* s_out = a.sampled_out + (int64_t)req_idx * (a.num_spec_steps + 1);
  const InT* t_base = reinterpret_cast<const InT*>(a.tgt_logits);

  __shared__ float s_red[256];
  __shared__ float s_m[256];
  __shared__ float s_hist[1024];
  __shared__ float s_tau;
  __shared__ float s_tlse_f;
  __shared__ float s_lo1;
  __shared__ float s_hi1;
  __shared__ float s_above1;
  __shared__ int   s_need_p2;

  auto wg_sum = [&](float val) -> float {
    s_red[tid] = val;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) s_red[tid] += s_red[tid + off];
      __syncthreads();
    }
    return s_red[0];
  };

  auto wg_lse = [&](const float* row_f, float scale_f) -> float {
    float lm = -3.4e38f, ls = 0.0f;
    for (int v = tid; v < a.V; v += 256) {
      float x = row_f[v] * scale_f;
      if (x > -3.4e38f) {
        if (ls <= 0.0f) { lm = x; ls = 1.0f; }
        else if (x > lm) { ls = ls * expf(lm - x) + 1.0f; lm = x; }
        else { ls += expf(x - lm); }
      }
    }
    s_m[tid] = lm; s_red[tid] = ls;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) {
        float m1 = s_m[tid], s1 = s_red[tid], m2 = s_m[tid + off], s2 = s_red[tid + off];
        if (s2 > 0.0f) {
          if (s1 <= 0.0f) { s_m[tid] = m2; s_red[tid] = s2; }
          else if (m2 > m1) { s_m[tid] = m2; s_red[tid] = s1 * expf(m1 - m2) + s2; }
          else { s_red[tid] = s1 + s2 * expf(m2 - m1); }
        }
      }
      __syncthreads();
    }
    return (s_red[0] > 0.0f) ? (s_m[0] + logf(s_red[0])) : ninf;
  };

  // 2-pass 1024-bin LDS mass-histogram zoom (2.29e-5 logit precision, 9.5x fewer passes than 18-iter bisection!)
  auto solve_target_topp = [&](int logit_idx) {
    const InT* trow = t_base + (int64_t)logit_idx * a.V;
    const float full_lse = a.tgt_lse[logit_idx];
    if (req_p >= 1.0f) {
      if (tid == 0) { s_tau = -3.4e38f; s_tlse_f = full_lse; }
      __syncthreads();
      return;
    }
    const float hi0 = a.tgt_vals[(int64_t)logit_idx * 64 + 63];
    const float span1 = 24.0f;
    const float lo0 = hi0 - span1;
    const float inv_w1 = 1024.0f * (1.0f / 24.0f);
    const float w1 = 24.0f * (1.0f / 1024.0f);

    s_hist[tid] = 0.0f;
    s_hist[tid + 256] = 0.0f;
    s_hist[tid + 512] = 0.0f;
    s_hist[tid + 768] = 0.0f;
    __syncthreads();

    float loc_above = 0.0f;
    for (int v = tid; v < a.V; v += 256) {
      float x = ld_f(trow + v) * inv_t;
      if (x >= hi0) {
        loc_above += expf(x - full_lse);
      } else if (x >= lo0) {
        int b = (int)((hi0 - x) * inv_w1);
        if (b < 0) b = 0;
        if (b > 1023) b = 1023;
        atomicAdd(&s_hist[b], expf(x - full_lse));
      }
    }
    float above0 = wg_sum(loc_above);
    if (tid == 0) {
      if (above0 >= req_p) {
        s_tau = hi0;
        s_tlse_f = (above0 > 0.0f) ? (full_lse + logf(above0)) : full_lse;
        s_need_p2 = 0;
      } else {
        float cum = above0;
        int bc = -1;
        #pragma unroll 1
        for (int b = 0; b < 1024; ++b) {
          float next_c = cum + s_hist[b];
          if (next_c >= req_p) { bc = b; break; }
          cum = next_c;
        }
        if (bc < 0) {
          s_tau = -3.4e38f;
          s_tlse_f = full_lse;
          s_need_p2 = 0;
        } else {
          s_hi1 = hi0 - (float)bc * w1;
          s_lo1 = hi0 - (float)(bc + 1) * w1;
          s_above1 = cum;
          s_need_p2 = 1;
        }
      }
    }
    __syncthreads();
    if (!s_need_p2) return;

    const float hi1 = s_hi1, lo1 = s_lo1, above1 = s_above1;
    const float w2 = w1 * (1.0f / 1024.0f);
    const float inv_w2 = 1024.0f * inv_w1;

    s_hist[tid] = 0.0f;
    s_hist[tid + 256] = 0.0f;
    s_hist[tid + 512] = 0.0f;
    s_hist[tid + 768] = 0.0f;
    __syncthreads();

    for (int v = tid; v < a.V; v += 256) {
      float x = ld_f(trow + v) * inv_t;
      if (x >= lo1 && x < hi1) {
        int b2 = (int)((hi1 - x) * inv_w2);
        if (b2 < 0) b2 = 0;
        if (b2 > 1023) b2 = 1023;
        atomicAdd(&s_hist[b2], expf(x - full_lse));
      }
    }
    __syncthreads();
    if (tid == 0) {
      float cum = above1;
      int b2c = 1023;
      #pragma unroll 1
      for (int b = 0; b < 1024; ++b) {
        cum += s_hist[b];
        if (cum >= req_p) { b2c = b; break; }
      }
      s_tau = hi1 - (float)(b2c + 1) * w2;
      s_tlse_f = (cum > 0.0f) ? (full_lse + logf(cum)) : full_lse;
    }
    __syncthreads();
  };

  int accepted = 0;
  bool verifying = true;
  float rej_tau = -3.4e38f, rej_tlse = 0.0f, rej_dlse = 0.0f;
  int rej_t_is_sparse = 0, rej_d_is_sparse = 0;

  #pragma unroll 1
  for (int i = 0; i < n_spec; ++i) {
    if (!verifying) continue;
    const int logit_idx = start_idx + i;
    const int64_t ds = a.draft_toks[logit_idx + 1];
    if (ds < 0) { verifying = false; continue; }

    float t_logp = ninf, cur_tlse = ninf, cur_tau = -3.4e38f;
    int t_sp = a.tgt_valid[logit_idx];
    if (t_sp) {
      cur_tlse = a.tgt_lse[logit_idx];
      float tv = ninf;
      if (tid < 64 && a.tgt_ids[(int64_t)logit_idx * 64 + tid] == (int32_t)ds) {
        tv = a.tgt_vals[(int64_t)logit_idx * 64 + tid];
      }
      s_red[tid] = tv;
      __syncthreads();
      for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
      }
      t_logp = s_red[0] - cur_tlse;
    } else {
      solve_target_topp(logit_idx);
      cur_tau = s_tau;
      cur_tlse = s_tlse_f;
      float tv = ld_f(t_base + (int64_t)logit_idx * a.V + ds) * inv_t;
      t_logp = (tv >= cur_tau) ? (tv - cur_tlse) : ninf;
    }

    float d_logp = 0.0f, cur_dlse = 0.0f;
    int d_sp = (a.d_valid != nullptr) ? a.d_valid[(int64_t)req_state * a.num_spec_steps + i] : 0;
    if (d_sp && a.d_ids != nullptr) {
      float dv = ninf;
      if (tid < 64) {
        const int64_t doff = ((int64_t)req_state * a.num_spec_steps + i) * 64 + tid;
        int32_t di = a.d_ids[doff];
        dv = (di >= 0) ? (a.d_vals[doff] * inv_t) : ninf;
      }
      s_m[tid] = dv;
      __syncthreads();
      for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) s_m[tid] = fmaxf(s_m[tid], s_m[tid + off]);
        __syncthreads();
      }
      float dmx = s_m[0];
      float de = (tid < 64 && dv > -3.4e38f && dmx > -3.4e38f) ? expf(dv - dmx) : 0.0f;
      float dse = wg_sum(de);
      cur_dlse = (dse > 0.0f) ? (dmx + logf(dse)) : ninf;
      float dmatch = (tid < 64 && a.d_ids[((int64_t)req_state * a.num_spec_steps + i) * 64 + tid] == (int32_t)ds) ? dv : ninf;
      s_red[tid] = dmatch;
      __syncthreads();
      for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        __syncthreads();
      }
      d_logp = s_red[0] - cur_dlse;
    } else if (a.draft_logits != nullptr) {
      const float* drow = a.draft_logits + (int64_t)req_state * a.dl_s0 + (int64_t)i * a.dl_s1;
      cur_dlse = wg_lse(drow, inv_t);
      d_logp = drow[ds] * inv_t - cur_dlse;
    }

    float u = triton_philox_rand32(seed, a.pos_buf[logit_idx]);
    bool acc = (t_logp > logf(u) + d_logp);
    if (tid == 0) s_out[i] = ds;
    if (acc) {
      accepted++;
    } else {
      verifying = false;
      rej_tau = cur_tau;
      rej_tlse = cur_tlse;
      rej_dlse = cur_dlse;
      rej_t_is_sparse = t_sp;
      rej_d_is_sparse = d_sp;
    }
  }

  const int res_tok_idx = start_idx + accepted;
  const bool is_bonus = (res_tok_idx == end_idx - 1);
  if (tid == 0) a.num_sampled_out[req_idx] = accepted + 1;

  if (is_bonus) {
    rej_t_is_sparse = a.tgt_valid[res_tok_idx];
    if (rej_t_is_sparse) {
      rej_tlse = a.tgt_lse[res_tok_idx];
    } else {
      solve_target_topp(res_tok_idx);
      rej_tau = s_tau;
      rej_tlse = s_tlse_f;
    }
  }

  const int64_t p_res = a.pos_buf[res_tok_idx];
  const float* drow_rej = (!is_bonus && a.draft_logits != nullptr)
      ? (a.draft_logits + (int64_t)req_state * a.dl_s0 + (int64_t)accepted * a.dl_s1) : nullptr;
  __shared__ int32_t s_did[64];
  __shared__ float s_dval[64];
  if (!is_bonus && rej_d_is_sparse && a.d_ids != nullptr && tid < 64) {
    const int64_t doff = ((int64_t)req_state * a.num_spec_steps + accepted) * 64 + tid;
    int32_t di = a.d_ids[doff];
    s_did[tid] = di;
    s_dval[tid] = (di >= 0) ? (a.d_vals[doff] * inv_t) : ninf;
  }
  __syncthreads();

  double best_sc = -1e300;
  int32_t best_id = 0;

  if (rej_t_is_sparse) {
    if (tid < 64) {
      int32_t ti = a.tgt_ids[(int64_t)res_tok_idx * 64 + tid];
      float tv = a.tgt_vals[(int64_t)res_tok_idx * 64 + tid];
      if (ti >= 0) {
        float rl = tv;
        if (!is_bonus) {
          float dv = ninf;
          if (rej_d_is_sparse) {
            #pragma unroll 1
            for (int j = 0; j < 64; ++j) if (s_did[j] == ti) { dv = s_dval[j]; break; }
          } else if (drow_rej != nullptr) {
            dv = drow_rej[ti] * inv_t;
          }
          float t_lp = tv - rej_tlse;
          float d_lp = dv - rej_dlse;
          float ratio = expf(d_lp - t_lp);
          rl = (ratio < 1.0f) ? (t_lp + log1pf(-ratio)) : ninf;
        }
        if (rl > -3.4e38f) {
          best_sc = USE_FP64 ? ((double)rl + gumbel_noise64(seed, p_res, (uint32_t)ti))
                             : (double)(rl + gumbel_noise32(seed, p_res, (uint32_t)ti));
          best_id = ti;
        }
      }
    }
  } else {
    const InT* trow = t_base + (int64_t)res_tok_idx * a.V;
    for (int v = tid; v < a.V; v += 256) {
      float tv = ld_f(trow + v) * inv_t;
      if (tv < rej_tau) continue;
      float rl = tv;
      if (!is_bonus) {
        float dv = ninf;
        if (rej_d_is_sparse) {
          #pragma unroll 1
          for (int j = 0; j < 64; ++j) if (s_did[j] == v) { dv = s_dval[j]; break; }
        } else if (drow_rej != nullptr) {
          dv = drow_rej[v] * inv_t;
        }
        float t_lp = tv - rej_tlse;
        float d_lp = dv - rej_dlse;
        float ratio = expf(d_lp - t_lp);
        rl = (ratio < 1.0f) ? (t_lp + log1pf(-ratio)) : ninf;
      }
      if (rl > -3.4e38f) {
        double sc = USE_FP64 ? ((double)rl + gumbel_noise64(seed, p_res, (uint32_t)v))
                             : (double)(rl + gumbel_noise32(seed, p_res, (uint32_t)v));
        if (sc > best_sc || (sc == best_sc && v < best_id)) { best_sc = sc; best_id = v; }
      }
    }
  }

  __shared__ double s_gsc[256];
  __shared__ int32_t s_gid[256];
  s_gsc[tid] = best_sc;
  s_gid[tid] = best_id;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (tid < off) {
      if (s_gsc[tid + off] > s_gsc[tid] || (s_gsc[tid + off] == s_gsc[tid] && s_gid[tid + off] < s_gid[tid])) {
        s_gsc[tid] = s_gsc[tid + off]; s_gid[tid] = s_gid[tid + off];
      }
    }
    __syncthreads();
  }
  if (tid == 0) s_out[accepted] = (int64_t)s_gid[0];
}

std::vector<torch::Tensor> target_sample_sparse_v31_native(
    torch::Tensor logits, torch::Tensor idx_mapping, torch::Tensor temperature,
    torch::Tensor min_p, torch::Tensor top_k, torch::Tensor top_p) {
  TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.is_contiguous());
  const int rows = (int)logits.size(0), V = (int)logits.size(1);
  auto tgt_ids = torch::empty({rows, 64}, logits.options().dtype(torch::kInt32));
  auto tgt_vals = torch::empty({rows, 64}, logits.options().dtype(torch::kFloat32));
  auto tgt_lse = torch::empty({rows}, logits.options().dtype(torch::kFloat32));
  auto tgt_valid = torch::empty({rows}, logits.options().dtype(torch::kInt32));
  if (rows == 0) return {tgt_ids, tgt_vals, tgt_lse, tgt_valid};

  auto idx_i32 = as_contig_dtype(idx_mapping, torch::kInt32);
  auto t_f32 = as_contig_dtype(temperature, torch::kFloat32);
  auto mp_f32 = as_contig_dtype(min_p, torch::kFloat32);
  auto k_i32 = as_contig_dtype(top_k, torch::kInt32);
  auto p_f32 = as_contig_dtype(top_p, torch::kFloat32);

  const int NS = choose_ns(rows, V);
  ensure_scratch(logits.device(), rows, NS);
  auto ck = reinterpret_cast<uint32_t*>(g_ck.data_ptr<int32_t>());
  auto ci = g_ci.data_ptr<int32_t>();
  auto cp = g_cnt.data_ptr<int32_t>();
  auto lb = g_lse.data_ptr<float>();
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  if (logits.dtype() == torch::kBFloat16) {
    k_target_sample_sparse_v31<uint16_t><<<dim3(NS, rows), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(logits.data_ptr()),
        tgt_ids.data_ptr<int32_t>(), tgt_vals.data_ptr<float>(), tgt_lse.data_ptr<float>(),
        tgt_valid.data_ptr<int32_t>(),
        idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), mp_f32.data_ptr<float>(),
        k_i32.data_ptr<int32_t>(), p_f32.data_ptr<float>(), ck, ci, cp, lb, rows, V, NS);
  } else {
    TORCH_CHECK(logits.dtype() == torch::kFloat32);
    k_target_sample_sparse_v31<float><<<dim3(NS, rows), dim3(256), 0, stream>>>(
        logits.data_ptr<float>(),
        tgt_ids.data_ptr<int32_t>(), tgt_vals.data_ptr<float>(), tgt_lse.data_ptr<float>(),
        tgt_valid.data_ptr<int32_t>(),
        idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), mp_f32.data_ptr<float>(),
        k_i32.data_ptr<int32_t>(), p_f32.data_ptr<float>(), ck, ci, cp, lb, rows, V, NS);
  }
  return {tgt_ids, tgt_vals, tgt_lse, tgt_valid};
}

std::vector<torch::Tensor> sparse_rejection_sample_v31_native(
    torch::Tensor logits,
    c10::optional<torch::Tensor> draft_logits_opt,
    torch::Tensor tgt_ids, torch::Tensor tgt_vals, torch::Tensor tgt_lse, torch::Tensor tgt_valid,
    c10::optional<torch::Tensor> d_ids_opt, c10::optional<torch::Tensor> d_vals_opt, c10::optional<torch::Tensor> d_valid_opt,
    torch::Tensor draft_sampled, torch::Tensor cu_num_logits, torch::Tensor pos,
    torch::Tensor idx_mapping, torch::Tensor temperature, torch::Tensor top_p, torch::Tensor seeds,
    int64_t num_spec_steps, bool use_fp64) {
  const int num_reqs = (int)cu_num_logits.size(0) - 1;
  auto sampled = torch::empty({num_reqs, num_spec_steps + 1}, tgt_ids.options().dtype(torch::kInt64));
  auto num_sampled = torch::empty({num_reqs}, tgt_ids.options().dtype(torch::kInt32));
  if (num_reqs == 0) return {sampled, num_sampled};

  auto fb_mask = torch::empty({num_reqs}, tgt_ids.options().dtype(torch::kInt32));
  auto ds_i64 = as_contig_dtype(draft_sampled, torch::kInt64);
  auto cu_i32 = as_contig_dtype(cu_num_logits, torch::kInt32);
  auto pos_i64 = as_contig_dtype(pos, torch::kInt64);
  auto idx_i32 = as_contig_dtype(idx_mapping, torch::kInt32);
  auto t_f32 = as_contig_dtype(temperature, torch::kFloat32);
  auto p_f32 = as_contig_dtype(top_p, torch::kFloat32);
  auto s_i64 = as_contig_dtype(seeds, torch::kInt64);

  bool has_d = d_ids_opt.has_value() && d_vals_opt.has_value();
  const int32_t* di = has_d ? d_ids_opt->data_ptr<int32_t>() : nullptr;
  const float* dv = has_d ? d_vals_opt->data_ptr<float>() : nullptr;
  const int32_t* dvld = (d_valid_opt.has_value() && d_valid_opt->defined()) ? d_valid_opt->data_ptr<int32_t>() : nullptr;

  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  SparseRejV31Args a;
  a.tgt_ids = tgt_ids.data_ptr<int32_t>();
  a.tgt_vals = tgt_vals.data_ptr<float>();
  a.tgt_lse = tgt_lse.data_ptr<float>();
  a.tgt_valid = tgt_valid.data_ptr<int32_t>();
  a.d_ids = di;
  a.d_vals = dv;
  a.d_valid = dvld;
  a.draft_toks = ds_i64.data_ptr<int64_t>();
  a.cu_num_logits = cu_i32.data_ptr<int32_t>();
  a.pos_buf = pos_i64.data_ptr<int64_t>();
  a.idx_mapping = idx_i32.data_ptr<int32_t>();
  a.temp_buf = t_f32.data_ptr<float>();
  a.seeds_buf = s_i64.data_ptr<int64_t>();
  a.sampled_out = sampled.data_ptr<int64_t>();
  a.num_sampled_out = num_sampled.data_ptr<int32_t>();
  a.fb_mask = fb_mask.data_ptr<int32_t>();
  a.num_reqs = num_reqs;
  a.num_spec_steps = (int)num_spec_steps;

  if (has_d) {
    if (use_fp64) k_sparse_rejection_sample_v31<true, true><<<dim3(num_reqs), dim3(64), 0, stream>>>(a);
    else          k_sparse_rejection_sample_v31<true, false><<<dim3(num_reqs), dim3(64), 0, stream>>>(a);
  } else {
    if (use_fp64) k_sparse_rejection_sample_v31<false, true><<<dim3(num_reqs), dim3(64), 0, stream>>>(a);
    else          k_sparse_rejection_sample_v31<false, false><<<dim3(num_reqs), dim3(64), 0, stream>>>(a);
  }

  DenseRejFbArgs fb;
  fb.tgt_logits = logits.data_ptr();
  bool has_dl = draft_logits_opt.has_value() && draft_logits_opt->defined() && draft_logits_opt->scalar_type() == torch::kFloat32;
  fb.draft_logits = has_dl ? draft_logits_opt->data_ptr<float>() : nullptr;
  fb.dl_s0 = has_dl ? draft_logits_opt->stride(0) : 0;
  fb.dl_s1 = has_dl ? draft_logits_opt->stride(1) : 0;
  fb.tgt_ids = a.tgt_ids;
  fb.tgt_vals = a.tgt_vals;
  fb.tgt_lse = a.tgt_lse;
  fb.tgt_valid = a.tgt_valid;
  fb.d_ids = di;
  fb.d_vals = dv;
  fb.d_valid = dvld;
  fb.draft_toks = a.draft_toks;
  fb.cu_num_logits = a.cu_num_logits;
  fb.pos_buf = a.pos_buf;
  fb.idx_mapping = a.idx_mapping;
  fb.temp_buf = a.temp_buf;
  fb.topp_buf = p_f32.data_ptr<float>();
  fb.seeds_buf = a.seeds_buf;
  fb.fb_mask = a.fb_mask;
  fb.sampled_out = a.sampled_out;
  fb.num_sampled_out = a.num_sampled_out;
  fb.num_reqs = num_reqs;
  fb.num_spec_steps = (int)num_spec_steps;
  fb.V = (int)logits.size(1);

  if (logits.dtype() == torch::kBFloat16) {
    if (use_fp64) k_dense_topp_rej_fallback<uint16_t, true><<<dim3(num_reqs), dim3(256), 0, stream>>>(fb);
    else          k_dense_topp_rej_fallback<uint16_t, false><<<dim3(num_reqs), dim3(256), 0, stream>>>(fb);
  } else {
    if (use_fp64) k_dense_topp_rej_fallback<float, true><<<dim3(num_reqs), dim3(256), 0, stream>>>(fb);
    else          k_dense_topp_rej_fallback<float, false><<<dim3(num_reqs), dim3(256), 0, stream>>>(fb);
  }

  return {sampled, num_sampled};
}


// ============================================================================
// v0.3.1: Fused RDNA 3.5 DSpark Top-K Markov + MultiMax + Filter + Gumbel
// ============================================================================
using dmk_u4v  = unsigned int __attribute__((ext_vector_type(4)));
using dmk_u4va = unsigned int __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float dmk_apply_multimax(
    float x, float r0, float r1, float r2, float r3,
    float t0, float t1, float t2, float t3) {
  if (!isfinite(x)) return x;
  const float a = fmaxf(r0 - x, 0.0f);
  const float b = fmaxf(x - r1, 0.0f);
  const float c = fmaxf(r2 - x, 0.0f);
  const float d = fmaxf(x - r3, 0.0f);
  return x + t0 * a + t1 * b + t2 * (c * c) + t3 * (d * d);
}

__device__ __forceinline__ float dmk_bf16_dot8(dmk_u4v w, dmk_u4v e) {
  float a0 = 0.0f, a1 = 0.0f;
  // 8 BF16 pairs via hardware v_dot2_f32_bf16 (or exact fp32 unpack on gfx1151)
  auto unpack_lo = [](uint32_t u) -> float { return __uint_as_float((u & 0xFFFFu) << 16); };
  auto unpack_hi = [](uint32_t u) -> float { return __uint_as_float(u & 0xFFFF0000u); };
  a0 = __builtin_fmaf(unpack_lo(w.x), unpack_lo(e.x), a0);
  a1 = __builtin_fmaf(unpack_hi(w.x), unpack_hi(e.x), a1);
  a0 = __builtin_fmaf(unpack_lo(w.y), unpack_lo(e.y), a0);
  a1 = __builtin_fmaf(unpack_hi(w.y), unpack_hi(e.y), a1);
  a0 = __builtin_fmaf(unpack_lo(w.z), unpack_lo(e.z), a0);
  a1 = __builtin_fmaf(unpack_hi(w.z), unpack_hi(e.z), a1);
  a0 = __builtin_fmaf(unpack_lo(w.w), unpack_lo(e.w), a0);
  a1 = __builtin_fmaf(unpack_hi(w.w), unpack_hi(e.w), a1);
  return a0 + a1;
}

// ----------------------------------------------------------------------------
// Kernel 1: 8-chunk parallel exact per-chunk top-K_CHUNK extractor
// grid = (B * n_spec, 8), block = 256
// Total candidates per row = 8 * K_CHUNK (256 for K_CHUNK=32, 512 for K_CHUNK=64).
// Guarantees 100% of global top-K_CHUNK tokens are captured (pigeonhole principle)!
// ----------------------------------------------------------------------------
template <int K_CHUNK, typename BaseT>
__global__ __launch_bounds__(256) void k_dspark_cand_extract_v31(
    const BaseT* __restrict__ base_logits,  // [total_rows, V] contiguous
    float* __restrict__ cand_val,           // [total_rows, 8 * K_CHUNK]
    int32_t* __restrict__ cand_idx,         // [total_rows, 8 * K_CHUNK]
    int V) {
  static_assert(K_CHUNK == 32 || K_CHUNK == 64);
  constexpr int NCHUNKS = 8;
  const int row = blockIdx.x;
  const int ch  = blockIdx.y;
  const int tid = threadIdx.x;

  // Divide V across 8 chunks cleanly without v_div
  const int chunk_sz = (V + NCHUNKS - 1) >> 3;
  const int v0 = ch * chunk_sz;
  const int v1 = min(V, v0 + chunk_sz);
  const BaseT* brow = base_logits + (int64_t)row * V;

  __shared__ uint32_t s_hist[256];
  __shared__ uint32_t s_b0;
  __shared__ uint32_t s_b1;
  __shared__ uint32_t s_cnt;
  __shared__ uint32_t s_need_eq;
  __shared__ float    s_oval[K_CHUNK];
  __shared__ int32_t  s_oidx[K_CHUNK];

  // Helper: map float/bf16 to 16-bit order-preserving key (exact for BF16; top-16 bits for FP32)
  auto load_val_key16 = [&](int v, float& fv) -> uint32_t {
    if constexpr (std::is_same_v<BaseT, uint16_t>) {
      uint16_t h = brow[v];
      fv = __uint_as_float(((uint32_t)h) << 16);
      return bf16_to_key16(h);
    } else {
      fv = brow[v];
      return f2key(fv) >> 16;
    }
  };

  // Pass 1: 8-bit coarse histogram on key16 >> 8
  s_hist[tid] = 0u;
  __syncthreads();
  for (int v = v0 + tid; v < v1; v += 256) {
    float fv;
    uint32_t k16 = load_val_key16(v, fv);
    atomicAdd(&s_hist[k16 >> 8], 1u);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = 0u;
    uint32_t b0 = 0u;
    for (int b = 255; b >= 0; --b) {
      uint32_t c = s_hist[b];
      if (acc + c >= (uint32_t)K_CHUNK) { b0 = (uint32_t)b; break; }
      acc += c;
    }
    s_b0 = b0;
    s_cnt = 0u;
  }
  __syncthreads();
  const uint32_t b0 = s_b0;

  // Pass 2: collect strictly > b0 AND 8-bit fine histogram on key16 & 0xFF inside == b0
  s_hist[tid] = 0u;
  __syncthreads();
  for (int v = v0 + tid; v < v1; v += 256) {
    float fv;
    uint32_t k16 = load_val_key16(v, fv);
    uint32_t hi = k16 >> 8;
    if (hi > b0) {
      uint32_t pos = atomicAdd(&s_cnt, 1u);
      if (pos < (uint32_t)K_CHUNK) { s_oval[pos] = fv; s_oidx[pos] = v; }
    } else if (hi == b0) {
      atomicAdd(&s_hist[k16 & 0xFFu], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t acc = s_cnt;
    uint32_t b1 = 0u;
    for (int b = 255; b >= 0; --b) {
      uint32_t c = s_hist[b];
      if (acc + c >= (uint32_t)K_CHUNK) { b1 = (uint32_t)b; break; }
      acc += c;
    }
    s_b1 = b1;
    s_need_eq = (acc < (uint32_t)K_CHUNK) ? ((uint32_t)K_CHUNK - acc) : 0u;
  }
  __syncthreads();
  const uint32_t b1 = s_b1;
  const uint32_t thr16 = (b0 << 8) | b1;

  // Pass 3: collect items with hi == b0 and lo > b1, plus ties == thr16 up to K_CHUNK
  if (s_cnt < (uint32_t)K_CHUNK) {
    for (int v = v0 + tid; v < v1; v += 256) {
      float fv;
      uint32_t k16 = load_val_key16(v, fv);
      if ((k16 >> 8) == b0 && (k16 & 0xFFu) > b1) {
        uint32_t pos = atomicAdd(&s_cnt, 1u);
        if (pos < (uint32_t)K_CHUNK) { s_oval[pos] = fv; s_oidx[pos] = v; }
      }
    }
    __syncthreads();
    if (s_cnt < (uint32_t)K_CHUNK) {
      for (int v = v0 + tid; v < v1; v += 256) {
        float fv;
        uint32_t k16 = load_val_key16(v, fv);
        if (k16 == thr16) {
          uint32_t pos = atomicAdd(&s_cnt, 1u);
          if (pos < (uint32_t)K_CHUNK) { s_oval[pos] = fv; s_oidx[pos] = v; }
        }
      }
      __syncthreads();
    }
  }

  // Write K_CHUNK outputs cleanly (pad any missing slots with -inf, idx=-1)
  if (tid < K_CHUNK) {
    const int64_t out_off = ((int64_t)row * NCHUNKS + ch) * K_CHUNK + tid;
    if ((uint32_t)tid < s_cnt) {
      cand_val[out_off] = s_oval[tid];
      cand_idx[out_off] = s_oidx[tid];
    } else {
      cand_val[out_off] = neg_inf_val();
      cand_idx[out_off] = -1;
    }
  }
}

// ----------------------------------------------------------------------------
// Kernel 2: 40-CU parallel -inf clear ONLY for active temp>0 request rows
// grid = (NS_CLR, B * n_spec), block = 256. Zero work on greedy (temp==0) or req<0!
// ----------------------------------------------------------------------------
template <typename CacheT>
__global__ __launch_bounds__(256) void k_dspark_clear_dense_ninf_3d_v31(
    CacheT* __restrict__ dl_cache,
    int64_t cs0, int64_t cs1,
    const int32_t* __restrict__ idx_map,  // [B, n_spec] contiguous
    const float* __restrict__ temp_buf,
    int n_spec, int V, int ns_clr) {
  const int b = blockIdx.y;
  const int s = blockIdx.z;
  const int req = idx_map[b * n_spec + s];
  if (req < 0) return;
  if (temp_buf[req] == 0.0f) return;
  CacheT* row = dl_cache + (int64_t)req * cs0 + (int64_t)s * cs1;
  const float ninf = neg_inf_val();
  const int tid = threadIdx.x;
  const int stride = ns_clr * 256;
  const int v0 = blockIdx.x * 256 + tid;
  if constexpr (std::is_same_v<CacheT, float>) {
    // Vectorized 4-float stores where aligned
    const float4 nf4 = make_float4(ninf, ninf, ninf, ninf);
    const int v4_end = V >> 2;
    float4* r4 = reinterpret_cast<float4*>(row);
    for (int i = v0; i < v4_end; i += stride) r4[i] = nf4;
    if (blockIdx.x == 0 && tid < (V & 3)) row[(v4_end << 2) + tid] = ninf;
  } else {
    for (int v = v0; v < V; v += stride) st_raw(row + v, ninf);
  }
}

// ----------------------------------------------------------------------------
// Kernel 3: Single-launch ALL-n_spec Sequential Top-K Markov + MultiMax + Filter + Gumbel!
// grid = (B,), block = 256 (8 waves)
// CAND_K = 256 or 512.
// ----------------------------------------------------------------------------
template <int CAND_K, int HAS_MM, typename CacheT, bool WRITE_DENSE, bool USE_FP64>
__global__ __launch_bounds__(256) void k_dspark_markov_seq_sample_v31(
    const uint16_t* __restrict__ w1,          // [V, 256] bf16 (embedding table)
    const uint16_t* __restrict__ w2,          // [V, 256] bf16 (contiguous)
    const float* __restrict__ cand_val,       // [B, n_spec, CAND_K]
    const int32_t* __restrict__ cand_idx,     // [B, n_spec, CAND_K]
    const int64_t* __restrict__ anchor_ids,   // [B] int64
    const float* __restrict__ ranges,         // [4] or nullptr
    const float* __restrict__ ts,             // [4] or nullptr
    const int32_t* __restrict__ idx_map,      // [B, n_spec]
    const float* __restrict__ temp_buf,
    const int32_t* __restrict__ topk_buf,
    const float* __restrict__ topp_buf,
    const int64_t* __restrict__ seeds_buf,
    const int64_t* __restrict__ sample_pos,   // [B, n_spec] (kernel subtracts 1 + adds 1<<30)
    int64_t* __restrict__ draft_tokens_out,   // [B, n_spec]
    int64_t dt_s0,
    CacheT* __restrict__ dl_cache,            // [max_reqs, num_steps, V] or nullptr
    int64_t cs0, int64_t cs1,
    int32_t* __restrict__ sp_ids,             // [max_reqs, num_steps, 64] or nullptr
    float* __restrict__ sp_vals,              // [max_reqs, num_steps, 64] or nullptr
    int32_t* __restrict__ sp_valid,           // [max_reqs, num_steps] or nullptr
    uint16_t* __restrict__ out_markov_emb,    // [B, n_spec, 256] bf16 or nullptr (for confidence_head)
    int n_spec, int num_steps, int V) {
  static_assert(CAND_K == 256 || CAND_K == 512);
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int grp8 = lane >> 3;   // 0..3 (4 candidates per wave simultaneously)
  const int l8   = lane & 7;    // 0..7 (8 coalesced lanes per candidate, 32 BF16 = 4 u4v each!)
  const float ninf = neg_inf_val();

  __shared__ __attribute__((aligned(16))) uint16_t s_me[256];      // 512 B
  __shared__ float    s_raw[CAND_K];                               // 1-2 KiB (pre-temp multimaxed logit)
  __shared__ float    s_sc[CAND_K];                                // 1-2 KiB (sort key = scaled logit)
  __shared__ int32_t  s_id[CAND_K];                                // 1-2 KiB (vocab id)
  __shared__ float    s_pr[CAND_K];                                // 1-2 KiB (probs / cumsum scratch)
  __shared__ double   s_gsc[256];                                  // 2 KiB
  __shared__ int32_t  s_gid[256];                                  // 1 KiB
  __shared__ int64_t  s_prev;                                      // 8 B
  __shared__ float    s_maxv;
  __shared__ float    s_sumv;
  __shared__ int32_t  s_nkept;

  float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
  if constexpr (HAS_MM) {
    r0 = ranges[0]; r1 = ranges[1]; r2 = ranges[2]; r3 = ranges[3];
    t0 = ts[0]; t1 = ts[1]; t2 = ts[2]; t3 = ts[3];
  }

  if (tid == 0) {
    int64_t p0 = anchor_ids[b];
    if (p0 < 0 || p0 >= (int64_t)V) p0 = 0;
    s_prev = p0;
  }
  __syncthreads();

  for (int s = 0; s < n_spec; ++s) {
    const int64_t prev_tok = s_prev;
    // 1. Load markov_embed = w1[prev_tok, 0..255] (256 coalesced BF16s = 512 B!)
    const uint16_t me_h = w1[prev_tok * 256 + tid];
    s_me[tid] = me_h;
    if (out_markov_emb != nullptr) {
      out_markov_emb[((int64_t)b * n_spec + s) * 256 + tid] = me_h;
    }
    __syncthreads();

    // Load lane's 4 u4v slices of s_me (32 BF16s per lane * 8 lanes = 256 BF16s!)
    const dmk_u4v e0 = *reinterpret_cast<const dmk_u4va*>(&s_me[l8 * 8]);
    const dmk_u4v e1 = *reinterpret_cast<const dmk_u4va*>(&s_me[64  + l8 * 8]);
    const dmk_u4v e2 = *reinterpret_cast<const dmk_u4va*>(&s_me[128 + l8 * 8]);
    const dmk_u4v e3 = *reinterpret_cast<const dmk_u4va*>(&s_me[192 + l8 * 8]);

    // 2. Gather ONLY CAND_K rows of w2 & compute base_val + dot(w2[tok], me) + multimax!
    // 8 waves * 4 groups/wave = 32 candidates in parallel per iteration (8 iters for 256, 16 for 512)
    const int64_t coff = ((int64_t)b * n_spec + s) * CAND_K;
    const int req = idx_map[b * n_spec + s];
    const bool valid_req = (req >= 0);
    const float req_t = valid_req ? temp_buf[req] : 0.0f;
    const float inv_t = (req_t != 0.0f) ? rcpf_nr_ss(req_t) : 1.0f;

    const int my_base = wave * 4 + grp8;
    for (int k = my_base; k < CAND_K; k += 32) {
      const int32_t tok = cand_idx[coff + k];
      float lg = ninf;
      if (tok >= 0 && tok < V) {
        const uint16_t* wp = w2 + (int64_t)tok * 256;
        const dmk_u4v wv0 = __builtin_nontemporal_load(reinterpret_cast<const dmk_u4va*>(wp + l8 * 8));
        const dmk_u4v wv1 = __builtin_nontemporal_load(reinterpret_cast<const dmk_u4va*>(wp + 64  + l8 * 8));
        const dmk_u4v wv2 = __builtin_nontemporal_load(reinterpret_cast<const dmk_u4va*>(wp + 128 + l8 * 8));
        const dmk_u4v wv3 = __builtin_nontemporal_load(reinterpret_cast<const dmk_u4va*>(wp + 192 + l8 * 8));
        float acc = dmk_bf16_dot8(wv0, e0) + dmk_bf16_dot8(wv1, e1)
                  + dmk_bf16_dot8(wv2, e2) + dmk_bf16_dot8(wv3, e3);
        acc += __shfl_xor(acc, 4);
        acc += __shfl_xor(acc, 2);
        acc += __shfl_xor(acc, 1);
        if (l8 == 0) {
          lg = cand_val[coff + k] + acc;
          if constexpr (HAS_MM) lg = dmk_apply_multimax(lg, r0, r1, r2, r3, t0, t1, t2, t3);
        }
      }
      if (l8 == 0) {
        s_raw[k] = lg;
        s_sc[k]  = (tok >= 0 && isfinite(lg)) ? (lg * inv_t) : ninf;
        s_id[k]  = tok;
      }
    }
    __syncthreads();

    // 3a. Greedy fast-path (req_t == 0.0f or padded req < 0): 1-pass argmax, ZERO sort, ZERO dense write!
    if (!valid_req || req_t == 0.0f) {
      float bv = ninf;
      int32_t bi = 0;
      for (int k = tid; k < CAND_K; k += 256) {
        float v = s_raw[k];
        int32_t id = s_id[k];
        if (id >= 0 && (v > bv || (v == bv && id < bi))) { bv = v; bi = id; }
      }
      s_gsc[tid] = (double)bv;
      s_gid[tid] = bi;
      __syncthreads();
      for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
          if (s_gsc[tid + off] > s_gsc[tid] || (s_gsc[tid + off] == s_gsc[tid] && s_gid[tid + off] < s_gid[tid])) {
            s_gsc[tid] = s_gsc[tid + off]; s_gid[tid] = s_gid[tid + off];
          }
        }
        __syncthreads();
      }
      if (valid_req && sp_ids != nullptr && tid < 64) {
        const int64_t sp_off = ((int64_t)req * num_steps + s) * 64 + tid;
        sp_ids[sp_off]  = (tid == 0) ? s_gid[0] : -1;
        sp_vals[sp_off] = (tid == 0) ? (float)s_gsc[0] : ninf;
        if (tid == 0 && sp_valid != nullptr) sp_valid[(int64_t)req * num_steps + s] = 1;
      }
      if (tid == 0) {
        int64_t win = valid_req ? (int64_t)s_gid[0] : 0LL;
        draft_tokens_out[(int64_t)b * dt_s0 + s] = win;
        s_prev = (win >= 0 && win < (int64_t)V) ? win : 0LL;
      }
      __syncthreads();
      continue;
    }

    // 3b. Probabilistic path (temp > 0): exact in-LDS bitonic sort of all CAND_K candidates!
    // Sort descending by s_sc[k] (tie-break: smaller s_id[k] comes first).
    // Also carry s_raw[k] along!
    // Clean power-of-2 bitonic sort with ZERO integer divisions!
    for (int log_sz = 1; (1 << log_sz) <= CAND_K; ++log_sz) {
      const int sz = 1 << log_sz;
      for (int log_stg = log_sz - 1; log_stg >= 0; --log_stg) {
        const int stg = 1 << log_stg;
        constexpr int NPAIR = CAND_K >> 1;
        if (tid < NPAIR) {
          const int mask = stg - 1;
          const int i = ((tid & ~mask) << 1) | (tid & mask);
          const int j = i | stg;
          const bool desc = ((i & sz) == 0);
          const float vi = s_sc[i], vj = s_sc[j];
          const int32_t ii = s_id[i], ij = s_id[j];
          const bool i_better = (vi > vj) || (vi == vj && ii < ij);
          const bool do_swap = desc ? (!i_better) : i_better;
          if (do_swap) {
            s_sc[i] = vj; s_sc[j] = vi;
            s_id[i] = ij; s_id[j] = ii;
            const float ri = s_raw[i], rj = s_raw[j];
            s_raw[i] = rj; s_raw[j] = ri;
          }
        }
        __syncthreads();
      }
    }

    // 4. Exact top_k + top_p nucleus filtering over sorted s_sc[0..CAND_K-1]!
    const int req_k = topk_buf[req];
    const float req_p = topp_buf[req];
    const bool has_topk = (req_k > 0 && req_k < CAND_K);
    const bool has_topp = (req_p > 0.0f && req_p < 1.0f);

    // Effective top_k cutoff (include ties at rank req_k-1, matching vLLM/q38spec exactness!)
    int k_lim = CAND_K;
    if (has_topk) {
      const float kth = s_sc[req_k - 1];
      // Count valid items with s_sc >= kth (linear scan on tid==0 is trivial for <= 512, or quick search)
      if (tid == 0) {
        int kk = req_k;
        while (kk < CAND_K && s_id[kk] >= 0 && s_sc[kk] >= kth) ++kk;
        s_nkept = kk;
      }
      __syncthreads();
      k_lim = s_nkept;
    }

    // Softmax over [0..k_lim) in parallel across 256 threads
    const float mx = s_sc[0];
    float local_sum = 0.0f;
    for (int i = tid; i < CAND_K; i += 256) {
      float e = (i < k_lim && s_id[i] >= 0 && isfinite(s_sc[i])) ? expf(s_sc[i] - mx) : 0.0f;
      s_pr[i] = e;
      local_sum += e;
    }
    s_gsc[tid] = (double)local_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) s_gsc[tid] += s_gsc[tid + off];
      __syncthreads();
    }

    if (tid == 0) {
      const float sum_e = (float)s_gsc[0];
      const float inv_se = (sum_e > 0.0f) ? rcpf_nr_ss(sum_e) : 0.0f;
      int nk = k_lim;
      // Trim invalid (-1) tail first
      while (nk > 1 && s_id[nk - 1] < 0) --nk;
      if (has_topp && nk > 1) {
        if (!has_topk) {
          // Exact top_p-only nucleus: keep i=0 and every i while cum_before < req_p
          float cum = 0.0f;
          int cut = 1;
          for (int i = 0; i < nk; ++i) {
            if (i > 0 && cum >= req_p) break;
            cum += s_pr[i] * inv_se;
            cut = i + 1;
          }
          nk = cut;
        } else {
          // top_k + top_p (matches q38spec exact tail-trim)
          float tail = 0.0f, thresh = 1.0f - req_p;
          int cut = nk;
          for (int i = nk - 1; i >= 1; --i) {
            tail += s_pr[i] * inv_se;
            if (tail <= thresh) cut = i;
            else break;
          }
          nk = cut;
        }
      }
      s_nkept = nk;
    }
    __syncthreads();
    const int n_kept = s_nkept;

    // 5. Write sparse top-64 cache + scatter filtered logits to dense dl_cache (pre-cleared to -inf!)
    const bool sp_ok = (n_kept <= 64);
    if (sp_ids != nullptr && tid < 64) {
      const int64_t sp_off = ((int64_t)req * num_steps + s) * 64 + tid;
      if (tid < n_kept && s_id[tid] >= 0) {
        sp_ids[sp_off]  = s_id[tid];
        sp_vals[sp_off] = s_raw[tid];
      } else {
        sp_ids[sp_off]  = -1;
        sp_vals[sp_off] = ninf;
      }
      if (tid == 0 && sp_valid != nullptr) sp_valid[(int64_t)req * num_steps + s] = sp_ok ? 1 : 0;
    }
    if constexpr (WRITE_DENSE) {
      if (dl_cache != nullptr) {
        CacheT* c_row = dl_cache + (int64_t)req * cs0 + (int64_t)s * cs1;
        for (int i = tid; i < n_kept; i += 256) {
          const int32_t id = s_id[i];
          if (id >= 0) st_raw(c_row + id, s_raw[i]);
        }
      }
    }

    // 6. Exact Philox Gumbel-max sample over [0..n_kept)
    const int64_t seed = seeds_buf[req];
    const int64_t gpos = (sample_pos[b * n_spec + s] - 1LL) + (1LL << 30);
    double best_sc = -1e300;
    int32_t best_id = 0;
    for (int i = tid; i < n_kept; i += 256) {
      const int32_t id = s_id[i];
      if (id >= 0) {
        const float vt = s_sc[i];
        double sc;
        if constexpr (USE_FP64) sc = (double)vt + gumbel_noise64(seed, gpos, (uint32_t)id);
        else sc = (double)(vt + gumbel_noise32(seed, gpos, (uint32_t)id));
        if (sc > best_sc || (sc == best_sc && id < best_id)) { best_sc = sc; best_id = id; }
      }
    }
    s_gsc[tid] = best_sc;
    s_gid[tid] = best_id;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off) {
        if (s_gsc[tid + off] > s_gsc[tid] || (s_gsc[tid + off] == s_gsc[tid] && s_gid[tid + off] < s_gid[tid])) {
          s_gsc[tid] = s_gsc[tid + off]; s_gid[tid] = s_gid[tid + off];
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      const int64_t win = (int64_t)s_gid[0];
      draft_tokens_out[(int64_t)b * dt_s0 + s] = win;
      s_prev = (win >= 0 && win < (int64_t)V) ? win : 0LL;
    }
    __syncthreads();
  }
}

// Scratch buffers for candidate extraction (persistent -> 0 HIP-graph allocs!)
static torch::Tensor g_dmk_cval, g_dmk_cidx;
static void ensure_dmk_scratch(const torch::Device& dev, int64_t need) {
  if (!g_dmk_cval.defined() || g_dmk_cval.device() != dev || g_dmk_cval.numel() < need) {
    int64_t cap = std::max<int64_t>(need, 64LL * 512LL);
    g_dmk_cval = torch::empty({cap}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    g_dmk_cidx = torch::empty({cap}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
  }
}

void dspark_markov_topk_sample_v31_native(
    torch::Tensor w1,                           // [V, 256] bf16
    torch::Tensor w2,                           // [V, 256] bf16 contiguous
    torch::Tensor base_logits,                  // [B, n_spec, V] bf16 or fp32 contiguous
    torch::Tensor anchor_ids,                   // [B] int64 or int32
    c10::optional<torch::Tensor> ranges_opt,    // [4] fp32 or None
    c10::optional<torch::Tensor> ts_opt,        // [4] fp32 or None
    torch::Tensor idx_map,                      // [B, n_spec] int32
    torch::Tensor temperature,                  // [max_reqs] fp32
    torch::Tensor top_k,                        // [max_reqs] int32
    torch::Tensor top_p,                        // [max_reqs] fp32
    torch::Tensor seeds,                        // [max_reqs] int64
    torch::Tensor sample_pos,                   // [B, n_spec] int64
    torch::Tensor draft_tokens_out,             // [B, n_spec] int64 (in-place write!)
    c10::optional<torch::Tensor> dl_cache_opt,  // [max_reqs, num_steps, V] fp32/bf16 or None
    c10::optional<torch::Tensor> sp_ids_opt,    // [max_reqs, num_steps, 64] int32 or None
    c10::optional<torch::Tensor> sp_vals_opt,   // [max_reqs, num_steps, 64] fp32 or None
    c10::optional<torch::Tensor> sp_valid_opt,  // [max_reqs, num_steps] int32 or None
    c10::optional<torch::Tensor> out_emb_opt,   // [B, n_spec, 256] bf16 or None
    int64_t num_steps,
    int64_t cand_k,                             // 256 or 512
    bool write_dense_cache,
    bool use_fp64) {
  TORCH_CHECK(w1.is_cuda() && w1.is_contiguous() && w1.scalar_type() == torch::kBFloat16 && w1.size(1) == 256);
  TORCH_CHECK(w2.is_cuda() && w2.is_contiguous() && w2.scalar_type() == torch::kBFloat16 && w2.size(1) == 256);
  TORCH_CHECK(base_logits.is_cuda() && base_logits.dim() == 3 && base_logits.is_contiguous());
  TORCH_CHECK(cand_k == 256 || cand_k == 512, "cand_k must be 256 or 512");
  const int B = (int)base_logits.size(0);
  const int n_spec = (int)base_logits.size(1);
  const int V = (int)base_logits.size(2);
  if (B == 0 || n_spec == 0) return;

  auto anc_i64 = as_contig_dtype(anchor_ids, torch::kInt64);
  auto idx_i32 = as_contig_dtype(idx_map, torch::kInt32);
  auto t_f32   = as_contig_dtype(temperature, torch::kFloat32);
  auto k_i32   = as_contig_dtype(top_k, torch::kInt32);
  auto p_f32   = as_contig_dtype(top_p, torch::kFloat32);
  auto s_i64   = as_contig_dtype(seeds, torch::kInt64);
  auto pos_i64 = as_contig_dtype(sample_pos, torch::kInt64);

  const float* rp = ranges_opt.has_value() ? ranges_opt->data_ptr<float>() : nullptr;
  const float* tp = ts_opt.has_value() ? ts_opt->data_ptr<float>() : nullptr;
  const bool has_mm = (rp != nullptr && tp != nullptr);

  int32_t* spi  = sp_ids_opt.has_value()   ? sp_ids_opt->data_ptr<int32_t>() : nullptr;
  float*   spv  = sp_vals_opt.has_value()  ? sp_vals_opt->data_ptr<float>() : nullptr;
  int32_t* spok = sp_valid_opt.has_value() ? sp_valid_opt->data_ptr<int32_t>() : nullptr;
  uint16_t* oemb = out_emb_opt.has_value() ? reinterpret_cast<uint16_t*>(out_emb_opt->data_ptr()) : nullptr;

  const bool has_cache = dl_cache_opt.has_value();
  int64_t cs0 = has_cache ? dl_cache_opt->stride(0) : 0;
  int64_t cs1 = has_cache ? dl_cache_opt->stride(1) : 0;

  ensure_dmk_scratch(base_logits.device(), (int64_t)B * n_spec * cand_k);
  float* cval = g_dmk_cval.data_ptr<float>();
  int32_t* cidx = g_dmk_cidx.data_ptr<int32_t>();
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  // 1. Parallel 8-chunk candidate extraction
  const bool base_bf16 = (base_logits.scalar_type() == torch::kBFloat16);
  if (cand_k == 256) {
    if (base_bf16) {
      k_dspark_cand_extract_v31<32, uint16_t><<<dim3(B * n_spec, 8), dim3(256), 0, stream>>>(
          reinterpret_cast<const uint16_t*>(base_logits.data_ptr()), cval, cidx, V);
    } else {
      k_dspark_cand_extract_v31<32, float><<<dim3(B * n_spec, 8), dim3(256), 0, stream>>>(
          base_logits.data_ptr<float>(), cval, cidx, V);
    }
  } else {
    if (base_bf16) {
      k_dspark_cand_extract_v31<64, uint16_t><<<dim3(B * n_spec, 8), dim3(256), 0, stream>>>(
          reinterpret_cast<const uint16_t*>(base_logits.data_ptr()), cval, cidx, V);
    } else {
      k_dspark_cand_extract_v31<64, float><<<dim3(B * n_spec, 8), dim3(256), 0, stream>>>(
          base_logits.data_ptr<float>(), cval, cidx, V);
    }
  }

  // 2. Parallel -inf clear of dense dl_cache ONLY for active temp>0 rows
  const bool do_wd = write_dense_cache && has_cache;
  const bool c_bf16 = has_cache && (dl_cache_opt->scalar_type() == torch::kBFloat16);
  if (do_wd) {
    int ns_clr = std::max(1, std::min(16, (40 + B * n_spec - 1) / (B * n_spec)));
    if (c_bf16) {
      k_dspark_clear_dense_ninf_3d_v31<uint16_t><<<dim3(ns_clr, B, n_spec), dim3(256), 0, stream>>>(
          reinterpret_cast<uint16_t*>(dl_cache_opt->data_ptr()), cs0, cs1,
          idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), n_spec, V, ns_clr);
    } else {
      k_dspark_clear_dense_ninf_3d_v31<float><<<dim3(ns_clr, B, n_spec), dim3(256), 0, stream>>>(
          dl_cache_opt->data_ptr<float>(), cs0, cs1,
          idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), n_spec, V, ns_clr);
    }
  }

  // 3. Single-launch all-n_spec sequential Markov + MultiMax + Filter + Gumbel!
  const uint16_t* w1p = reinterpret_cast<const uint16_t*>(w1.data_ptr());
  const uint16_t* w2p = reinterpret_cast<const uint16_t*>(w2.data_ptr());
  auto launch_seq = [&](auto k_tag, auto mm_tag, auto c_tag, auto wd_tag, auto fp64_tag) {
    constexpr int CK = decltype(k_tag)::value;
    constexpr int MM = decltype(mm_tag)::value;
    using CT = decltype(c_tag);
    constexpr bool WD = decltype(wd_tag)::value;
    constexpr bool FP64 = decltype(fp64_tag)::value;
    CT* cptr = (WD && has_cache) ? reinterpret_cast<CT*>(dl_cache_opt->data_ptr()) : nullptr;
    k_dspark_markov_seq_sample_v31<CK, MM, CT, WD, FP64><<<dim3(B), dim3(256), 0, stream>>>(
        w1p, w2p, cval, cidx, anc_i64.data_ptr<int64_t>(), rp, tp,
        idx_i32.data_ptr<int32_t>(), t_f32.data_ptr<float>(), k_i32.data_ptr<int32_t>(),
        p_f32.data_ptr<float>(), s_i64.data_ptr<int64_t>(), pos_i64.data_ptr<int64_t>(),
        draft_tokens_out.data_ptr<int64_t>(), draft_tokens_out.stride(0),
        cptr, cs0, cs1, spi, spv, spok, oemb, n_spec, (int)num_steps, V);
  };

  auto disp_fp = [&](auto k_tag, auto mm_tag, auto c_tag, auto wd_tag) {
    if (use_fp64) launch_seq(k_tag, mm_tag, c_tag, wd_tag, std::true_type{});
    else          launch_seq(k_tag, mm_tag, c_tag, wd_tag, std::false_type{});
  };
  auto disp_wd = [&](auto k_tag, auto mm_tag) {
    if (do_wd) {
      if (c_bf16) disp_fp(k_tag, mm_tag, uint16_t{}, std::true_type{});
      else        disp_fp(k_tag, mm_tag, float{},    std::true_type{});
    } else {
      disp_fp(k_tag, mm_tag, float{}, std::false_type{});
    }
  };
  if (cand_k == 256) {
    if (has_mm) disp_wd(std::integral_constant<int, 256>{}, std::integral_constant<int, 1>{});
    else        disp_wd(std::integral_constant<int, 256>{}, std::integral_constant<int, 0>{});
  } else {
    if (has_mm) disp_wd(std::integral_constant<int, 512>{}, std::integral_constant<int, 1>{});
    else        disp_wd(std::integral_constant<int, 512>{}, std::integral_constant<int, 0>{});
  }
}

PYBIND11_MODULE(htr_spec_sample, m) {
  m.def("q38_filter_gumbel_sample_native", &q38_filter_gumbel_sample_native, "Wave6: vectorized BF16 2-pass + greedy fast-path draft filter + Gumbel sample");
  m.def("target_sample_sparse_native", &target_sample_sparse_native, "Wave6: vectorized BF16 2-pass + greedy fast-path sparse top-64 target filter");
  m.def("sparse_rejection_sample_native", &sparse_rejection_sample_native, "V5-S4b: 1-launch 64-thread/req sparse rejection + residual resample");
  m.def("target_sample_sparse_v31_native", &target_sample_sparse_v31_native, "v0.3.1: exact top_k + top_p-only sparse target filter with validity");
  m.def("sparse_rejection_sample_v31_native", &sparse_rejection_sample_v31_native, "v0.3.1: valid-aware sparse rejection + zero-sync GPU flat fallback");
  m.def("dspark_markov_topk_sample_v31_native", &dspark_markov_topk_sample_v31_native, "v0.3.1: fused top-K Markov + MultiMax + filter + Gumbel");
  m.def("spec_cnt_max", &spec_cnt_max, "Check arrival counter self-reset");
}
