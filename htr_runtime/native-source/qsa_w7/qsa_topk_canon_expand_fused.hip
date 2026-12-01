#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

static constexpr int NT = 256;
static constexpr int NW = 8;
static constexpr int MAX_K = 512;

__device__ __forceinline__ uint32_t f32_to_ord(float x) {
  uint32_t u = __float_as_uint(x);
  // Canonicalize -0.0f -> +0.0f; map NaN to 0 (smallest)
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  if (u == 0x80000000u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float ord_to_f32(uint32_t o) {
  uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t wave_sum_u32(uint32_t v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor(v, o, 32);
  return v;
}

__device__ __forceinline__ uint32_t wave_min_u32(uint32_t v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    uint32_t t = __shfl_xor(v, o, 32);
    v = (t < v) ? t : v;
  }
  return v;
}

__device__ __forceinline__ uint32_t wave_max_u32(uint32_t v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    uint32_t t = __shfl_xor(v, o, 32);
    v = (t > v) ? t : v;
  }
  return v;
}

__device__ __forceinline__ uint32_t wave_incl_scan_u32(uint32_t v, int lane) {
#pragma unroll
  for (int o = 1; o <= 16; o <<= 1) {
    uint32_t t = __shfl_up(v, o, 32);
    if (lane >= o) v += t;
  }
  return v;
}

__device__ __forceinline__ int lower_bound_lds(const int32_t* arr, int n, int val) {
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (arr[mid] < val) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Find descending bin in hist[0..NBINS-1] containing 1-based rank `rem`.
// NBINS must be 2048 (8 bins/thread) or 1024 (4 bins/thread).
template <int NBINS>
__device__ __forceinline__ void find_radix_bin(
    const uint32_t* __restrict__ hist,
    uint32_t rem,
    int tid, int wv, int lane,
    uint32_t* __restrict__ s_wsum,
    uint32_t* __restrict__ s_out_bin,
    uint32_t* __restrict__ s_out_rem,
    uint32_t* __restrict__ s_out_cnt) {
  constexpr int BPT = NBINS / NT;  // 8 for 2048, 4 for 1024
  // Thread `tid` owns descending bins: b_hi = NBINS - 1 - tid * BPT down to b_hi - (BPT - 1)
  const int b_hi = NBINS - 1 - tid * BPT;
  uint32_t local_sum = 0;
#pragma unroll
  for (int k = 0; k < BPT; ++k) {
    local_sum += hist[b_hi - k];
  }
  const uint32_t w_incl = wave_incl_scan_u32(local_sum, lane);
  if (lane == 31) s_wsum[wv] = w_incl;
  __syncthreads();

  uint32_t wave_off = 0;
#pragma unroll
  for (int j = 0; j < NW; ++j) {
    if (j < wv) wave_off += s_wsum[j];
  }
  const uint32_t t_excl = wave_off + (w_incl - local_sum);
  const uint32_t t_incl = wave_off + w_incl;

  if (t_excl < rem && t_incl >= rem) {
    uint32_t acc = t_excl;
#pragma unroll
    for (int k = 0; k < BPT; ++k) {
      const uint32_t b = (uint32_t)(b_hi - k);
      const uint32_t c = hist[b];
      if (acc + c >= rem) {
        *s_out_bin = b;
        *s_out_rem = rem - acc;
        *s_out_cnt = c;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();
}

}  // namespace

extern "C" __global__ __launch_bounds__(256)
void qsa_topk_canon_expand_fused(
    const float* __restrict__ logits,
    const int32_t* __restrict__ visible_blocks,
    const int64_t* __restrict__ query_positions,
    const int32_t* __restrict__ sequence_lengths,
    const int32_t* __restrict__ token_to_req,
    int32_t* __restrict__ out,
    int64_t ls0,
    int64_t ls1,
    int64_t vs,
    int64_t so0,
    int64_t so1,
    int32_t rows,
    int32_t W,
    int32_t K,
    int32_t num_requests,
    int32_t compress_ratio,
    int32_t output_width) {
  const int row = (int)blockIdx.x;
  if (row >= rows) return;

  __shared__ union {
    uint32_t hist[2048];
    struct {
      int32_t gt[MAX_K];
      int32_t eq[MAX_K];
    } sel;
  } smem;
  __shared__ int32_t s_blk[MAX_K];
  __shared__ uint32_t s_wsum[NW];
  __shared__ uint32_t s_wmin[NW];
  __shared__ uint32_t s_wmax[NW];
  __shared__ int32_t s_wgt[NW];
  __shared__ int32_t s_weq[NW];
  __shared__ uint32_t s_bin;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_cnt;

  const int tid = (int)threadIdx.x;
  const int wv = tid >> 5;
  const int lane = tid & 31;

  const int v_raw = visible_blocks[(int64_t)row * vs];
  const int v = (v_raw <= 0) ? 0 : (v_raw < W ? v_raw : W);
  const int nsel = (v < K) ? v : K;

  // Fast path: v <= K -> every visible block 0..v-1 is selected in ascending order!
  if (v <= K) {
    for (int ki = tid; ki < K; ki += NT) {
      s_blk[ki] = (ki < v) ? ki : -1;
    }
    __syncthreads();
  } else {
    const float* lrow = logits + (int64_t)row * ls0;
    const bool contig4 = (ls1 == 1) && (((uintptr_t)lrow & 15u) == 0u);
    const int v4 = contig4 ? (v & ~3) : 0;

    // ------------------------------------------------------------------
    // PASS 1: 11-bit top histogram (bits 31..21, 2048 bins)
    // Skip LDS atomics for +0.0f (ord==0x80000000) & -inf (ord==0x007fffff)!
    // ------------------------------------------------------------------
#pragma unroll
    for (int i = 0; i < 8; ++i) smem.hist[tid + i * NT] = 0u;
    __syncthreads();

    uint32_t zero_cnt = 0u;
    uint32_t ninf_cnt = 0u;
    auto push_p1 = [&](float val) {
      const uint32_t o = f32_to_ord(val);
      if (o == 0x80000000u) {
        ++zero_cnt;
      } else if (o == 0x007FFFFFu) {
        ++ninf_cnt;
      } else {
        atomicAdd(&smem.hist[o >> 21], 1u);
      }
    };

    if (contig4) {
      const float4* l4 = reinterpret_cast<const float4*>(lrow);
      const int n4 = v4 >> 2;
      for (int i = tid; i < n4; i += NT) {
        const float4 f = l4[i];
        push_p1(f.x); push_p1(f.y); push_p1(f.z); push_p1(f.w);
      }
      for (int c = v4 + tid; c < v; c += NT) push_p1(lrow[c]);
    } else {
      for (int c = tid; c < v; c += NT) push_p1(lrow[(int64_t)c * ls1]);
    }

    const uint32_t wz = wave_sum_u32(zero_cnt);
    const uint32_t wn = wave_sum_u32(ninf_cnt);
    if (lane == 0) {
      if (wz) atomicAdd(&smem.hist[0x80000000u >> 21], wz);  // bin 1024
      if (wn) atomicAdd(&smem.hist[0x007FFFFFu >> 21], wn);  // bin 3
    }
    __syncthreads();

    find_radix_bin<2048>(smem.hist, (uint32_t)nsel, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
    const uint32_t b0 = s_bin;
    const uint32_t rem1 = s_rem;
    const uint32_t cnt1 = s_cnt;

    uint32_t kth_ord = 0u;

    // ------------------------------------------------------------------
    // PASS 2: 11-bit mid histogram (bits 20..10, 2048 bins) + min/max check
    // ------------------------------------------------------------------
#pragma unroll
    for (int i = 0; i < 8; ++i) smem.hist[tid + i * NT] = 0u;
    __syncthreads();

    uint32_t p2_min = 0xFFFFFFFFu;
    uint32_t p2_max = 0u;
    uint32_t p2_zero = 0u;
    auto push_p2 = [&](float val) {
      const uint32_t o = f32_to_ord(val);
      if ((o >> 21) == b0) {
        if (o < p2_min) p2_min = o;
        if (o > p2_max) p2_max = o;
        if (o == 0x80000000u) {
          ++p2_zero;
        } else {
          atomicAdd(&smem.hist[(o >> 10) & 2047u], 1u);
        }
      }
    };

    if (contig4) {
      const float4* l4 = reinterpret_cast<const float4*>(lrow);
      const int n4 = v4 >> 2;
      for (int i = tid; i < n4; i += NT) {
        const float4 f = l4[i];
        push_p2(f.x); push_p2(f.y); push_p2(f.z); push_p2(f.w);
      }
      for (int c = v4 + tid; c < v; c += NT) push_p2(lrow[c]);
    } else {
      for (int c = tid; c < v; c += NT) push_p2(lrow[(int64_t)c * ls1]);
    }

    const uint32_t wz2 = wave_sum_u32(p2_zero);
    const uint32_t wmn2 = wave_min_u32(p2_min);
    const uint32_t wmx2 = wave_max_u32(p2_max);
    if (lane == 0) {
      if (wz2) atomicAdd(&smem.hist[0u], wz2);
      s_wmin[wv] = wmn2;
      s_wmax[wv] = wmx2;
    }
    __syncthreads();

    uint32_t g_min = 0xFFFFFFFFu, g_max = 0u;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
      if (s_wmin[j] < g_min) g_min = s_wmin[j];
      if (s_wmax[j] > g_max) g_max = s_wmax[j];
    }

    if (g_min == g_max || cnt1 == 1u) {
      kth_ord = g_min;
    } else if (rem1 == cnt1) {
      kth_ord = g_min;
    } else if (rem1 == 1u) {
      kth_ord = g_max;
    } else {
      find_radix_bin<2048>(smem.hist, rem1, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
      const uint32_t b1 = s_bin;
      const uint32_t rem2 = s_rem;
      const uint32_t cnt2 = s_cnt;
      const uint32_t pref22 = (b0 << 11) | b1;

      // ------------------------------------------------------------------
      // PASS 3: 10-bit low histogram (bits 9..0, 1024 bins) -> 32-bit EXACT!
      // ------------------------------------------------------------------
#pragma unroll
      for (int i = 0; i < 4; ++i) smem.hist[tid + i * NT] = 0u;
      __syncthreads();

      uint32_t p3_min = 0xFFFFFFFFu;
      uint32_t p3_max = 0u;
      auto push_p3 = [&](float val) {
        const uint32_t o = f32_to_ord(val);
        if ((o >> 10) == pref22) {
          if (o < p3_min) p3_min = o;
          if (o > p3_max) p3_max = o;
          atomicAdd(&smem.hist[o & 1023u], 1u);
        }
      };

      if (contig4) {
        const float4* l4 = reinterpret_cast<const float4*>(lrow);
        const int n4 = v4 >> 2;
        for (int i = tid; i < n4; i += NT) {
          const float4 f = l4[i];
          push_p3(f.x); push_p3(f.y); push_p3(f.z); push_p3(f.w);
        }
        for (int c = v4 + tid; c < v; c += NT) push_p3(lrow[c]);
      } else {
        for (int c = tid; c < v; c += NT) push_p3(lrow[(int64_t)c * ls1]);
      }

      const uint32_t wmn3 = wave_min_u32(p3_min);
      const uint32_t wmx3 = wave_max_u32(p3_max);
      if (lane == 0) {
        s_wmin[wv] = wmn3;
        s_wmax[wv] = wmx3;
      }
      __syncthreads();

      uint32_t g_min3 = 0xFFFFFFFFu, g_max3 = 0u;
#pragma unroll
      for (int j = 0; j < NW; ++j) {
        if (s_wmin[j] < g_min3) g_min3 = s_wmin[j];
        if (s_wmax[j] > g_max3) g_max3 = s_wmax[j];
      }

      if (g_min3 == g_max3 || cnt2 == 1u || rem2 == cnt2) {
        kth_ord = g_min3;
      } else if (rem2 == 1u) {
        kth_ord = g_max3;
      } else {
        find_radix_bin<1024>(smem.hist, rem2, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
        kth_ord = (pref22 << 10) | s_bin;
      }
    }

    const float kth = ord_to_f32(kth_ord);
    __syncthreads();

    // ------------------------------------------------------------------
    // STEP 3: Single-pass coalesced scan of logits[row, 0..v-1] with Wave32 ballot compaction!
    // Matches qsa_canon_expand_fused_v27.hip bit-for-bit.
    // ------------------------------------------------------------------
    for (int ki = tid; ki < K; ki += NT) s_blk[ki] = -1;

    int n_gt = 0;
    int n_eq = 0;
    const float neg_inf = -__builtin_inff();
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (int c0 = 0; c0 < v; c0 += NT) {
      const int c = c0 + tid;
      const bool valid = (c < v);
      const float sc = valid ? lrow[(int64_t)c * ls1] : neg_inf;
      const bool is_gt = valid && (sc > kth);
      const bool is_eq = valid && (sc == kth);

      const uint32_t bm_gt = __builtin_amdgcn_ballot_w32(is_gt);
      const uint32_t bm_eq = __builtin_amdgcn_ballot_w32(is_eq);
      if (lane == 0) {
        s_wgt[wv] = __popc(bm_gt);
        s_weq[wv] = __popc(bm_eq);
      }
      __syncthreads();

      int pre_gt = 0, tot_gt = 0;
      int pre_eq = 0, tot_eq = 0;
#pragma unroll
      for (int j = 0; j < NW; ++j) {
        if (j < wv) { pre_gt += s_wgt[j]; pre_eq += s_weq[j]; }
        tot_gt += s_wgt[j];
        tot_eq += s_weq[j];
      }

      if (is_gt) {
        const int pos = n_gt + pre_gt + __popc(bm_gt & lane_mask);
        if (pos < MAX_K) smem.sel.gt[pos] = c;
      }
      if (is_eq) {
        const int pos = n_eq + pre_eq + __popc(bm_eq & lane_mask);
        if (pos < MAX_K) smem.sel.eq[pos] = c;
      }
      n_gt += tot_gt;
      n_eq += tot_eq;
      __syncthreads();
    }

    // Merge strictly sorted disjoint arrays gt[0..ng-1] & eq[0..ne-1] into s_blk[0..K-1]
    const int ng = (n_gt < K) ? n_gt : K;
    const int need = (nsel > ng) ? (nsel - ng) : 0;
    const int ne_cap = K - ng;
    const int ne_avail = (n_eq < ne_cap) ? n_eq : ne_cap;
    const int ne = (need < ne_avail) ? need : ne_avail;

    if (ne == 0) {
      for (int idx = tid; idx < ng; idx += NT) s_blk[idx] = smem.sel.gt[idx];
    } else {
      for (int idx = tid; idx < ng; idx += NT) {
        const int val = smem.sel.gt[idx];
        const int rk = idx + lower_bound_lds(smem.sel.eq, ne, val);
        if (rk < K) s_blk[rk] = val;
      }
      for (int idx = tid; idx < ne; idx += NT) {
        const int val = smem.sel.eq[idx];
        const int rk = idx + lower_bound_lds(smem.sel.gt, ng, val);
        if (rk < K) s_blk[rk] = val;
      }
    }
    __syncthreads();
  }

  // ------------------------------------------------------------------
  // STEP 4: Fused expansion into out[row, 0..output_width-1] (0 integer div!)
  // Qwen3.8 uses power-of-2 compress_ratio=4 -> exact bitshift!
  // ------------------------------------------------------------------
  const int cr_shift = __ffs(compress_ratio) - 1;
  const int cr_mask = compress_ratio - 1;

  const int64_t qpos = query_positions[row];
  const int req = token_to_req[row];
  const int32_t sl = (req >= 0 && req < num_requests) ? sequence_lengths[req] : 0;
  const int64_t ca = (qpos + 1) >> cr_shift;
  const int64_t cb = (int64_t)(sl >> cr_shift);
  int64_t complete_blocks = (ca < cb) ? ca : cb;
  if (complete_blocks > (int64_t)K) complete_blocks = (int64_t)K;
  if (complete_blocks < 0) complete_blocks = 0;
  const int64_t expanded_count = complete_blocks << cr_shift;
  const int64_t tail_start = ((qpos + 1) >> cr_shift) << cr_shift;
  const int64_t tail_count = (qpos + 1) - tail_start;

  int32_t* orow = out + (int64_t)row * so0;
  for (int col = tid; col < output_width; col += NT) {
    const bool is_exp = ((int64_t)col < expanded_count);
    int64_t token;
    if (is_exp) {
      const int br = col >> cr_shift;
      const int off = col & cr_mask;
      const int blk = s_blk[br];
      token = ((int64_t)blk << cr_shift) + (int64_t)off;
    } else {
      token = tail_start + ((int64_t)col - expanded_count);
    }
    const int64_t toff = (int64_t)col - expanded_count;
    const bool is_tail = (!is_exp) && (toff >= 0) && (toff < tail_count) && (toff < (int64_t)(compress_ratio - 1));
    const bool ok = (is_exp || is_tail) && (token >= 0) && (token < (int64_t)sl);
    orow[(int64_t)col * so1] = ok ? (int32_t)token : -1;
  }
}
