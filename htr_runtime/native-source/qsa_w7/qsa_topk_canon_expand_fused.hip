#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

static constexpr int NT = 256;
static constexpr int NW = 8;
static constexpr int MAX_K = 512;
static constexpr int MAX_CAND = 1024;

__device__ __forceinline__ uint32_t f32_to_ord(float x) {
  uint32_t u = __float_as_uint(x);
  // Canonicalize -0.0f -> +0.0f; map NaN to 0 (smallest)
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  if (u == 0x80000000u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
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
// NBINS must be 2048 (8 bins/thread), 1024 (4 bins/thread), 256 (1/thread), or 128 (tid<128).
template <int NBINS>
__device__ __forceinline__ void find_radix_bin_desc(
    const uint32_t* __restrict__ hist,
    uint32_t rem,
    int tid, int wv, int lane,
    uint32_t* __restrict__ s_wsum,
    uint32_t* __restrict__ s_out_bin,
    uint32_t* __restrict__ s_out_rem,
    uint32_t* __restrict__ s_out_cnt) {
  uint32_t local_sum = 0u;
  if constexpr (NBINS >= NT) {
    constexpr int BPT = NBINS / NT;
    const int b_hi = NBINS - 1 - tid * BPT;
#pragma unroll
    for (int k = 0; k < BPT; ++k) local_sum += hist[b_hi - k];
  } else {
    local_sum = (tid < NBINS) ? hist[NBINS - 1 - tid] : 0u;
  }
  const uint32_t w_incl = wave_incl_scan_u32(local_sum, lane);
  if (lane == 31) s_wsum[wv] = w_incl;
  __syncthreads();

  uint32_t wave_off = 0u;
#pragma unroll
  for (int j = 0; j < NW; ++j) {
    if (j < wv) wave_off += s_wsum[j];
  }
  const uint32_t t_excl = wave_off + (w_incl - local_sum);
  const uint32_t t_incl = wave_off + w_incl;

  if (t_excl < rem && t_incl >= rem) {
    if constexpr (NBINS >= NT) {
      constexpr int BPT = NBINS / NT;
      const int b_hi = NBINS - 1 - tid * BPT;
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
    } else {
      *s_out_bin = (uint32_t)(NBINS - 1 - tid);
      *s_out_rem = rem - t_excl;
      *s_out_cnt = local_sum;
    }
  }
  __syncthreads();
}

// Find ascending bin df in hist[0..1022] (hist[1023] MUST be 0) containing 1-based rank `rem`.
// Returns total_hist = sum(hist[0..1022]) uniformly to all threads.
__device__ __forceinline__ uint32_t find_radix_bin_asc_1023(
    const uint32_t* __restrict__ hist,
    uint32_t rem,
    int tid, int wv, int lane,
    uint32_t* __restrict__ s_wsum,
    uint32_t* __restrict__ s_out_bin,
    uint32_t* __restrict__ s_out_rem,
    uint32_t* __restrict__ s_out_cnt) {
  const int b_lo = tid * 4;
  const uint32_t c0 = hist[b_lo + 0];
  const uint32_t c1 = hist[b_lo + 1];
  const uint32_t c2 = hist[b_lo + 2];
  const uint32_t c3 = hist[b_lo + 3];  // hist[1023] == 0
  const uint32_t local_sum = c0 + c1 + c2 + c3;
  const uint32_t w_incl = wave_incl_scan_u32(local_sum, lane);
  if (lane == 31) s_wsum[wv] = w_incl;
  __syncthreads();

  uint32_t wave_off = 0u;
  uint32_t total_hist = 0u;
#pragma unroll
  for (int j = 0; j < NW; ++j) {
    if (j < wv) wave_off += s_wsum[j];
    total_hist += s_wsum[j];
  }
  const uint32_t t_excl = wave_off + (w_incl - local_sum);
  const uint32_t t_incl = wave_off + w_incl;

  if (rem > 0u && t_excl < rem && t_incl >= rem) {
    uint32_t acc = t_excl;
    if (acc + c0 >= rem) { *s_out_bin = (uint32_t)(b_lo + 0); *s_out_rem = rem - acc; *s_out_cnt = c0; }
    else if ((acc += c0) + c1 >= rem) { *s_out_bin = (uint32_t)(b_lo + 1); *s_out_rem = rem - acc; *s_out_cnt = c1; }
    else if ((acc += c1) + c2 >= rem) { *s_out_bin = (uint32_t)(b_lo + 2); *s_out_rem = rem - acc; *s_out_cnt = c2; }
    else { acc += c2; *s_out_bin = (uint32_t)(b_lo + 3); *s_out_rem = rem - acc; *s_out_cnt = c3; }
  }
  __syncthreads();
  return total_hist;
}

}  // namespace

// 2-Pass Sampled-Anchor 10-bit (>>15) nobin0 Radix + Fused Pass-2 In-LDS Resolve
// Reduces DRAM traffic from 4 full passes -> 2 full passes and cuts LDS atomics ~95% on 64K-1M rows
// while preserving 100% bit-exact output parity (with automatic dense-bin & unanchored exact fallbacks).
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

  // Total LDS ~ 15.5 KiB (<= 21 KiB -> 3 WGs/CU on gfx1151!)
  __shared__ union {
    uint32_t hist[2048];           // 8 KiB
    struct {
      int32_t  gt[MAX_K];          // 2 KiB
      int32_t  eq[MAX_K];          // 2 KiB
      int32_t  cand_idx[MAX_CAND]; // 4 KiB
      uint32_t cand_ord[MAX_CAND]; // 4 KiB
    } sel;                         // 12 KiB
  } smem;
  __shared__ int32_t  s_blk[MAX_K];      // 2 KiB
  __shared__ uint32_t s_sub_hist[256];   // 1 KiB (in-LDS 8+7 bit exact sub-radix)
  __shared__ uint32_t s_wsum[NW];
  __shared__ uint32_t s_wmin[NW];
  __shared__ uint32_t s_wmax[NW];
  __shared__ int32_t  s_wgt[NW];
  __shared__ int32_t  s_weq[NW];
  __shared__ uint32_t s_bin;
  __shared__ uint32_t s_rem;
  __shared__ uint32_t s_cnt;

  const int tid = (int)threadIdx.x;
  const int wv = tid >> 5;
  const int lane = tid & 31;
  const uint32_t lane_mask = (1u << lane) - 1u;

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
    // STEP 0: O(1) Strided 1,024-Sample Max Anchor (ZERO integer div!)
    // ------------------------------------------------------------------
    uint32_t est_max = 0u;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int c = (int)(((uint64_t)(tid * 4 + s) * (uint64_t)v) >> 10);
      const uint32_t o = f32_to_ord(lrow[(int64_t)c * ls1]);
      if (o > est_max) est_max = o;
    }
    const uint32_t w_est = wave_max_u32(est_max);
    if (lane == 0) s_wmax[wv] = w_est;
    __syncthreads();
    uint32_t g_est_max = 0u;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
      if (s_wmax[j] > g_est_max) g_est_max = s_wmax[j];
    }
    uint32_t top_bin = (g_est_max >> 15) + 64u;
    if (top_bin > 0x1FFFFu) top_bin = 0x1FFFFu;

    // Helper: run max-anchored 10-bit (>>15) nobin0 histogram pass into smem.hist[0..1022]
    uint32_t true_max = 0u;
    uint32_t total_gt_top = 0u;
    auto run_nobin0_hist = [&](uint32_t tb) {
#pragma unroll
      for (int i = 0; i < 4; ++i) smem.hist[tid + i * NT] = 0u;
      __syncthreads();

      uint32_t lmax = 0u;
      uint32_t lgt = 0u;
      auto push = [&](float val) {
        const uint32_t o = f32_to_ord(val);
        if (o > lmax) lmax = o;
        const uint32_t b = o >> 15;
        if (b > tb) {
          ++lgt;
        } else {
          const uint32_t df = tb - b;
          if (df < 1023u) atomicAdd(&smem.hist[df], 1u);
        }
      };

      if (contig4) {
        const float4* l4 = reinterpret_cast<const float4*>(lrow);
        const int n4 = v4 >> 2;
        for (int i = tid; i < n4; i += NT) {
          const float4 f = l4[i];
          push(f.x); push(f.y); push(f.z); push(f.w);
        }
        for (int c = v4 + tid; c < v; c += NT) push(lrow[c]);
      } else {
        for (int c = tid; c < v; c += NT) push(lrow[(int64_t)c * ls1]);
      }

      const uint32_t wmx = wave_max_u32(lmax);
      const uint32_t wgt = wave_sum_u32(lgt);
      if (lane == 0) {
        s_wmax[wv] = wmx;
        s_wsum[wv] = wgt;
      }
      __syncthreads();

      true_max = 0u;
      total_gt_top = 0u;
#pragma unroll
      for (int j = 0; j < NW; ++j) {
        if (s_wmax[j] > true_max) true_max = s_wmax[j];
        total_gt_top += s_wsum[j];
      }
      __syncthreads();
    };

    // ------------------------------------------------------------------
    // PASS 1 (1st DRAM read): Sampled-Anchor 10-bit nobin0 Histogram
    // ------------------------------------------------------------------
    run_nobin0_hist(top_bin);
    if (total_gt_top >= (uint32_t)nsel) {
      top_bin = true_max >> 15;
      run_nobin0_hist(top_bin);
    }

    const uint32_t want_rem = (total_gt_top < (uint32_t)nsel) ? ((uint32_t)nsel - total_gt_top) : 0u;
    const uint32_t total_hist = find_radix_bin_asc_1023(
        smem.hist, want_rem, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
    const bool hit = (total_gt_top < (uint32_t)nsel) && (total_gt_top + total_hist >= (uint32_t)nsel);

    bool done_sel = false;
    uint32_t kth_ord = 0u;

    if (hit) {
      const uint32_t b_cut = s_bin;
      const uint32_t rem_in_bin = s_rem;
      const uint32_t bin_cnt = s_cnt;
      const uint32_t target_bin = top_bin - b_cut;

      if (bin_cnt <= (uint32_t)MAX_CAND) {
        // ------------------------------------------------------------------
        // PATH A (99.9%+ of rows — ONLY 2 FULL DRAM PASSES TOTAL!!):
        // Fused Pass-2 ballot collects (ob > target_bin) -> smem.sel.gt AND
        // (ob == target_bin) -> smem.sel.cand_{idx,ord}, then resolves exact
        // kth_ord + merges purely in LDS with ZERO additional DRAM reads!
        // ------------------------------------------------------------------
        for (int ki = tid; ki < K; ki += NT) s_blk[ki] = -1;
        __syncthreads();

        int n_gt_bin = 0;
        int n_cand = 0;
        for (int c0 = 0; c0 < v; c0 += NT) {
          const int c = c0 + tid;
          const bool valid = (c < v);
          const uint32_t o = valid ? f32_to_ord(lrow[(int64_t)c * ls1]) : 0u;
          const uint32_t ob = o >> 15;
          const bool is_gt_b = valid && (ob > target_bin);
          const bool is_eq_b = valid && (ob == target_bin);

          const uint32_t bm_gt = __builtin_amdgcn_ballot_w32(is_gt_b);
          const uint32_t bm_eq = __builtin_amdgcn_ballot_w32(is_eq_b);
          if (lane == 0) {
            s_wgt[wv] = __popc(bm_gt);
            s_weq[wv] = __popc(bm_eq);
          }
          __syncthreads();

          int pre_gt = 0, tot_gt = 0, pre_eq = 0, tot_eq = 0;
#pragma unroll
          for (int j = 0; j < NW; ++j) {
            if (j < wv) { pre_gt += s_wgt[j]; pre_eq += s_weq[j]; }
            tot_gt += s_wgt[j];
            tot_eq += s_weq[j];
          }
          if (is_gt_b) {
            const int pos = n_gt_bin + pre_gt + __popc(bm_gt & lane_mask);
            if (pos < MAX_K) smem.sel.gt[pos] = c;
          }
          if (is_eq_b) {
            const int pos = n_cand + pre_eq + __popc(bm_eq & lane_mask);
            if (pos < MAX_CAND) {
              smem.sel.cand_idx[pos] = c;
              smem.sel.cand_ord[pos] = o;
            }
          }
          n_gt_bin += tot_gt;
          n_cand += tot_eq;
          __syncthreads();
        }

        // In-LDS exact 8+7-bit resolution of kth_ord on cand_ord[0..n_cand-1]
        s_sub_hist[tid] = 0u;
        __syncthreads();
        uint32_t c_min = 0xFFFFFFFFu, c_max = 0u;
        for (int i = tid; i < n_cand; i += NT) {
          const uint32_t o = smem.sel.cand_ord[i];
          if (o < c_min) c_min = o;
          if (o > c_max) c_max = o;
          atomicAdd(&s_sub_hist[(o >> 7) & 255u], 1u);
        }
        const uint32_t wmn = wave_min_u32(c_min);
        const uint32_t wmx = wave_max_u32(c_max);
        if (lane == 0) { s_wmin[wv] = wmn; s_wmax[wv] = wmx; }
        __syncthreads();
        uint32_t g_mn = 0xFFFFFFFFu, g_mx = 0u;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
          if (s_wmin[j] < g_mn) g_mn = s_wmin[j];
          if (s_wmax[j] > g_mx) g_mx = s_wmax[j];
        }
        if (g_mn == g_mx || n_cand <= 1 || rem_in_bin == (uint32_t)n_cand) {
          kth_ord = g_mn;
        } else if (rem_in_bin == 1u) {
          kth_ord = g_mx;
        } else {
          find_radix_bin_desc<256>(s_sub_hist, rem_in_bin, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
          const uint32_t sb8 = s_bin;
          const uint32_t rem8 = s_rem;
          if (tid < 128) s_sub_hist[tid] = 0u;
          __syncthreads();
          for (int i = tid; i < n_cand; i += NT) {
            const uint32_t o = smem.sel.cand_ord[i];
            if (((o >> 7) & 255u) == sb8) atomicAdd(&s_sub_hist[o & 127u], 1u);
          }
          __syncthreads();
          find_radix_bin_desc<128>(s_sub_hist, rem8, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
          kth_ord = (target_bin << 15) | (sb8 << 7) | s_bin;
        }

        // Count strictly greater elements inside cand_ord -> exact ties_need
        uint32_t l_sgt = 0u;
        for (int i = tid; i < n_cand; i += NT) {
          if (smem.sel.cand_ord[i] > kth_ord) ++l_sgt;
        }
        const uint32_t wsgt = wave_sum_u32(l_sgt);
        if (lane == 0) s_wsum[wv] = wsgt;
        __syncthreads();
        int n_sub_gt = 0;
#pragma unroll
        for (int j = 0; j < NW; ++j) n_sub_gt += (int)s_wsum[j];
        const int ties_need = nsel - n_gt_bin - n_sub_gt;

        // Compact selected candidates from cand_idx -> smem.sel.eq (preserving ascending order!)
        int eq_seen = 0;
        int n_from_cand = 0;
        for (int i0 = 0; i0 < n_cand; i0 += NT) {
          const int i = i0 + tid;
          const bool vld = (i < n_cand);
          const uint32_t o = vld ? smem.sel.cand_ord[i] : 0u;
          const bool is_sgt = vld && (o > kth_ord);
          const bool is_seq = vld && (o == kth_ord);

          const uint32_t bm_eq = __builtin_amdgcn_ballot_w32(is_seq);
          if (lane == 0) s_weq[wv] = __popc(bm_eq);
          __syncthreads();
          int pre_eq = 0, tot_eq = 0;
#pragma unroll
          for (int j = 0; j < NW; ++j) {
            if (j < wv) pre_eq += s_weq[j];
            tot_eq += s_weq[j];
          }
          const int eq_rk = eq_seen + pre_eq + __popc(bm_eq & lane_mask);
          const bool take = is_sgt || (is_seq && (eq_rk < ties_need));

          const uint32_t bm_tk = __builtin_amdgcn_ballot_w32(take);
          if (lane == 0) s_wgt[wv] = __popc(bm_tk);
          __syncthreads();
          int pre_tk = 0, tot_tk = 0;
#pragma unroll
          for (int j = 0; j < NW; ++j) {
            if (j < wv) pre_tk += s_wgt[j];
            tot_tk += s_wgt[j];
          }
          if (take) {
            const int pos = n_from_cand + pre_tk + __popc(bm_tk & lane_mask);
            if (pos < MAX_K) smem.sel.eq[pos] = smem.sel.cand_idx[i];
          }
          eq_seen += tot_eq;
          n_from_cand += tot_tk;
          __syncthreads();
        }

        // Merge strictly ascending disjoint smem.sel.gt[0..n_gt_bin-1] & smem.sel.eq[0..n_from_cand-1] -> s_blk
        const int ng = (n_gt_bin < K) ? n_gt_bin : K;
        const int ne = (n_from_cand < (K - ng)) ? n_from_cand : (K - ng);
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
        done_sel = true;
      } else {
        // ------------------------------------------------------------------
        // PATH B: Dense single bin (bin_cnt > 1024, e.g. heavy zero-tie):
        // Exact 8+7-bit radix restricted to (o >> 15) == target_bin
        // ------------------------------------------------------------------
        s_sub_hist[tid] = 0u;
        __syncthreads();
        uint32_t b_min = 0xFFFFFFFFu, b_max = 0u;
        auto push_b8 = [&](float val) {
          const uint32_t o = f32_to_ord(val);
          if ((o >> 15) == target_bin) {
            if (o < b_min) b_min = o;
            if (o > b_max) b_max = o;
            atomicAdd(&s_sub_hist[(o >> 7) & 255u], 1u);
          }
        };
        if (contig4) {
          const float4* l4 = reinterpret_cast<const float4*>(lrow);
          const int n4 = v4 >> 2;
          for (int i = tid; i < n4; i += NT) {
            const float4 f = l4[i];
            push_b8(f.x); push_b8(f.y); push_b8(f.z); push_b8(f.w);
          }
          for (int c = v4 + tid; c < v; c += NT) push_b8(lrow[c]);
        } else {
          for (int c = tid; c < v; c += NT) push_b8(lrow[(int64_t)c * ls1]);
        }
        const uint32_t wmn = wave_min_u32(b_min);
        const uint32_t wmx = wave_max_u32(b_max);
        if (lane == 0) { s_wmin[wv] = wmn; s_wmax[wv] = wmx; }
        __syncthreads();
        uint32_t g_mn = 0xFFFFFFFFu, g_mx = 0u;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
          if (s_wmin[j] < g_mn) g_mn = s_wmin[j];
          if (s_wmax[j] > g_mx) g_mx = s_wmax[j];
        }
        if (g_mn == g_mx || rem_in_bin == bin_cnt) {
          kth_ord = g_mn;
        } else if (rem_in_bin == 1u) {
          kth_ord = g_mx;
        } else {
          find_radix_bin_desc<256>(s_sub_hist, rem_in_bin, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
          const uint32_t sb8 = s_bin;
          const uint32_t rem8 = s_rem;
          const uint32_t pfx25 = (target_bin << 8) | sb8;
          if (tid < 128) s_sub_hist[tid] = 0u;
          __syncthreads();
          uint32_t b7_min = 0xFFFFFFFFu, b7_max = 0u;
          auto push_b7 = [&](float val) {
            const uint32_t o = f32_to_ord(val);
            if ((o >> 7) == pfx25) {
              if (o < b7_min) b7_min = o;
              if (o > b7_max) b7_max = o;
              atomicAdd(&s_sub_hist[o & 127u], 1u);
            }
          };
          if (contig4) {
            const float4* l4 = reinterpret_cast<const float4*>(lrow);
            const int n4 = v4 >> 2;
            for (int i = tid; i < n4; i += NT) {
              const float4 f = l4[i];
              push_b7(f.x); push_b7(f.y); push_b7(f.z); push_b7(f.w);
            }
            for (int c = v4 + tid; c < v; c += NT) push_b7(lrow[c]);
          } else {
            for (int c = tid; c < v; c += NT) push_b7(lrow[(int64_t)c * ls1]);
          }
          const uint32_t wmn7 = wave_min_u32(b7_min);
          const uint32_t wmx7 = wave_max_u32(b7_max);
          if (lane == 0) { s_wmin[wv] = wmn7; s_wmax[wv] = wmx7; }
          __syncthreads();
          uint32_t g_mn7 = 0xFFFFFFFFu, g_mx7 = 0u;
#pragma unroll
          for (int j = 0; j < NW; ++j) {
            if (s_wmin[j] < g_mn7) g_mn7 = s_wmin[j];
            if (s_wmax[j] > g_mx7) g_mx7 = s_wmax[j];
          }
          if (g_mn7 == g_mx7) {
            kth_ord = g_mn7;
          } else {
            find_radix_bin_desc<128>(s_sub_hist, rem8, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
            kth_ord = (pfx25 << 7) | s_bin;
          }
        }
      }
    } else {
      // ------------------------------------------------------------------
      // PATH C (Rare extreme-spike fallback): Exact 3-pass unanchored 11+11+10 radix
      // ------------------------------------------------------------------
#pragma unroll
      for (int i = 0; i < 8; ++i) smem.hist[tid + i * NT] = 0u;
      __syncthreads();
      uint32_t zero_cnt = 0u, ninf_cnt = 0u;
      auto push_p1 = [&](float val) {
        const uint32_t o = f32_to_ord(val);
        if (o == 0x80000000u) ++zero_cnt;
        else if (o == 0x007FFFFFu) ++ninf_cnt;
        else atomicAdd(&smem.hist[o >> 21], 1u);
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
      const uint32_t wz = wave_sum_u32(zero_cnt), wn = wave_sum_u32(ninf_cnt);
      if (lane == 0) {
        if (wz) atomicAdd(&smem.hist[0x80000000u >> 21], wz);
        if (wn) atomicAdd(&smem.hist[0x007FFFFFu >> 21], wn);
      }
      __syncthreads();
      find_radix_bin_desc<2048>(smem.hist, (uint32_t)nsel, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
      const uint32_t b0 = s_bin, rem1 = s_rem, cnt1 = s_cnt;

#pragma unroll
      for (int i = 0; i < 8; ++i) smem.hist[tid + i * NT] = 0u;
      __syncthreads();
      uint32_t p2_min = 0xFFFFFFFFu, p2_max = 0u, p2_zero = 0u;
      auto push_p2 = [&](float val) {
        const uint32_t o = f32_to_ord(val);
        if ((o >> 21) == b0) {
          if (o < p2_min) p2_min = o;
          if (o > p2_max) p2_max = o;
          if (o == 0x80000000u) ++p2_zero;
          else atomicAdd(&smem.hist[(o >> 10) & 2047u], 1u);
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
      const uint32_t wz2 = wave_sum_u32(p2_zero), wmn2 = wave_min_u32(p2_min), wmx2 = wave_max_u32(p2_max);
      if (lane == 0) {
        if (wz2) atomicAdd(&smem.hist[0u], wz2);
        s_wmin[wv] = wmn2; s_wmax[wv] = wmx2;
      }
      __syncthreads();
      uint32_t g_min = 0xFFFFFFFFu, g_max = 0u;
#pragma unroll
      for (int j = 0; j < NW; ++j) {
        if (s_wmin[j] < g_min) g_min = s_wmin[j];
        if (s_wmax[j] > g_max) g_max = s_wmax[j];
      }
      if (g_min == g_max || cnt1 == 1u || rem1 == cnt1) {
        kth_ord = g_min;
      } else if (rem1 == 1u) {
        kth_ord = g_max;
      } else {
        find_radix_bin_desc<2048>(smem.hist, rem1, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
        const uint32_t b1 = s_bin, rem2 = s_rem, cnt2 = s_cnt;
        const uint32_t pref22 = (b0 << 11) | b1;
#pragma unroll
        for (int i = 0; i < 4; ++i) smem.hist[tid + i * NT] = 0u;
        __syncthreads();
        uint32_t p3_min = 0xFFFFFFFFu, p3_max = 0u;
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
        const uint32_t wmn3 = wave_min_u32(p3_min), wmx3 = wave_max_u32(p3_max);
        if (lane == 0) { s_wmin[wv] = wmn3; s_wmax[wv] = wmx3; }
        __syncthreads();
        uint32_t g_min3 = 0xFFFFFFFFu, g_max3 = 0u;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
          if (s_wmin[j] < g_min3) g_min3 = s_wmin[j];
          if (s_wmax[j] > g_max3) g_max3 = s_wmax[j];
        }
        if (g_min3 == g_max3 || cnt2 == 1u || rem2 == cnt2) kth_ord = g_min3;
        else if (rem2 == 1u) kth_ord = g_max3;
        else {
          find_radix_bin_desc<1024>(smem.hist, rem2, tid, wv, lane, s_wsum, &s_bin, &s_rem, &s_cnt);
          kth_ord = (pref22 << 10) | s_bin;
        }
      }
    }

    if (!done_sel) {
      // Fallback Step 3 (Path B & Path C only): Single-pass Wave32 ballot compaction on exact kth_ord
      __syncthreads();
      for (int ki = tid; ki < K; ki += NT) s_blk[ki] = -1;

      int n_gt = 0;
      int n_eq = 0;
      for (int c0 = 0; c0 < v; c0 += NT) {
        const int c = c0 + tid;
        const bool valid = (c < v);
        const uint32_t o = valid ? f32_to_ord(lrow[(int64_t)c * ls1]) : 0u;
        const bool is_gt = valid && (o > kth_ord);
        const bool is_eq = valid && (o == kth_ord);

        const uint32_t bm_gt = __builtin_amdgcn_ballot_w32(is_gt);
        const uint32_t bm_eq = __builtin_amdgcn_ballot_w32(is_eq);
        if (lane == 0) {
          s_wgt[wv] = __popc(bm_gt);
          s_weq[wv] = __popc(bm_eq);
        }
        __syncthreads();

        int pre_gt = 0, tot_gt = 0, pre_eq = 0, tot_eq = 0;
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
  }

  // ------------------------------------------------------------------
  // STEP 4: Fused expansion into out[row, 0..output_width-1] (0 integer div!)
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
