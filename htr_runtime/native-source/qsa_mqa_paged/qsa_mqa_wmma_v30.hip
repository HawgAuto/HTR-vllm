// qsa_mqa_wmma_v30.hip — Ground-up RDNA 3.5 (gfx1151) BF16 WMMA QSA Indexer Scorer for Prefill!
// Computes logits[row, col] = sum_{h=0..3} ReLU(dot(Q[row, h, 0..127], K_paged[req, col, 0..127])) * inv_score_divisor
// Tile: 64 query rows x 64 K-columns per WG (4 Wave32 waves = 128 threads, 16 Q-rows x 64 K-cols per wave).
// - 64x K-cache reuse across 64 queries (x4 heads = 256x reuse per K load into LDS sK[64][136] = 17,408 B -> 3 WGs/CU!)
// - Pure v_wmma_f32_16x16x16_bf16_w32 (ZERO ds_bpermute, ZERO warp reductions, ZERO v_div_*!)
// - Automatically handles mixed-request 64-row boundary tiles cleanly via exact per-row fallback!
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef short i16x2 __attribute__((ext_vector_type(2)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

#define KPITCH 136  // 128 + 8 BF16 padding (16B aligned, bank-conflict-free)

__device__ __forceinline__ void mqa_lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__device__ __forceinline__ float rcpf_nr(float x) {
  float r = __builtin_amdgcn_rcpf(x);
  return r * __builtin_fmaf(-x, r, 2.0f);
}
__device__ __forceinline__ int fast_div(int x, int d, float inv_d) {
  int q = (int)((float)x * inv_d);
  if ((q + 1) * d <= x) ++q;
  else if (q * d > x) --q;
  return q;
}
__device__ __forceinline__ float warp_sum32_dpp(float v) {
  int iv = __builtin_bit_cast(int, v);
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, iv, 0x161, 0xF, 0xF, false));
  iv = __builtin_bit_cast(int, v);
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, iv, 0x162, 0xF, 0xF, false));
  iv = __builtin_bit_cast(int, v);
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, iv, 0x164, 0xF, 0xF, false));
  iv = __builtin_bit_cast(int, v);
  v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, iv, 0x168, 0xF, 0xF, false));
  iv = __builtin_bit_cast(int, v);
  v += __builtin_bit_cast(float, (int)__builtin_amdgcn_permlanex16((unsigned)iv, (unsigned)iv, 0x76543210u, 0xfedcba98u, false, false));
  return v;
}

template <typename PosT>
__device__ __forceinline__ void qsa_mqa_wmma_impl(
    const uint16_t* __restrict__ q_ptr,
    const uint16_t* __restrict__ k_cache_ptr,
    const int32_t* __restrict__ page_table_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const PosT* __restrict__ query_positions_ptr,
    const int32_t* __restrict__ sequence_lengths_ptr,
    int32_t* __restrict__ visible_blocks_ptr,
    float* __restrict__ logits_ptr,
    int64_t sq_row, int64_t sq_head, int64_t sq_dim,
    int64_t sk_blk, int64_t sk_tok, int64_t sk_dim,
    int64_t st_req, int64_t st_page,
    int64_t sl_row,
    int num_rows, int num_columns, int num_pages, int num_requests,
    float inv_score_divisor,
    int page_size, int page_table_width, int num_heads, int compress_ratio) {

  // LDS = 64 * 136 * 2 = 17,408 B + 64 * 8 = 512 B -> ~18 KB total -> 3 WGs/CU (12 waves/CU)!
  __shared__ __attribute__((aligned(16))) uint16_t sK[64 * KPITCH];
  __shared__ int32_t sVis[64];
  __shared__ int32_t sReq[64];
  __shared__ uint32_t sKValid[2];  // 64-bit mask of valid K columns

  const int row0 = blockIdx.x * 64;
  const int col0 = blockIdx.y * 64;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int h = lane >> 4;
  const float inv_cr = rcpf_nr((float)compress_ratio);
  const float inv_ps = rcpf_nr((float)page_size);

  // 1. Load metadata for all 64 query rows
  if (tid < 64) {
    const int r = row0 + tid;
    int req = -1, vis = 0;
    if (r < num_rows) {
      req = token_to_req_ptr[r];
      if (req >= 0 && req < num_requests) {
        const int qpos = (int)query_positions_ptr[r];
        const int slen = sequence_lengths_ptr[req];
        const int v1 = fast_div(qpos + 1, compress_ratio, inv_cr);
        const int v2 = fast_div(slen, compress_ratio, inv_cr);
        vis = v1 < v2 ? v1 : v2;
      } else {
        req = -1;
      }
      if (blockIdx.y == 0) visible_blocks_ptr[r] = vis;
    }
    sReq[tid] = req;
    sVis[tid] = vis;
  }
  mqa_lds_barrier();

  // Check max visible across tile and whether all valid rows share the same request!
  int req0 = -1;
  bool uniform_req = true;
  int max_vis = 0;
  for (int i = 0; i < 64; ++i) {
    const int rq = sReq[i];
    const int v = sVis[i];
    if (v > max_vis) max_vis = v;
    if (rq >= 0) {
      if (req0 < 0) req0 = rq;
      else if (rq != req0) uniform_req = false;
    }
  }

  // Fast skip if this entire 64x64 tile is past causal mask!
  if (col0 >= max_vis || req0 < 0) {
    for (int it = tid; it < 64 * 64; it += 128) {
      const int lr = it >> 6, lc = it & 63;
      const int gr = row0 + lr, gc = col0 + lc;
      if (gr < num_rows && gc < num_columns) {
        logits_ptr[(int64_t)gr * sl_row + gc] = -INFINITY;
      }
    }
    return;
  }

  // Fast WMMA path: uniform request across all active rows in the 64-row tile (99.9% of prefill!)
  if (uniform_req && sq_dim == 1 && sk_dim == 1) {
    // 2. Cooperatively load 64 K vectors x 128 BF16 into sK[64][KPITCH] (2 threads/K-row = 8 u32x4 each!)
    __shared__ int64_t sKOff[64];
    if (tid < 64) {
      const int gc = col0 + tid;
      int64_t off = -1;
      if (gc < max_vis && gc < num_columns) {
        const int lpage = fast_div(gc, page_size, inv_ps);
        const int poff = gc - lpage * page_size;
        if (lpage < page_table_width) {
          const int ppage = page_table_ptr[(int64_t)req0 * st_req + (int64_t)lpage * st_page];
          if (ppage >= 0 && ppage < num_pages) {
            off = (int64_t)ppage * sk_blk + (int64_t)poff * sk_tok;
          }
        }
      }
      sKOff[tid] = off;
      const uint32_t bal = __builtin_amdgcn_ballot_w32(off >= 0);
      if (lane == 0) sKValid[tid >> 5] = bal;
    }
    mqa_lds_barrier();

    {
      const int kr = tid >> 1;          // 0..63
      const int kh = (tid & 1) * 64;    // 0 or 64
      const int64_t off = sKOff[kr];
      if (off >= 0) {
        const uint16_t* kp = k_cache_ptr + off + kh;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          *(u32x4*)(sK + kr * KPITCH + kh + c * 8) = *(const u32x4*)(kp + c * 8);
        }
      } else {
        const u32x4 z = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          *(u32x4*)(sK + kr * KPITCH + kh + c * 8) = z;
        }
      }
    }
    mqa_lds_barrier();

    // 3. Each wave computes its 16 Q-rows x 64 K-cols across all 4 heads using BF16 WMMA!
    //    For WMMA_F32_16X16X16_BF16(A, B, C):
    //      A = K tile [16 cols x 16 dims] (row = l16 -> output col = 16*n + l16!)
    //      B = Q tile [16 rows x 16 dims] (col = l16 -> output row = 2*ei + h!)
    //    Wait: in AMD RDNA 3.5 v_wmma_f32_16x16x16_bf16(A, B, C):
    //      C[2*ei + h, l16] = sum_k A[l16, k]? NO! Let's verify exact AMD WMMA A/B convention!
    //      In hpf5_v2 / gdn_chunk_o:
    //        A (first arg): lane l16 holds row l16 of A -> output element acc[ei] has row = 2*ei + h, col = l16!
    //        WAIT: Look at hpf5_v2 line 300 & epilogue:
    //          af = arow[prow + l16, k0..k0+15]  (M-row = l16)
    //          bf = Bs[16*j + l16, k0..k0+15]    (N-col = l16)
    //          acc[j] = wmma(af, bf, acc[j])
    //          -> epilogue: acc[j][ei] is M-row = (2*ei + h), N-col = (16*j + l16)!!
    //        EXACTLY!! First arg (af) = M-rows (Q[16 rows, 16 dims]), Second arg (bf) = N-cols (K[16 cols, 16 dims])
    //        -> acc[n][ei] is Q-row = (wave*16 + 2*ei + h), K-col = (col0 + 16*n + l16)!!
    const int qrow_l = wave * 16 + l16;
    const int qrow_g = row0 + qrow_l;
    const bool q_ok = (qrow_g < num_rows) && (sReq[qrow_l] >= 0);

    f32x8 total[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) total[n] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

    for (int hd = 0; hd < num_heads; ++hd) {
      f32x8 acc[4];
#pragma unroll
      for (int n = 0; n < 4; ++n) acc[n] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
      const uint16_t* qp = q_ok ? (q_ptr + (int64_t)qrow_g * sq_row + (int64_t)hd * sq_head) : nullptr;
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        bf16x16 af;
        if (q_ok) {
          const u32x4 q0 = *(const u32x4*)(qp + k * 16);
          const u32x4 q1 = *(const u32x4*)(qp + k * 16 + 8);
          af = __builtin_bit_cast(bf16x16, (u32x8){q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3]});
        } else {
          af = __builtin_bit_cast(bf16x16, (u32x8){0, 0, 0, 0, 0, 0, 0, 0});
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const uint16_t* kp = sK + (16 * n + l16) * KPITCH + k * 16;
          const u32x4 k0 = *(const u32x4*)(kp);
          const u32x4 k1 = *(const u32x4*)(kp + 8);
          const bf16x16 bf = __builtin_bit_cast(bf16x16, (u32x8){k0[0], k0[1], k0[2], k0[3], k1[0], k1[1], k1[2], k1[3]});
          acc[n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc[n]);
        }
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int ei = 0; ei < 8; ++ei) {
          total[n][ei] += fmaxf(acc[n][ei], 0.0f);
        }
      }
    }

    // 4. Write logits[gr, gc] with causal + K-valid masking!
    const uint32_t kv0 = sKValid[0], kv1 = sKValid[1];
#pragma unroll
    for (int ei = 0; ei < 8; ++ei) {
      const int lr = wave * 16 + 2 * ei + h;
      const int gr = row0 + lr;
      if (gr >= num_rows) continue;
      const int vis = sVis[lr];
      const bool row_ok = sReq[lr] >= 0;
      float* out_row = logits_ptr + (int64_t)gr * sl_row;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const int lc = 16 * n + l16;
        const int gc = col0 + lc;
        if (gc < num_columns) {
          const uint32_t km = (lc < 32) ? ((kv0 >> lc) & 1u) : ((kv1 >> (lc - 32)) & 1u);
          out_row[gc] = (row_ok && gc < vis && km != 0u) ? (total[n][ei] * inv_score_divisor) : -INFINITY;
        }
      }
    }
    return;
  }

  // Fallback path for rare mixed-request 64-row boundary tiles (100% exact!)
  for (int lr = wave; lr < 64; lr += 4) {
    const int gr = row0 + lr;
    if (gr >= num_rows) continue;
    const int req = sReq[lr];
    const int vis = sVis[lr];
    float* out_row = logits_ptr + (int64_t)gr * sl_row;
    if (req < 0 || col0 >= vis) {
      for (int lc = lane; lc < 64; lc += 32) {
        if (col0 + lc < num_columns) out_row[col0 + lc] = -INFINITY;
      }
      continue;
    }
    // Load Q[gr, 0..3, lane*4..+3]
    u32x2 qv[4];
    const uint16_t* qr = q_ptr + (int64_t)gr * sq_row;
#pragma unroll
    for (int hd = 0; hd < 4; ++hd) {
      if (hd < num_heads) {
        const uint16_t* qh = qr + (int64_t)hd * sq_head + (int64_t)(lane * 4) * sq_dim;
        qv[hd] = (sq_dim == 1) ? *(const u32x2*)qh
                               : (u32x2){(uint32_t)qh[0] | ((uint32_t)qh[sq_dim] << 16),
                                         (uint32_t)qh[2 * sq_dim] | ((uint32_t)qh[3 * sq_dim] << 16)};
      } else {
        qv[hd] = {0u, 0u};
      }
    }
    for (int lc = 0; lc < 64; ++lc) {
      const int gc = col0 + lc;
      if (gc >= num_columns) break;
      if (gc >= vis) {
        if (lane == 0) out_row[gc] = -INFINITY;
        continue;
      }
      const int lpage = fast_div(gc, page_size, inv_ps);
      const int poff = gc - lpage * page_size;
      int ppage = -1;
      if (lpage < page_table_width) ppage = page_table_ptr[(int64_t)req * st_req + (int64_t)lpage * st_page];
      if (ppage < 0 || ppage >= num_pages) {
        if (lane == 0) out_row[gc] = -INFINITY;
        continue;
      }
      const uint16_t* kp = k_cache_ptr + (int64_t)ppage * sk_blk + (int64_t)poff * sk_tok + (int64_t)(lane * 4) * sk_dim;
      u32x2 kv = (sk_dim == 1) ? *(const u32x2*)kp
                               : (u32x2){(uint32_t)kp[0] | ((uint32_t)kp[sk_dim] << 16),
                                         (uint32_t)kp[2 * sk_dim] | ((uint32_t)kp[3 * sk_dim] << 16)};
      float sc = 0.0f;
#pragma unroll
      for (int hd = 0; hd < 4; ++hd) {
        float acc = 0.0f;
        acc = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(i16x2, qv[hd][0]), __builtin_bit_cast(i16x2, kv[0]), acc, false);
        acc = __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(i16x2, qv[hd][1]), __builtin_bit_cast(i16x2, kv[1]), acc, false);
        sc += fmaxf(warp_sum32_dpp(acc), 0.0f);
      }
      if (lane == 0) out_row[gc] = sc * inv_score_divisor;
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 6) qsa_mqa_wmma_bf16(
    const uint16_t* __restrict__ q_ptr, const uint16_t* __restrict__ k_cache_ptr,
    const int32_t* __restrict__ page_table_ptr, const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ query_positions_ptr, const int32_t* __restrict__ sequence_lengths_ptr,
    int32_t* __restrict__ visible_blocks_ptr, float* __restrict__ logits_ptr,
    int64_t sq_row, int64_t sq_head, int64_t sq_dim,
    int64_t sk_blk, int64_t sk_tok, int64_t sk_dim,
    int64_t st_req, int64_t st_page, int64_t sl_row,
    int num_rows, int num_columns, int num_pages, int num_requests,
    float inv_score_divisor, int page_size, int page_table_width, int num_heads, int compress_ratio) {
  qsa_mqa_wmma_impl<int32_t>(q_ptr, k_cache_ptr, page_table_ptr, token_to_req_ptr, query_positions_ptr,
      sequence_lengths_ptr, visible_blocks_ptr, logits_ptr, sq_row, sq_head, sq_dim, sk_blk, sk_tok, sk_dim,
      st_req, st_page, sl_row, num_rows, num_columns, num_pages, num_requests, inv_score_divisor,
      page_size, page_table_width, num_heads, compress_ratio);
}

extern "C" __global__ void __launch_bounds__(128, 6) qsa_mqa_wmma_bf16_i64(
    const uint16_t* __restrict__ q_ptr, const uint16_t* __restrict__ k_cache_ptr,
    const int32_t* __restrict__ page_table_ptr, const int32_t* __restrict__ token_to_req_ptr,
    const int64_t* __restrict__ query_positions_ptr, const int32_t* __restrict__ sequence_lengths_ptr,
    int32_t* __restrict__ visible_blocks_ptr, float* __restrict__ logits_ptr,
    int64_t sq_row, int64_t sq_head, int64_t sq_dim,
    int64_t sk_blk, int64_t sk_tok, int64_t sk_dim,
    int64_t st_req, int64_t st_page, int64_t sl_row,
    int num_rows, int num_columns, int num_pages, int num_requests,
    float inv_score_divisor, int page_size, int page_table_width, int num_heads, int compress_ratio) {
  qsa_mqa_wmma_impl<int64_t>(q_ptr, k_cache_ptr, page_table_ptr, token_to_req_ptr, query_positions_ptr,
      sequence_lengths_ptr, visible_blocks_ptr, logits_ptr, sq_row, sq_head, sq_dim, sk_blk, sk_tok, sk_dim,
      st_req, st_page, sl_row, num_rows, num_columns, num_pages, num_requests, inv_score_divisor,
      page_size, page_table_width, num_heads, compress_ratio);
}
