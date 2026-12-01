// gdn_wy_fused_v30.hip — RDNA 3.5 (gfx1151) 3-WG/CU Zero-Bank-Conflict Wave32 WMMA fusion of FLA GDN Stages 1-4.
// Upgrades over gdn_wy_fused_aot.hip v3 (28,416 B LDS = 2 WGs/CU, 4-way HPITCH=72 bank conflicts, 2-step K/V staging):
//   1. Unified LDS union: s_tile overlaid onto u_main.A during Stage 2, in-place FP32->BF16 conversion via registers,
//      eliminated s_src completely -> Total LDS = 17,408 B <= 21,845 B -> 3 WGs/CU (24 waves/CU, +50% occupancy)!
//   2. Dual-XOR swizzle sw64_d(r, c) = r * 64 + (c ^ (((r & 7) ^ (r >> 3)) << 3)):
//      - 0 bank conflicts on ALL ds_load_b128 (WMMA) AND ds_store_b128 (global load/store staging)!
//      - Packed ds_store_b32 direct global->scale->transpose into s_BT hits 32/32 distinct banks = 0 bank conflicts!
//   3. Direct global load + register scale + transposed ds_store_b32 eliminates s_src copy + 4 barriers in Stage 4!
//   4. lds_barrier() everywhere (no vmcnt(0) stalls on GC_out/W_out/U_out global stores!), exact div_u32_exact (0 div!),
//      Wave32, 0 VGPR/SGPR spills, 0 scratch, 100% drop-in ABI!
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

#define BT 64
#define D 128
#define APITCH 65    // 64 + 1 FP32 padding (bank-conflict-free)

__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__device__ __forceinline__ int div_u32_exact(int num, int den) {
  if (den == 1) return num;
  if (den == 3) return (int)(((uint64_t)(uint32_t)num * 0xAAAAAAABULL) >> 33);
  if (den == 2) return num >> 1;
  if (den == 4) return num >> 2;
  float r = __builtin_amdgcn_rcpf((float)den);
  r = r * __builtin_fmaf(-(float)den, r, 2.0f);
  int q = (int)((float)num * r);
  if ((q + 1) * den <= num) ++q;
  else if (q * den > num) --q;
  return q;
}
__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float((uint32_t)u << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ bf16x16 as_bf16x16(u32x8 v) {
  return __builtin_bit_cast(bf16x16, v);
}
__device__ __forceinline__ int sw64_d(int r, int c) {
  return r * 64 + (c ^ (((r & 7) ^ (r >> 3)) << 3));
}
__device__ __forceinline__ u32x8 load16_sw64(const uint16_t* base, int r, int c) {
  u32x4 a = *(const u32x4*)(base + sw64_d(r, c));
  u32x4 b = *(const u32x4*)(base + sw64_d(r, c + 8));
  return (u32x8){a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
}

// Grid: (H, num_chunks, 1), Block: (256, 1, 1) -> 8 waves, 3 WGs/CU!
extern "C" __global__ void __launch_bounds__(256, 3) gdn_wy_fused_bf16(
    const uint16_t* __restrict__ K_ptr,
    const uint16_t* __restrict__ V_ptr,
    const float* __restrict__ G_ptr,
    const float* __restrict__ BETA_ptr,
    float* __restrict__ GC_out,
    uint16_t* __restrict__ W_out,
    uint16_t* __restrict__ U_out,
    const int32_t* __restrict__ chunk_idx,
    const int32_t* __restrict__ cu_seqlens,
    int64_t sk_t, int64_t sk_h,
    int64_t sv_t, int64_t sv_h,
    int64_t sg_t, int64_t sg_h,
    int64_t sb_t, int64_t sb_h,
    int64_t sgc_t, int64_t sgc_h,
    int64_t sw_t, int64_t sw_h,
    int64_t su_t, int64_t su_h,
    int H, int gqa_ratio) {
  // TOTAL LDS = 16,640 + 768 = 17,408 B <= 21,845 B -> 3 WGs/CU (24 waves/CU)!!
  __shared__ __attribute__((aligned(16))) union {
    float A[BT * APITCH];                    // 16,640 B (Stage 2 output + Stage 3 solve_tril)
    struct {
      uint16_t ab[BT * 64];                  //  8,192 B (Stage 2 K tile; Stage 4 s_Ab sw64_d)
      uint16_t bt[BT * 64];                  //  8,192 B (Stage 4 transposed K/V -> O staging sw64_d)
    } s4;                                    // 16,384 B
  } u_main;
  __shared__ float s_g[BT];                  // 256 B
  __shared__ float s_beta[BT];               // 256 B
  __shared__ float s_scale[BT];              // 256 B

  float* s_A = u_main.A;
  uint16_t* s_ab = u_main.s4.ab;
  uint16_t* s_BT = u_main.s4.bt;

  const int h = blockIdx.x;
  const int hk = div_u32_exact(h, gqa_ratio);
  const int cid = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int lr = lane & 15;
  const int hb = lane >> 4;

  const int seq_id = chunk_idx[cid * 2];
  const int lchunk = chunk_idx[cid * 2 + 1];
  const int bos = cu_seqlens[seq_id];
  const int eos = cu_seqlens[seq_id + 1];
  const int t0 = bos + lchunk * BT;
  const int clen = (eos - t0) < BT ? (eos - t0) : BT;

  const int pair = tid >> 3;        // 0..31
  const int r0_p = pair * 2;        // 0, 2, ..., 62
  const int r1_p = r0_p + 1;        // 1, 3, ..., 63
  const int c8 = tid & 7;           // 0..7
  const int wc = c8 * 8;            // 0, 8, ..., 56

  // ---- STAGE 1: chunk_local_cumsum + load s_beta + Stage 2 dh=0 K load overlapped! ----
  if (tid < 64) {
    float gv = (tid < clen) ? G_ptr[(int64_t)(t0 + tid) * sg_t + (int64_t)h * sg_h] : 0.0f;
    float bv = (tid < clen) ? BETA_ptr[(int64_t)(t0 + tid) * sb_t + (int64_t)h * sb_h] : 0.0f;
    float x = gv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float y = __shfl_up(x, off, 32);
      if (lane >= off) x += y;
    }
    s_g[tid] = x;
    s_beta[tid] = bv;
  }

  // Overlap K[64, 0..63] -> s_ab (sw64_d, 2 u32x4/thread)
  {
    u32x4 k0 = (r0_p < clen) ? *(const u32x4*)(K_ptr + (int64_t)(t0 + r0_p) * sk_t + (int64_t)hk * sk_h + wc) : (u32x4){0,0,0,0};
    u32x4 k1 = (r1_p < clen) ? *(const u32x4*)(K_ptr + (int64_t)(t0 + r1_p) * sk_t + (int64_t)hk * sk_h + wc) : (u32x4){0,0,0,0};
    *(u32x4*)(s_ab + sw64_d(r0_p, wc)) = k0;
    *(u32x4*)(s_ab + sw64_d(r1_p, wc)) = k1;
  }
  lds_barrier();

  if (tid < 64) {
    float gcs = s_g[tid];
    if (tid >= 32) {
      gcs += s_g[31];
      s_g[tid] = gcs;
    }
    s_scale[tid] = (tid < clen) ? (s_beta[tid] * __expf(gcs)) : 0.0f;
    if (tid < clen) {
      GC_out[(int64_t)(t0 + tid) * sgc_t + (int64_t)h * sgc_h] = gcs;
    }
  }

  // ---- STAGE 2: K @ K^T in 2 halves of D=128 ----
  constexpr int tile_m[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
  constexpr int tile_n[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};
  f32x8 kkt0 = {0, 0, 0, 0, 0, 0, 0, 0};
  f32x8 kkt1 = {0, 0, 0, 0, 0, 0, 0, 0};

  // dh = 0 (reads s_ab!)
  {
    const int bm = tile_m[wave], bn = tile_n[wave];
    const int rA = bm * 16 + lr;
    const int rB = bn * 16 + lr;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      kkt0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
          as_bf16x16(load16_sw64(s_ab, rA, k * 16)),
          as_bf16x16(load16_sw64(s_ab, rB, k * 16)), kkt0);
    }
  }
  if (wave < 2) {
    const int bm = tile_m[wave + 8], bn = tile_n[wave + 8];
    const int rA = bm * 16 + lr;
    const int rB = bn * 16 + lr;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      kkt1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
          as_bf16x16(load16_sw64(s_ab, rA, k * 16)),
          as_bf16x16(load16_sw64(s_ab, rB, k * 16)), kkt1);
    }
  }
  // Load K dh=1 directly into s_BT (NO barrier needed before writing s_BT! Saves 8 VGPRs across dh=0 WMMA!)
  {
    u32x4 k1_0 = (r0_p < clen) ? *(const u32x4*)(K_ptr + (int64_t)(t0 + r0_p) * sk_t + (int64_t)hk * sk_h + 64 + wc) : (u32x4){0,0,0,0};
    u32x4 k1_1 = (r1_p < clen) ? *(const u32x4*)(K_ptr + (int64_t)(t0 + r1_p) * sk_t + (int64_t)hk * sk_h + 64 + wc) : (u32x4){0,0,0,0};
    *(u32x4*)(s_BT + sw64_d(r0_p, wc)) = k1_0;
    *(u32x4*)(s_BT + sw64_d(r1_p, wc)) = k1_1;
  }
  lds_barrier();

  // dh = 1 (reads s_BT!)
  {
    const int bm = tile_m[wave], bn = tile_n[wave];
    const int rA = bm * 16 + lr;
    const int rB = bn * 16 + lr;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      kkt0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
          as_bf16x16(load16_sw64(s_BT, rA, k * 16)),
          as_bf16x16(load16_sw64(s_BT, rB, k * 16)), kkt0);
    }
  }
  if (wave < 2) {
    const int bm = tile_m[wave + 8], bn = tile_n[wave + 8];
    const int rA = bm * 16 + lr;
    const int rB = bn * 16 + lr;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      kkt1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
          as_bf16x16(load16_sw64(s_BT, rA, k * 16)),
          as_bf16x16(load16_sw64(s_BT, rB, k * 16)), kkt1);
    }
  }
  // Barrier before overlaying u_main.A on top of u_main.s4.{ab, bt}!
  lds_barrier();

  // Store scaled lower-tri A -> s_A
  {
    const int bm = tile_m[wave], bn = tile_n[wave];
    const int j = bn * 16 + lr;
    const float gj = s_g[j];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int i = bm * 16 + 2 * e + hb;
      s_A[i * APITCH + j] = (i > j && i < clen) ? (kkt0[e] * s_beta[i] * __expf(s_g[i] - gj)) : 0.0f;
    }
  }
  if (wave < 2) {
    const int bm = tile_m[wave + 8], bn = tile_n[wave + 8];
    const int j = bn * 16 + lr;
    const float gj = s_g[j];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int i = bm * 16 + 2 * e + hb;
      s_A[i * APITCH + j] = (i > j && i < clen) ? (kkt1[e] * s_beta[i] * __expf(s_g[i] - gj)) : 0.0f;
    }
  }
  lds_barrier();

  // ---- STAGE 3: Exact In-LDS FP32 solve_tril: A_inv = (I + A)^-1 ----
  if (wave < 4 && lane < 16) {
    const int b0 = wave * 16;
    const int c = lane;
    s_A[(b0 + c) * APITCH + (b0 + c)] = 1.0f;
    for (int r = 1; r < 16; ++r) {
      if (c < r) {
        float sum = -s_A[(b0 + r) * APITCH + (b0 + c)];
        for (int k = c + 1; k < r; ++k) {
          sum = __builtin_fmaf(-s_A[(b0 + r) * APITCH + (b0 + k)], s_A[(b0 + k) * APITCH + (b0 + c)], sum);
        }
        s_A[(b0 + r) * APITCH + (b0 + c)] = sum;
      } else if (c > r) {
        s_A[(b0 + r) * APITCH + (b0 + c)] = 0.0f;
      }
    }
    if (c > 0) s_A[b0 * APITCH + (b0 + c)] = 0.0f;
  }
  lds_barrier();

  auto mm16_half = [&](int dst_m, int dst_n, int a_m, int a_n, int b_m, int b_n, float scale, int part) {
    const int c = lr;
    const int r0 = part * 8 + hb;
    float out[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = r0 + 2 * e;
      float s = 0.0f;
#pragma unroll 4
      for (int k = 0; k < 16; ++k) {
        s = __builtin_fmaf(s_A[(a_m * 16 + r) * APITCH + (a_n * 16 + k)],
                           s_A[(b_m * 16 + k) * APITCH + (b_n * 16 + c)], s);
      }
      out[e] = s * scale;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      s_A[(dst_m * 16 + r0 + 2 * e) * APITCH + (dst_n * 16 + c)] = out[e];
    }
  };
  auto mm16_2_half = [&](int dst_m, int dst_n, int a1_m, int a1_n, int b1_m, int b1_n,
                         int a2_m, int a2_n, int b2_m, int b2_n, float scale, int part) {
    const int c = lr;
    const int r0 = part * 8 + hb;
    float out[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int r = r0 + 2 * e;
      float s = 0.0f;
#pragma unroll 4
      for (int k = 0; k < 16; ++k) {
        s = __builtin_fmaf(s_A[(a1_m * 16 + r) * APITCH + (a1_n * 16 + k)],
                           s_A[(b1_m * 16 + k) * APITCH + (b1_n * 16 + c)], s);
        s = __builtin_fmaf(s_A[(a2_m * 16 + r) * APITCH + (a2_n * 16 + k)],
                           s_A[(b2_m * 16 + k) * APITCH + (b2_n * 16 + c)], s);
      }
      out[e] = s * scale;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      s_A[(dst_m * 16 + r0 + 2 * e) * APITCH + (dst_n * 16 + c)] = out[e];
    }
  };

  if (wave < 2) mm16_half(0, 1, 1, 1, 1, 0, -1.0f, wave);
  else if (wave < 4) mm16_half(0, 2, 3, 3, 3, 2, -1.0f, wave - 2);
  lds_barrier();

  if (wave < 2) mm16_half(1, 0, 0, 1, 0, 0, 1.0f, wave);
  else if (wave < 4) mm16_half(3, 2, 0, 2, 2, 2, 1.0f, wave - 2);
  lds_barrier();

  {
    const int grp = wave >> 1;
    const int part = wave & 1;
    if (grp == 0) mm16_half(0, 2, 2, 2, 2, 0, -1.0f, part);
    else if (grp == 1) mm16_half(0, 3, 2, 2, 2, 1, -1.0f, part);
    else if (grp == 2) mm16_2_half(1, 2, 3, 2, 2, 0, 3, 3, 3, 0, -1.0f, part);
    else mm16_2_half(1, 3, 3, 2, 2, 1, 3, 3, 3, 1, -1.0f, part);
  }
  lds_barrier();

  {
    const int grp = wave >> 1;
    const int part = wave & 1;
    if (grp == 0) mm16_2_half(2, 0, 0, 2, 0, 0, 0, 3, 1, 0, 1.0f, part);
    else if (grp == 1) mm16_half(2, 1, 0, 3, 1, 1, 1.0f, part);
    else if (grp == 2) mm16_2_half(3, 0, 1, 2, 0, 0, 1, 3, 1, 0, 1.0f, part);
    else mm16_half(3, 1, 1, 3, 1, 1, 1.0f, part);
  }
  lds_barrier();

  // In-place convert s_A (FP32, 16.6 KB) -> s_ab (BF16 sw64_d, 8 KB) via 8 VGPRs!
  u32x4 ab0, ab1;
  {
    uint16_t* p0 = (uint16_t*)&ab0;
    uint16_t* p1 = (uint16_t*)&ab1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int cc = wc + j;
      p0[j] = f32_to_bf16_rne((cc <= r0_p) ? s_A[r0_p * APITCH + cc] : 0.0f);
      p1[j] = f32_to_bf16_rne((cc <= r1_p) ? s_A[r1_p * APITCH + cc] : 0.0f);
    }
  }
  lds_barrier();
  *(u32x4*)(s_ab + sw64_d(r0_p, wc)) = ab0;
  *(u32x4*)(s_ab + sw64_d(r1_p, wc)) = ab1;
  // s_ab ready after next barrier (overlapped with Stage 4 dh=0 K global load!)

  // ---- STAGE 4: W = s_ab @ (K * s_scale), U = s_ab @ (V * s_beta) ----
  // Single pass loop (pass=0: W from K; pass=1: U from V) + #pragma unroll 1 on dh -> 4x smaller code, high I-cache hit, 0 scratch!
  const int bn = wave & 3;
  const int col = bn * 16 + lr;
  const int bm0 = wave >> 2;
  const int bm1 = bm0 + 2;
  const int rA0 = bm0 * 16 + lr;
  const int rA1 = bm1 * 16 + lr;

#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const uint16_t* src_ptr = (pass == 0) ? K_ptr : V_ptr;
    const int64_t ss_t = (pass == 0) ? sk_t : sv_t;
    const int64_t ss_h = (pass == 0) ? sk_h : sv_h;
    const int h_src = (pass == 0) ? hk : h;
    uint16_t* dst_ptr = (pass == 0) ? W_out : U_out;
    const int64_t sd_t = (pass == 0) ? sw_t : su_t;
    const int64_t sd_h = (pass == 0) ? sw_h : su_h;
    const float* row_sc = (pass == 0) ? s_scale : s_beta;
    const float sc0 = row_sc[r0_p];
    const float sc1 = row_sc[r1_p];
#pragma unroll 1
    for (int dh = 0; dh < 2; ++dh) {
      // Direct coalesced global load + register scale + 0-bank-conflict packed ds_store_b32 transpose -> s_BT!
      u32x4 v0 = (r0_p < clen)
          ? *(const u32x4*)(src_ptr + (int64_t)(t0 + r0_p) * ss_t + (int64_t)h_src * ss_h + dh * 64 + wc)
          : (u32x4){0, 0, 0, 0};
      u32x4 v1 = (r1_p < clen)
          ? *(const u32x4*)(src_ptr + (int64_t)(t0 + r1_p) * ss_t + (int64_t)h_src * ss_h + dh * 64 + wc)
          : (u32x4){0, 0, 0, 0};
      const uint16_t* p0 = (const uint16_t*)&v0;
      const uint16_t* p1 = (const uint16_t*)&v1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint16_t b0 = f32_to_bf16_rne(bf16_to_f32(p0[j]) * sc0);
        uint16_t b1 = f32_to_bf16_rne(bf16_to_f32(p1[j]) * sc1);
        *(uint32_t*)(s_BT + sw64_d(wc + j, r0_p)) = (uint32_t)b0 | ((uint32_t)b1 << 16);
      }
      lds_barrier();

      f32x8 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
      f32x8 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        bf16x16 bfk = as_bf16x16(load16_sw64(s_BT, col, k * 16));
        if (k <= bm0) {
          acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_ab, rA0, k * 16)), bfk, acc0);
        }
        if (k <= bm1) {
          acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_ab, rA1, k * 16)), bfk, acc1);
        }
      }
      lds_barrier();

      // Reuse dead s_BT for coalesced output staging (sw64_d -> 0 bank conflicts!)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        s_BT[sw64_d(bm0 * 16 + 2 * e + hb, col)] = f32_to_bf16_rne(acc0[e]);
        s_BT[sw64_d(bm1 * 16 + 2 * e + hb, col)] = f32_to_bf16_rne(acc1[e]);
      }
      lds_barrier();

      // 100% coalesced u32x4 global stores!
      if (r0_p < clen) {
        *(u32x4*)(dst_ptr + (int64_t)(t0 + r0_p) * sd_t + (int64_t)h * sd_h + dh * 64 + wc) =
            *(const u32x4*)(s_BT + sw64_d(r0_p, wc));
      }
      if (r1_p < clen) {
        *(u32x4*)(dst_ptr + (int64_t)(t0 + r1_p) * sd_t + (int64_t)h * sd_h + dh * 64 + wc) =
            *(const u32x4*)(s_BT + sw64_d(r1_p, wc));
      }
      if (dh == 0 || pass == 0) lds_barrier();
    }
  }
}
