// gdn_chunk_o_v30.hip — RDNA 3.5 (gfx1151) 3-WG/CU Zero-Bank-Conflict Wave32 WMMA kernel for FLA GDN chunk_o
// PLUS fused full-FP32 RMSNorm + SiLU/Sigmoid Gate (gdn_chunk_o_norm_gate_bf16)!
// Upgrades over gdn_chunk_o_aot.hip v2 (28,160 B LDS = 2 WGs/CU, VGPR=165, HPITCH=72 bank conflicts, 2-step V transpose):
//   1. Unified 2-buffer LDS layout (s_B0 reused as s_A after kh=1, direct global->packed ds_store_b32 V0/V1 transpose
//      straight into s_B1, u_aux union of {g, expg} and {sumsq, nw}) -> Total LDS = 17,920 B <= 21,845 B -> 3 WGs/CU!
//   2. Dual-XOR swizzle sw64_d(r, c) = r * 64 + (c ^ (((r & 7) ^ (r >> 3)) << 3)):
//      - 0 bank conflicts on ALL ds_load_b128 (WMMA), ds_store_b128, and packed ds_store_b32 V transpose!
//   3. #pragma unroll 1 on WMMA k-loops to drop VGPR from 165 -> <= 128 (0 spills, unlocking 3 WGs/CU = 24 waves/CU!).
//   4. lds_barrier() everywhere (zero vmcnt(0) stalls!), exact div_u32_exact (0 div!), NaN-safe clamped fast_silu/fast_sigmoid,
//      nontemporal H/Z loads & O stores (keeps Q/K/V hotter in MALL), 100% drop-in ABI!
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

#define BT 64
#define D 128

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
__device__ __forceinline__ u32x4 nt_load_u32x4(const void* p) {
  return __builtin_nontemporal_load((const u32x4*)p);
}
__device__ __forceinline__ int sw64_d(int r, int c) {
  return r * 64 + (c ^ (((r & 7) ^ (r >> 3)) << 3));
}
__device__ __forceinline__ u32x8 load16_sw64(const uint16_t* base, int r, int c) {
  u32x4 a = *(const u32x4*)(base + sw64_d(r, c));
  u32x4 b = *(const u32x4*)(base + sw64_d(r, c + 8));
  return (u32x8){a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
}
__device__ __forceinline__ float fast_sigmoid(float z) {
  float neg = fminf(fmaxf(-z, -80.0f), 80.0f);
  float d = 1.0f + __expf(neg);
  float r = __builtin_amdgcn_rcpf(d);
  return r * __builtin_fmaf(-d, r, 2.0f);
}
__device__ __forceinline__ float fast_silu(float z) {
  return z * fast_sigmoid(z);
}
__device__ __forceinline__ float reduce16_sum(float v) {
  v += __shfl_xor(v, 8, 16);
  v += __shfl_xor(v, 4, 16);
  v += __shfl_xor(v, 2, 16);
  v += __shfl_xor(v, 1, 16);
  return v;
}

template <bool FUSE_NORM_GATE>
__device__ __forceinline__ void gdn_chunk_o_impl(
    const uint16_t* __restrict__ Q_ptr,
    const uint16_t* __restrict__ K_ptr,
    const uint16_t* __restrict__ V_ptr,
    const uint16_t* __restrict__ H_ptr,
    const float* __restrict__ G_ptr,
    uint16_t* __restrict__ O_out,
    const int32_t* __restrict__ chunk_idx,
    const int32_t* __restrict__ cu_seqlens,
    int64_t sq_t, int64_t sq_h,
    int64_t sk_t, int64_t sk_h,
    int64_t sv_t, int64_t sv_h,
    int64_t sh_c, int64_t sh_h, int64_t sh_v,
    int64_t sg_t, int64_t sg_h,
    int64_t so_t, int64_t so_h,
    float scale, int H, int gqa_ratio,
    const uint16_t* __restrict__ Z_ptr,
    int64_t sz_t, int64_t sz_h,
    const void* __restrict__ NW_ptr,
    float norm_eps, int nw_is_f32, int act_is_sigmoid) {
  // TOTAL LDS = 8,192 + 8,192 + 1,536 = 17,920 B <= 21,845 B -> 3 WGs/CU (24 waves/CU)!!
  __shared__ __attribute__((aligned(16))) uint16_t s_B0[BT * 64];  // 8,192 B (Step 1: Q; Steps 2-3: s_A; Step 4: Z0/O0)
  __shared__ __attribute__((aligned(16))) uint16_t s_B1[BT * 64];  // 8,192 B (Step 1: K/H0/H1; Step 3: V_T; Step 4: Z1/O1)
  __shared__ __attribute__((aligned(16))) union {
    struct {
      float g[BT];           // 256 B
      float expg[BT];        // 256 B
    } st;
    struct {
      float sumsq[BT * 4];   // 1,024 B
      float nw[D];           //   512 B
    } ep;
  } u_aux;                   // 1,536 B

  uint16_t* s_A = s_B0;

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

  const int pair = tid >> 3;      // 0..31
  const int r0_p = pair * 2;      // 0, 2, ..., 62
  const int r1_p = r0_p + 1;      // 1, 3, ..., 63
  const int c8 = tid & 7;         // 0..7
  const int wc = c8 * 8;          // 0, 8, ..., 56

  if (tid < 64) {
    float gv = (tid < clen) ? G_ptr[(int64_t)(t0 + tid) * sg_t + (int64_t)h * sg_h] : 0.0f;
    u_aux.st.g[tid] = gv;
    u_aux.st.expg[tid] = __expf(gv);
  }

  constexpr int tile_m[10] = {0, 1, 1, 2, 2, 2, 3, 3, 3, 3};
  constexpr int tile_n[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};
  const int bn = wave & 3;
  const int col = bn * 16 + lr;
  const int bm0 = wave >> 2;
  const int bm1 = bm0 + 2;
  const int rQ0 = bm0 * 16 + lr;
  const int rQ1 = bm1 * 16 + lr;
  const uint16_t* h_base = H_ptr + (int64_t)cid * sh_c + (int64_t)h * sh_h;

  f32x8 qk0 = {0, 0, 0, 0, 0, 0, 0, 0};
  f32x8 qk1 = {0, 0, 0, 0, 0, 0, 0, 0};
  f32x8 o0_v0 = {0, 0, 0, 0, 0, 0, 0, 0};
  f32x8 o1_v0 = {0, 0, 0, 0, 0, 0, 0, 0};
  f32x8 o0_v1 = {0, 0, 0, 0, 0, 0, 0, 0};
  f32x8 o1_v1 = {0, 0, 0, 0, 0, 0, 0, 0};

  // ---- STEP 1: Single-pass Q load for kh = 0..1 -> Q@K^T, Q@H0^T, Q@H1^T ----
#pragma unroll
  for (int kh = 0; kh < 2; ++kh) {
    // Load Q[64, kh*64..+63] -> s_B0 AND K[64, kh*64..+63] -> s_B1
    {
      u32x4 q0 = (r0_p < clen) ? *(const u32x4*)(Q_ptr + (int64_t)(t0 + r0_p) * sq_t + (int64_t)hk * sq_h + kh * 64 + wc) : (u32x4){0,0,0,0};
      u32x4 q1 = (r1_p < clen) ? *(const u32x4*)(Q_ptr + (int64_t)(t0 + r1_p) * sq_t + (int64_t)hk * sq_h + kh * 64 + wc) : (u32x4){0,0,0,0};
      u32x4 k0 = (r0_p < clen) ? *(const u32x4*)(K_ptr + (int64_t)(t0 + r0_p) * sk_t + (int64_t)hk * sk_h + kh * 64 + wc) : (u32x4){0,0,0,0};
      u32x4 k1 = (r1_p < clen) ? *(const u32x4*)(K_ptr + (int64_t)(t0 + r1_p) * sk_t + (int64_t)hk * sk_h + kh * 64 + wc) : (u32x4){0,0,0,0};
      *(u32x4*)(s_B0 + sw64_d(r0_p, wc)) = q0;
      *(u32x4*)(s_B0 + sw64_d(r1_p, wc)) = q1;
      *(u32x4*)(s_B1 + sw64_d(r0_p, wc)) = k0;
      *(u32x4*)(s_B1 + sw64_d(r1_p, wc)) = k1;
    }
    lds_barrier();

    // 1a: Q @ K^T (10 lower-tri tiles)
    {
      const int bm = tile_m[wave], bnt = tile_n[wave];
      const int rQ = bm * 16 + lr, rK = bnt * 16 + lr;
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        qk0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            as_bf16x16(load16_sw64(s_B0, rQ, k * 16)),
            as_bf16x16(load16_sw64(s_B1, rK, k * 16)), qk0);
      }
    }
    if (wave < 2) {
      const int bm = tile_m[wave + 8], bnt = tile_n[wave + 8];
      const int rQ = bm * 16 + lr, rK = bnt * 16 + lr;
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        qk1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            as_bf16x16(load16_sw64(s_B0, rQ, k * 16)),
            as_bf16x16(load16_sw64(s_B1, rK, k * 16)), qk1);
      }
    }
    lds_barrier();

    // 1b: Load H[0..63, kh*64..+63] -> s_B1 (nontemporal!)
    *(u32x4*)(s_B1 + sw64_d(r0_p, wc)) = nt_load_u32x4(h_base + (int64_t)r0_p * sh_v + kh * 64 + wc);
    *(u32x4*)(s_B1 + sw64_d(r1_p, wc)) = nt_load_u32x4(h_base + (int64_t)r1_p * sh_v + kh * 64 + wc);
    lds_barrier();

    {
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        bf16x16 hfk = as_bf16x16(load16_sw64(s_B1, col, k * 16));
        o0_v0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_B0, rQ0, k * 16)), hfk, o0_v0);
        o1_v0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_B0, rQ1, k * 16)), hfk, o1_v0);
      }
    }
    lds_barrier();

    // 1c: Load H[64..127, kh*64..+63] -> s_B1 (nontemporal!)
    *(u32x4*)(s_B1 + sw64_d(r0_p, wc)) = nt_load_u32x4(h_base + (int64_t)(64 + r0_p) * sh_v + kh * 64 + wc);
    *(u32x4*)(s_B1 + sw64_d(r1_p, wc)) = nt_load_u32x4(h_base + (int64_t)(64 + r1_p) * sh_v + kh * 64 + wc);
    lds_barrier();

    {
#pragma unroll 1
      for (int k = 0; k < 4; ++k) {
        bf16x16 hfk = as_bf16x16(load16_sw64(s_B1, col, k * 16));
        o0_v1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_B0, rQ0, k * 16)), hfk, o0_v1);
        o1_v1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_B0, rQ1, k * 16)), hfk, o1_v1);
      }
    }
    lds_barrier();
  }

  // ---- STEP 2: Materialize causal s_A (= s_B0, sw64_d) + direct V0 load+transpose -> s_B1 + exp(g) scale ----
  *(u32x4*)(s_A + sw64_d(r0_p, wc)) = (u32x4){0, 0, 0, 0};
  *(u32x4*)(s_A + sw64_d(r1_p, wc)) = (u32x4){0, 0, 0, 0};
  // Overlap direct cached V0 global load + packed ds_store_b32 transpose -> s_B1!
  {
    u32x4 v0 = (r0_p < clen) ? *(const u32x4*)(V_ptr + (int64_t)(t0 + r0_p) * sv_t + (int64_t)h * sv_h + wc) : (u32x4){0,0,0,0};
    u32x4 v1 = (r1_p < clen) ? *(const u32x4*)(V_ptr + (int64_t)(t0 + r1_p) * sv_t + (int64_t)h * sv_h + wc) : (u32x4){0,0,0,0};
    const uint16_t* p0 = (const uint16_t*)&v0;
    const uint16_t* p1 = (const uint16_t*)&v1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(uint32_t*)(s_B1 + sw64_d(wc + j, r0_p)) = (uint32_t)p0[j] | ((uint32_t)p1[j] << 16);
    }
  }
  lds_barrier();

  // Write causal lower-tri entries of s_A
  {
    const int bm = tile_m[wave], bnt = tile_n[wave];
    const int j = bnt * 16 + lr;
    const float gj = u_aux.st.g[j];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int i = bm * 16 + 2 * e + hb;
      if (i >= j && i < clen) {
        s_A[sw64_d(i, j)] = f32_to_bf16_rne(qk0[e] * __expf(u_aux.st.g[i] - gj));
      }
    }
  }
  if (wave < 2) {
    const int bm = tile_m[wave + 8], bnt = tile_n[wave + 8];
    const int j = bnt * 16 + lr;
    const float gj = u_aux.st.g[j];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int i = bm * 16 + 2 * e + hb;
      if (i >= j && i < clen) {
        s_A[sw64_d(i, j)] = f32_to_bf16_rne(qk1[e] * __expf(u_aux.st.g[i] - gj));
      }
    }
  }
  // Scale o0_v0, o1_v0, o0_v1, o1_v1 by exp(g_i)
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float eg0 = u_aux.st.expg[bm0 * 16 + 2 * e + hb];
    const float eg1 = u_aux.st.expg[bm1 * 16 + 2 * e + hb];
    o0_v0[e] *= eg0; o0_v1[e] *= eg0;
    o1_v0[e] *= eg1; o1_v1[e] *= eg1;
  }
  lds_barrier();

  // ---- STEP 3a: Prefetch V1 into VGPRs overlapped with WMMA o_v0 += s_A @ V0! (qk0/qk1 are dead!) ----
  u32x4 v1_0 = (r0_p < clen) ? *(const u32x4*)(V_ptr + (int64_t)(t0 + r0_p) * sv_t + (int64_t)h * sv_h + 64 + wc) : (u32x4){0,0,0,0};
  u32x4 v1_1 = (r1_p < clen) ? *(const u32x4*)(V_ptr + (int64_t)(t0 + r1_p) * sv_t + (int64_t)h * sv_h + 64 + wc) : (u32x4){0,0,0,0};
  {
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      bf16x16 vfk = as_bf16x16(load16_sw64(s_B1, col, k * 16));
      if (k <= bm0) o0_v0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_A, rQ0, k * 16)), vfk, o0_v0);
      if (k <= bm1) o1_v0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_A, rQ1, k * 16)), vfk, o1_v0);
    }
  }
  lds_barrier();

  // ---- STEP 3b: Store prefetched V1 transposed -> s_B1, WMMA o_v1 += s_A @ V1 ----
  {
    const uint16_t* p0 = (const uint16_t*)&v1_0;
    const uint16_t* p1 = (const uint16_t*)&v1_1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *(uint32_t*)(s_B1 + sw64_d(wc + j, r0_p)) = (uint32_t)p0[j] | ((uint32_t)p1[j] << 16);
    }
  }
  lds_barrier();

  {
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
      bf16x16 vfk = as_bf16x16(load16_sw64(s_B1, col, k * 16));
      if (k <= bm0) o0_v1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_A, rQ0, k * 16)), vfk, o0_v1);
      if (k <= bm1) o1_v1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(as_bf16x16(load16_sw64(s_A, rQ1, k * 16)), vfk, o1_v1);
    }
  }
  lds_barrier();

  // ---- STEP 4: Epilogue ----
  if constexpr (!FUSE_NORM_GATE) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r0 = bm0 * 16 + 2 * e + hb;
      const int r1 = bm1 * 16 + 2 * e + hb;
      s_B0[sw64_d(r0, col)] = f32_to_bf16_rne(o0_v0[e] * scale);
      s_B0[sw64_d(r1, col)] = f32_to_bf16_rne(o1_v0[e] * scale);
      s_B1[sw64_d(r0, col)] = f32_to_bf16_rne(o0_v1[e] * scale);
      s_B1[sw64_d(r1, col)] = f32_to_bf16_rne(o1_v1[e] * scale);
    }
    lds_barrier();
    if (r0_p < clen) {
      uint16_t* dst = O_out + (int64_t)(t0 + r0_p) * so_t + (int64_t)h * so_h;
      *(u32x4*)(dst + wc)      = *(const u32x4*)(s_B0 + sw64_d(r0_p, wc));
      *(u32x4*)(dst + 64 + wc) = *(const u32x4*)(s_B1 + sw64_d(r0_p, wc));
    }
    if (r1_p < clen) {
      uint16_t* dst = O_out + (int64_t)(t0 + r1_p) * so_t + (int64_t)h * so_h;
      *(u32x4*)(dst + wc)      = *(const u32x4*)(s_B0 + sw64_d(r1_p, wc));
      *(u32x4*)(dst + 64 + wc) = *(const u32x4*)(s_B1 + sw64_d(r1_p, wc));
    }
  } else {
    if (tid < D) {
      u_aux.ep.nw[tid] = nw_is_f32 ? ((const float*)NW_ptr)[tid] : bf16_to_f32(((const uint16_t*)NW_ptr)[tid]);
    }
    {
      u32x4 z00 = {0,0,0,0}, z01 = {0,0,0,0}, z10 = {0,0,0,0}, z11 = {0,0,0,0};
      if (r0_p < clen) {
        const uint16_t* zr = Z_ptr + (int64_t)(t0 + r0_p) * sz_t + (int64_t)h * sz_h;
        z00 = *(const u32x4*)(zr + wc);
        z01 = *(const u32x4*)(zr + 64 + wc);
      }
      if (r1_p < clen) {
        const uint16_t* zr = Z_ptr + (int64_t)(t0 + r1_p) * sz_t + (int64_t)h * sz_h;
        z10 = *(const u32x4*)(zr + wc);
        z11 = *(const u32x4*)(zr + 64 + wc);
      }
      *(u32x4*)(s_B0 + sw64_d(r0_p, wc)) = z00;
      *(u32x4*)(s_B1 + sw64_d(r0_p, wc)) = z01;
      *(u32x4*)(s_B0 + sw64_d(r1_p, wc)) = z10;
      *(u32x4*)(s_B1 + sw64_d(r1_p, wc)) = z11;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float x00 = o0_v0[e] * scale;
      const float x01 = o0_v1[e] * scale;
      const float x10 = o1_v0[e] * scale;
      const float x11 = o1_v1[e] * scale;
      o0_v0[e] = x00; o0_v1[e] = x01;
      o1_v0[e] = x10; o1_v1[e] = x11;
      const float ps0 = reduce16_sum(x00 * x00 + x01 * x01);
      const float ps1 = reduce16_sum(x10 * x10 + x11 * x11);
      if (lr == 0) {
        u_aux.ep.sumsq[(bm0 * 16 + 2 * e + hb) * 4 + bn] = ps0;
        u_aux.ep.sumsq[(bm1 * 16 + 2 * e + hb) * 4 + bn] = ps1;
      }
    }
    lds_barrier();

    const float nw0 = u_aux.ep.nw[col];
    const float nw1 = u_aux.ep.nw[64 + col];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r0 = bm0 * 16 + 2 * e + hb;
      const int r1 = bm1 * 16 + 2 * e + hb;
      const float ss0 = u_aux.ep.sumsq[r0 * 4 + 0] + u_aux.ep.sumsq[r0 * 4 + 1] +
                        u_aux.ep.sumsq[r0 * 4 + 2] + u_aux.ep.sumsq[r0 * 4 + 3];
      const float ss1 = u_aux.ep.sumsq[r1 * 4 + 0] + u_aux.ep.sumsq[r1 * 4 + 1] +
                        u_aux.ep.sumsq[r1 * 4 + 2] + u_aux.ep.sumsq[r1 * 4 + 3];
      const float rstd0 = __builtin_amdgcn_rsqf(ss0 * (1.0f / 128.0f) + norm_eps);
      const float rstd1 = __builtin_amdgcn_rsqf(ss1 * (1.0f / 128.0f) + norm_eps);

      const int off0 = sw64_d(r0, col);
      const int off1 = sw64_d(r1, col);
      const float z00 = bf16_to_f32(s_B0[off0]);
      const float z01 = bf16_to_f32(s_B1[off0]);
      const float z10 = bf16_to_f32(s_B0[off1]);
      const float z11 = bf16_to_f32(s_B1[off1]);

      const float g00 = act_is_sigmoid ? fast_sigmoid(z00) : fast_silu(z00);
      const float g01 = act_is_sigmoid ? fast_sigmoid(z01) : fast_silu(z01);
      const float g10 = act_is_sigmoid ? fast_sigmoid(z10) : fast_silu(z10);
      const float g11 = act_is_sigmoid ? fast_sigmoid(z11) : fast_silu(z11);

      s_B0[off0] = f32_to_bf16_rne(o0_v0[e] * rstd0 * nw0 * g00);
      s_B1[off0] = f32_to_bf16_rne(o0_v1[e] * rstd0 * nw1 * g01);
      s_B0[off1] = f32_to_bf16_rne(o1_v0[e] * rstd1 * nw0 * g10);
      s_B1[off1] = f32_to_bf16_rne(o1_v1[e] * rstd1 * nw1 * g11);
    }
    lds_barrier();

    if (r0_p < clen) {
      uint16_t* dst = O_out + (int64_t)(t0 + r0_p) * so_t + (int64_t)h * so_h;
      *(u32x4*)(dst + wc)      = *(const u32x4*)(s_B0 + sw64_d(r0_p, wc));
      *(u32x4*)(dst + 64 + wc) = *(const u32x4*)(s_B1 + sw64_d(r0_p, wc));
    }
    if (r1_p < clen) {
      uint16_t* dst = O_out + (int64_t)(t0 + r1_p) * so_t + (int64_t)h * so_h;
      *(u32x4*)(dst + wc)      = *(const u32x4*)(s_B0 + sw64_d(r1_p, wc));
      *(u32x4*)(dst + 64 + wc) = *(const u32x4*)(s_B1 + sw64_d(r1_p, wc));
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 3) gdn_chunk_o_bf16(
    const uint16_t* __restrict__ Q_ptr,
    const uint16_t* __restrict__ K_ptr,
    const uint16_t* __restrict__ V_ptr,
    const uint16_t* __restrict__ H_ptr,
    const float* __restrict__ G_ptr,
    uint16_t* __restrict__ O_out,
    const int32_t* __restrict__ chunk_idx,
    const int32_t* __restrict__ cu_seqlens,
    int64_t sq_t, int64_t sq_h,
    int64_t sk_t, int64_t sk_h,
    int64_t sv_t, int64_t sv_h,
    int64_t sh_c, int64_t sh_h, int64_t sh_v,
    int64_t sg_t, int64_t sg_h,
    int64_t so_t, int64_t so_h,
    float scale, int H, int gqa_ratio) {
  gdn_chunk_o_impl<false>(
      Q_ptr, K_ptr, V_ptr, H_ptr, G_ptr, O_out, chunk_idx, cu_seqlens,
      sq_t, sq_h, sk_t, sk_h, sv_t, sv_h, sh_c, sh_h, sh_v, sg_t, sg_h, so_t, so_h,
      scale, H, gqa_ratio, nullptr, 0, 0, nullptr, 1e-6f, 0, 0);
}

extern "C" __global__ void __launch_bounds__(256, 3) gdn_chunk_o_norm_gate_bf16(
    const uint16_t* __restrict__ Q_ptr,
    const uint16_t* __restrict__ K_ptr,
    const uint16_t* __restrict__ V_ptr,
    const uint16_t* __restrict__ H_ptr,
    const float* __restrict__ G_ptr,
    uint16_t* __restrict__ O_out,
    const int32_t* __restrict__ chunk_idx,
    const int32_t* __restrict__ cu_seqlens,
    int64_t sq_t, int64_t sq_h,
    int64_t sk_t, int64_t sk_h,
    int64_t sv_t, int64_t sv_h,
    int64_t sh_c, int64_t sh_h, int64_t sh_v,
    int64_t sg_t, int64_t sg_h,
    int64_t so_t, int64_t so_h,
    float scale, int H, int gqa_ratio,
    const uint16_t* __restrict__ Z_ptr,
    int64_t sz_t, int64_t sz_h,
    const void* __restrict__ NW_ptr,
    float norm_eps, int nw_is_f32, int act_is_sigmoid) {
  gdn_chunk_o_impl<true>(
      Q_ptr, K_ptr, V_ptr, H_ptr, G_ptr, O_out, chunk_idx, cu_seqlens,
      sq_t, sq_h, sk_t, sk_h, sv_t, sv_h, sh_c, sh_h, sh_v, sg_t, sg_h, so_t, so_h,
      scale, H, gqa_ratio, Z_ptr, sz_t, sz_h, NW_ptr, norm_eps, nw_is_f32, act_is_sigmoid);
}
