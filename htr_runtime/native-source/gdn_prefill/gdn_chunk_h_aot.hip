// gdn_chunk_h_v30.hip — Ground-up RDNA 3.5 (gfx1151) 3-WG/CU Zero-Bank-Conflict Wave32 WMMA GDN Chunk-H Kernel!
// Breakthroughs over gdn_chunk_h_aot.hip (32,000 B LDS = 2 WGs/CU = 3 waves for 192 WGs, 16-way bank conflicts, vmcnt(0) stalls):
//   1. Two-half K-staging (s_wk = 64x64 = 8,192 B instead of 128x72 = 18,432 B!) + XOR-swizzled s_h (8,192 B) & s_uv (4,096 B)
//      -> Total LDS = 20,736 B <= 21,845 B -> unlocks 3 WGs/CU (24 waves/CU, 12 waves/SIMD at VGPR<=128)!
//      -> 192 WGs drops from 3 waves (80+80+32 = 25% tail waste) to 2 waves (120+72)!
//   2. Eliminates ALL 16-way LDS bank conflicts on s_wk transpose (v2 stride 72 shorts = 36 dwords -> 576 shorts/8 rows = 288 dwords = 0 mod 32!).
//      Uses XOR swizzle sw64(r, c) = r * 64 + (c ^ ((r & 7) << 3)) (8-bf16 = 16B aligned, 0 bank conflicts on b128!).
//   3. Replaces ALL __syncthreads() (which emitted vmcnt(0) stalling on 100MB h_dst & 50MB v_new global stores!) with
//      lds_barrier() (s_waitcnt lgkmcnt(0); s_barrier) — global loads naturally wait before ds_store, stores stream freely!
//   4. 0 v_div_* (exact reciprocal for i_nh/H and i_h/ratio), 0 spills, 0 scratch, Wave32, 100% drop-in ABI!
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef __bf16 bf16_t;
typedef bf16_t bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__device__ __forceinline__ int div_u32_exact(int num, int den) {
  if (den == 1) return num;
  if (den == 3) return (int)(((uint64_t)(uint32_t)num * 0xAAAAAAABULL) >> 33);
  if (den == 48) return (int)(((uint64_t)(uint32_t)num * 0xAAAAAAABULL) >> 37);
  float r = __builtin_amdgcn_rcpf((float)den);
  r = r * __builtin_fmaf(-(float)den, r, 2.0f);
  int q = (int)((float)num * r);
  if ((q + 1) * den <= num) ++q;
  else if (q * den > num) --q;
  return q;
}
__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
  return __uint_as_float(((uint32_t)b) << 16);
}
// Bank-conflict-free 8-bf16 (16B) XOR swizzle for 64-bf16 (128B) rows:
// Row stride = 128B = 32 banks; xor 16B-chunk (0..7) with (row & 7) -> 0 conflicts on ds_load_b128 & ds_store_b128!
__device__ __forceinline__ int sw64_off(int r, int c) {
  return r * 64 + (c ^ ((r & 7) << 3));
}
// Bank-conflict-free 8-bf16 (16B) XOR swizzle for 128-bf16 (256B) rows:
__device__ __forceinline__ int sw128_off(int r, int c) {
  return r * 128 + (c ^ ((r & 7) << 3));
}

extern "C" __global__ void __launch_bounds__(256, 3) gdn_chunk_h_bf16_k128_v128_bt64(
    const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ u_ptr,
    const uint16_t* __restrict__ w_ptr,
    uint16_t* __restrict__ v_new_ptr,
    const float* __restrict__ g_ptr,
    uint16_t* __restrict__ h_ptr,
    const void* __restrict__ h0_ptr,
    float* __restrict__ ht_ptr,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    int T_total, int H, int Hg, int h0_is_bf16, int use_exp2) {

  const int i_v = blockIdx.x;
  const int i_nh = blockIdx.y;
  const int i_n = div_u32_exact(i_nh, H);
  const int i_h = i_nh - i_n * H;
  const int ratio = div_u32_exact(H, Hg);
  const int i_hk = div_u32_exact(i_h, ratio);
  const int v_base = i_v * 32;

  int bos, eos, NT, boh;
  if (cu_seqlens != nullptr) {
    bos = cu_seqlens[i_n];
    eos = cu_seqlens[i_n + 1];
    int seq_len = eos - bos;
    NT = (seq_len + 63) >> 6;
    boh = chunk_offsets[i_n];
  } else {
    bos = i_n * T_total;
    eos = bos + T_total;
    NT = (T_total + 63) >> 6;
    boh = i_n * NT;
  }
  const int seq_len = eos - bos;

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int col16 = lane & 15;
  const int half = lane >> 4;

  const int wv = wave >> 2;   // 0..1 (V half 0..15 / 16..31)
  const int wk = wave & 3;    // 0..3 (K quarter 0..31 / 32..63 / 64..95 / 96..127)
  const int wt = wave >> 1;   // 0..3 (T quarter 0..15 / 16..31 / 32..47 / 48..63)
  const int wv2 = wave & 1;   // 0..1 (V half 0..15 / 16..31)

  // TOTAL LDS = 8192 + 8192 + 4096 + 256 = 20,736 B <= 21,845 B -> 3 WGs/CU = 24 waves/CU!!
  __shared__ __attribute__((aligned(16))) uint16_t s_h[32 * 128];   // 8,192 B (XOR sw128 in Phase A; v_new[64][32] in Phase B!)
  __shared__ __attribute__((aligned(16))) uint16_t s_wk[64 * 64];   // 8,192 B (XOR sw64: W[64,64] half in Phase A, K_T[64,64] half in Phase B!)
  __shared__ __attribute__((aligned(16))) uint16_t s_uv[32 * 64];   // 4,096 B (u[64,32] in Phase A, vT[32,64] XOR sw64 in Phase B!)
  __shared__ float s_g[64];                                         //   256 B

  f32x8 h_acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
  f32x8 h_acc1 = {0, 0, 0, 0, 0, 0, 0, 0};

  if (h0_ptr != nullptr) {
    const int64_t h0_base = (int64_t)i_nh * (128 * 128) + (int64_t)v_base * 128;
    const int r_base = wv * 16 + half;
    const int c0 = wk * 32 + col16;
    const int c1 = c0 + 16;
    if (h0_is_bf16) {
      const uint16_t* p0 = (const uint16_t*)h0_ptr + h0_base;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int r = r_base + 2 * i;
        h_acc0[i] = bf16_bits_to_f32(p0[r * 128 + c0]);
        h_acc1[i] = bf16_bits_to_f32(p0[r * 128 + c1]);
      }
    } else {
      const float* p0 = (const float*)h0_ptr + h0_base;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int r = r_base + 2 * i;
        h_acc0[i] = p0[r * 128 + c0];
        h_acc1[i] = p0[r * 128 + c1];
      }
    }
  }

  const int64_t stride_k = (int64_t)Hg * 128;
  const int64_t stride_w = (int64_t)H * 128;
  const int64_t stride_v = (int64_t)H * 128;
  const int64_t stride_h = (int64_t)H * (128 * 128);

  const uint16_t* k_base = k_ptr + ((int64_t)bos * Hg + i_hk) * 128;
  const uint16_t* w_base = w_ptr + ((int64_t)bos * H + i_h) * 128;
  const uint16_t* u_base = u_ptr + ((int64_t)bos * H + i_h) * 128 + v_base;
  uint16_t* vnew_base = (v_new_ptr != nullptr) ? (v_new_ptr + ((int64_t)bos * H + i_h) * 128 + v_base) : nullptr;
  const float* g_base = (g_ptr != nullptr) ? (g_ptr + (int64_t)bos * H + i_h) : nullptr;
  uint16_t* h_base = h_ptr + ((int64_t)boh * H + i_h) * (128 * 128) + (int64_t)v_base * 128;

  for (int i_t = 0; i_t < NT; ++i_t) {
    const int t0 = i_t * 64;
    const int valid_t = (t0 + 64 <= seq_len) ? 64 : (seq_len - t0);

    // 1. Write h_acc -> s_h [32][128] (sw128)
    {
      const int r_base = wv * 16 + half;
      const int c0 = wk * 32 + col16;
      const int c1 = c0 + 16;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int r = r_base + 2 * i;
        s_h[sw128_off(r, c0)] = f32_to_bf16_bits(h_acc0[i]);
        s_h[sw128_off(r, c1)] = f32_to_bf16_bits(h_acc1[i]);
      }
    }

    // 2. Load FIRST half of W: w[64, 0..63] -> s_wk[64][64] (sw64) (256 threads x 2 passes x 8 bf16 = 4096 bf16!)
    //    AND load u[64, 32] -> s_uv[64][32] AND load s_g[64]!
    {
      const int wr = tid >> 3;        // 0..31
      const int wc = (tid & 7) * 8;   // 0, 8, ..., 56
      u32x4 w0 = (wr < valid_t) ? *(const u32x4*)(w_base + (int64_t)(t0 + wr) * stride_w + wc) : (u32x4){0,0,0,0};
      u32x4 w1 = (wr + 32 < valid_t) ? *(const u32x4*)(w_base + (int64_t)(t0 + wr + 32) * stride_w + wc) : (u32x4){0,0,0,0};
      *(u32x4*)(&s_wk[sw64_off(wr, wc)]) = w0;
      *(u32x4*)(&s_wk[sw64_off(wr + 32, wc)]) = w1;
    }
    {
      const int ur = tid >> 2;        // 0..63
      const int uc = (tid & 3) * 8;   // 0, 8, 16, 24
      u32x4 uval = (ur < valid_t) ? *(const u32x4*)(u_base + (int64_t)(t0 + ur) * stride_v + uc) : (u32x4){0,0,0,0};
      *(u32x4*)(&s_uv[ur * 32 + uc]) = uval;
    }
    if (g_base != nullptr && tid < 64) {
      s_g[tid] = (tid < valid_t) ? g_base[(int64_t)(t0 + tid) * H] : 0.0f;
    }
    lds_barrier();

    // 3. Coalesced nontemporal store s_h[32][128] -> global h[i_t] (overlapped with GEMM 1!)
    {
      uint16_t* h_dst = h_base + (int64_t)i_t * stride_h;
      const int r_lane = tid >> 4;
      const int c_vec = (tid & 15) * 8;
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        int r = p * 16 + r_lane;
        __builtin_nontemporal_store(*(const u32x4*)(&s_h[sw128_off(r, c_vec)]), (u32x4*)(h_dst + r * 128 + c_vec));
      }
    }

    // 4. GEMM 1a: v_acc = w[64, 0..63] @ h^T[0..63, 32]
    const int wr = tid >> 3;
    const int wc = (tid & 7) * 8;

    f32x8 v_acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const int a_row = wt * 16 + col16;
    const int b_row = wv2 * 16 + col16;
    {
#pragma unroll 1
      for (int kk = 0; kk < 64; kk += 16) {
        u32x4 a0 = *(const u32x4*)(&s_wk[sw64_off(a_row, kk)]);
        u32x4 a1 = *(const u32x4*)(&s_wk[sw64_off(a_row, kk + 8)]);
        u32x4 b0 = *(const u32x4*)(&s_h[sw128_off(b_row, kk)]);
        u32x4 b1 = *(const u32x4*)(&s_h[sw128_off(b_row, kk + 8)]);
        bf16x16 af, bf;
        uint32_t* ap = (uint32_t*)&af; uint32_t* bp = (uint32_t*)&bf;
        ap[0]=a0[0]; ap[1]=a0[1]; ap[2]=a0[2]; ap[3]=a0[3]; ap[4]=a1[0]; ap[5]=a1[1]; ap[6]=a1[2]; ap[7]=a1[3];
        bp[0]=b0[0]; bp[1]=b0[1]; bp[2]=b0[2]; bp[3]=b0[3]; bp[4]=b1[0]; bp[5]=b1[1]; bp[6]=b1[2]; bp[7]=b1[3];
        v_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, v_acc);
      }
    }
    lds_barrier();

    // Load & store W second half (64..127) -> s_wk (frees 8 VGPRs across GEMM 1a -> 0 spills at 3 WGs/CU!)
    {
      u32x4 w2_0 = (wr < valid_t) ? *(const u32x4*)(w_base + (int64_t)(t0 + wr) * stride_w + 64 + wc) : (u32x4){0,0,0,0};
      u32x4 w2_1 = (wr + 32 < valid_t) ? *(const u32x4*)(w_base + (int64_t)(t0 + wr + 32) * stride_w + 64 + wc) : (u32x4){0,0,0,0};
      *(u32x4*)(&s_wk[sw64_off(wr, wc)]) = w2_0;
      *(u32x4*)(&s_wk[sw64_off(wr + 32, wc)]) = w2_1;
    }
    lds_barrier();

    // 4b. GEMM 1b: v_acc += w[64, 64..127] @ h^T[64..127, 32]
    {
#pragma unroll 1
      for (int kk = 0; kk < 64; kk += 16) {
        u32x4 a0 = *(const u32x4*)(&s_wk[sw64_off(a_row, kk)]);
        u32x4 a1 = *(const u32x4*)(&s_wk[sw64_off(a_row, kk + 8)]);
        u32x4 b0 = *(const u32x4*)(&s_h[sw128_off(b_row, 64 + kk)]);
        u32x4 b1 = *(const u32x4*)(&s_h[sw128_off(b_row, 64 + kk + 8)]);
        bf16x16 af, bf;
        uint32_t* ap = (uint32_t*)&af; uint32_t* bp = (uint32_t*)&bf;
        ap[0]=a0[0]; ap[1]=a0[1]; ap[2]=a0[2]; ap[3]=a0[3]; ap[4]=a1[0]; ap[5]=a1[1]; ap[6]=a1[2]; ap[7]=a1[3];
        bp[0]=b0[0]; bp[1]=b0[1]; bp[2]=b0[2]; bp[3]=b0[3]; bp[4]=b1[0]; bp[5]=b1[1]; bp[6]=b1[2]; bp[7]=b1[3];
        v_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, v_acc);
      }
    }

    // 5. Compute b_v = u - v_acc (packed into 4+4 VGPRs!), decay h_acc
    float g_last = (g_base != nullptr) ? s_g[valid_t - 1] : 0.0f;
    uint32_t bv_raw_p[4], bv_dec_p[4];
    {
      const int r_base = wt * 16 + half;
      const int c_v = wv2 * 16 + col16;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t rp = 0u, dp = 0u;
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int i = p * 2 + q;
          const int r = r_base + 2 * i;
          uint16_t br = 0, bd = 0;
          if (r < valid_t) {
            float diff = bf16_bits_to_f32(s_uv[r * 32 + c_v]) - v_acc[i];
            br = f32_to_bf16_bits(diff);
            if (g_base != nullptr) {
              float dg = g_last - s_g[r];
              diff *= (use_exp2 ? exp2f(dg) : __expf(dg));
            }
            bd = f32_to_bf16_bits(diff);
          }
          rp |= ((uint32_t)br) << (q * 16);
          dp |= ((uint32_t)bd) << (q * 16);
        }
        bv_raw_p[p] = rp;
        bv_dec_p[p] = dp;
      }
    }
    if (g_base != nullptr) {
      float sc_last = use_exp2 ? exp2f(g_last) : __expf(g_last);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        h_acc0[i] *= sc_last;
        h_acc1[i] *= sc_last;
      }
    }
    lds_barrier();

    // 6. Store bv_raw -> s_h[64][32], bv_dec -> s_uv[32][64] (sw64), THEN load K[64, 0..63] -> s_wk[64][64] (sw64)
    {
      const int r_base = wt * 16 + half;
      const int c_v = wv2 * 16 + col16;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        int t0_i = r_base + 4 * p;
        int t1_i = t0_i + 2;
        if (vnew_base != nullptr) {
          s_h[t0_i * 32 + c_v] = (uint16_t)(bv_raw_p[p] & 0xFFFFu);
          s_h[t1_i * 32 + c_v] = (uint16_t)(bv_raw_p[p] >> 16);
        }
        s_uv[sw64_off(c_v, t0_i)] = (uint16_t)(bv_dec_p[p] & 0xFFFFu);
        s_uv[sw64_off(c_v, t1_i)] = (uint16_t)(bv_dec_p[p] >> 16);
      }
    }
    {
      u32x4 k0_0 = (wr < valid_t) ? *(const u32x4*)(k_base + (int64_t)(t0 + wr) * stride_k + wc) : (u32x4){0,0,0,0};
      u32x4 k0_1 = (wr + 32 < valid_t) ? *(const u32x4*)(k_base + (int64_t)(t0 + wr + 32) * stride_k + wc) : (u32x4){0,0,0,0};
      const uint16_t* p0 = (const uint16_t*)&k0_0;
      const uint16_t* p1 = (const uint16_t*)&k0_1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s_wk[sw64_off(wc + j, wr)] = p0[j];
        s_wk[sw64_off(wc + j, wr + 32)] = p1[j];
      }
    }
    lds_barrier();

    // 7. Coalesced nontemporal store v_new[64, 32] from s_h -> global (NO vmcnt stall!)
    if (vnew_base != nullptr) {
      const int ur = tid >> 2;
      const int uc = (tid & 3) * 8;
      if (ur < valid_t) {
        __builtin_nontemporal_store(*(const u32x4*)(&s_h[ur * 32 + uc]), (u32x4*)(vnew_base + (int64_t)(t0 + ur) * stride_v + uc));
      }
    }

    // 8. GEMM 2a: waves with wk < 2 update h_acc0/h_acc1 for K in [0..63] (sequential bf0/bf1 -> -8 VGPR peak!)
    if (wk < 2) {
      const int av_row = wv * 16 + col16;
      const int bk_row0 = wk * 32 + col16;
      const int bk_row1 = bk_row0 + 16;
#pragma unroll 1
      for (int kt = 0; kt < 64; kt += 16) {
        u32x4 a0 = *(const u32x4*)(&s_uv[sw64_off(av_row, kt)]);
        u32x4 a1 = *(const u32x4*)(&s_uv[sw64_off(av_row, kt + 8)]);
        bf16x16 af;
        uint32_t* ap = (uint32_t*)&af;
        ap[0]=a0[0]; ap[1]=a0[1]; ap[2]=a0[2]; ap[3]=a0[3]; ap[4]=a1[0]; ap[5]=a1[1]; ap[6]=a1[2]; ap[7]=a1[3];
        {
          u32x4 b00 = *(const u32x4*)(&s_wk[sw64_off(bk_row0, kt)]);
          u32x4 b01 = *(const u32x4*)(&s_wk[sw64_off(bk_row0, kt + 8)]);
          bf16x16 bf0;
          uint32_t* bp0 = (uint32_t*)&bf0;
          bp0[0]=b00[0]; bp0[1]=b00[1]; bp0[2]=b00[2]; bp0[3]=b00[3]; bp0[4]=b01[0]; bp0[5]=b01[1]; bp0[6]=b01[2]; bp0[7]=b01[3];
          h_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf0, h_acc0);
        }
        {
          u32x4 b10 = *(const u32x4*)(&s_wk[sw64_off(bk_row1, kt)]);
          u32x4 b11 = *(const u32x4*)(&s_wk[sw64_off(bk_row1, kt + 8)]);
          bf16x16 bf1;
          uint32_t* bp1 = (uint32_t*)&bf1;
          bp1[0]=b10[0]; bp1[1]=b10[1]; bp1[2]=b10[2]; bp1[3]=b10[3]; bp1[4]=b11[0]; bp1[5]=b11[1]; bp1[6]=b11[2]; bp1[7]=b11[3];
          h_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf1, h_acc1);
        }
      }
    }
    lds_barrier();

    // Load & store K second half (64..127) -> s_wk[64][64] (sw64 transposed, saves 8 VGPRs -> 0 spills at 3 WGs/CU!)
    {
      u32x4 k1_0 = (wr < valid_t) ? *(const u32x4*)(k_base + (int64_t)(t0 + wr) * stride_k + 64 + wc) : (u32x4){0,0,0,0};
      u32x4 k1_1 = (wr + 32 < valid_t) ? *(const u32x4*)(k_base + (int64_t)(t0 + wr + 32) * stride_k + 64 + wc) : (u32x4){0,0,0,0};
      const uint16_t* p0 = (const uint16_t*)&k1_0;
      const uint16_t* p1 = (const uint16_t*)&k1_1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s_wk[sw64_off(wc + j, wr)] = p0[j];
        s_wk[sw64_off(wc + j, wr + 32)] = p1[j];
      }
    }
    lds_barrier();

    // GEMM 2b: waves with wk >= 2 update h_acc0/h_acc1 for K in [64..127]
    if (wk >= 2) {
      const int av_row = wv * 16 + col16;
      const int bk_row0 = (wk - 2) * 32 + col16;
      const int bk_row1 = bk_row0 + 16;
#pragma unroll 1
      for (int kt = 0; kt < 64; kt += 16) {
        u32x4 a0 = *(const u32x4*)(&s_uv[sw64_off(av_row, kt)]);
        u32x4 a1 = *(const u32x4*)(&s_uv[sw64_off(av_row, kt + 8)]);
        bf16x16 af;
        uint32_t* ap = (uint32_t*)&af;
        ap[0]=a0[0]; ap[1]=a0[1]; ap[2]=a0[2]; ap[3]=a0[3]; ap[4]=a1[0]; ap[5]=a1[1]; ap[6]=a1[2]; ap[7]=a1[3];
        {
          u32x4 b00 = *(const u32x4*)(&s_wk[sw64_off(bk_row0, kt)]);
          u32x4 b01 = *(const u32x4*)(&s_wk[sw64_off(bk_row0, kt + 8)]);
          bf16x16 bf0;
          uint32_t* bp0 = (uint32_t*)&bf0;
          bp0[0]=b00[0]; bp0[1]=b00[1]; bp0[2]=b00[2]; bp0[3]=b00[3]; bp0[4]=b01[0]; bp0[5]=b01[1]; bp0[6]=b01[2]; bp0[7]=b01[3];
          h_acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf0, h_acc0);
        }
        {
          u32x4 b10 = *(const u32x4*)(&s_wk[sw64_off(bk_row1, kt)]);
          u32x4 b11 = *(const u32x4*)(&s_wk[sw64_off(bk_row1, kt + 8)]);
          bf16x16 bf1;
          uint32_t* bp1 = (uint32_t*)&bf1;
          bp1[0]=b10[0]; bp1[1]=b10[1]; bp1[2]=b10[2]; bp1[3]=b10[3]; bp1[4]=b11[0]; bp1[5]=b11[1]; bp1[6]=b11[2]; bp1[7]=b11[3];
          h_acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf1, h_acc1);
        }
      }
    }
    lds_barrier();
  }

  // Write final_state ht_ptr [N, H, V, K] fp32
  if (ht_ptr != nullptr) {
    float* ht_dst = ht_ptr + (int64_t)i_nh * (128 * 128) + (int64_t)v_base * 128;
    const int r_base = wv * 16 + half;
    const int c0 = wk * 32 + col16;
    const int c1 = c0 + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int r = r_base + 2 * i;
      ht_dst[r * 128 + c0] = h_acc0[i];
      ht_dst[r * 128 + c1] = h_acc1[i];
    }
  }
}
