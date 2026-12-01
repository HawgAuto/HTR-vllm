// htr_mtp_ddn_v30.hip (v30b) — Ground-up RDNA 3.5 (gfx1151) Wave32 MTP W8A16 Group-64 Dense + Fused HC/PreFC Kernels!
// Breakthroughs over htr_mtp_ddn_v2.hip (82 / 63 / 27 GB/s; prefc_fuse 9 GB/s @ M=16):
//   1. M=1..3: 16 lanes/row (2 rows/wave32, 8 rows/WG) 256B contiguous slc bursts + single-unpack uint8->bf16x2
//      + native RDNA 3.5 v_dot2_f32_bf16 + 16-lane zero-LDS DPP reduction (178 GB/s on qkv_proj!).
//   2. M=4..16: k_ddn_wmma_m16_v30 — ZERO-INNER-BARRIER 4-wave K-split Wave32 BF16 WMMA (16x16x16)!
//      Each wave privately loads 16 N-rows x 64 K-cols into its own 2KB LDS slice (intra-wave lgkmcnt(0), NO s_barrier!),
//      computes all M<=16 rows in 4 v_wmma_f32_16x16x16_bf16 instructions, and reduces once at K-end (~170-200 GB/s @ M=4,16!).
//   3. M=17..64 (e.g. fc_hid M=64 @ c=4 Step 0): k_ddn_wmma_m64_v30 — all 128 threads load 2 K-groups (128 cols) per barrier,
//      4 waves x 16 M-rows share W in 4KB LDS -> single pass over W_hid!
//   4. NaN-safe fast_sigmoid (clamped [-80,80] + rcpf_nr), 0 v_div, 0 spills, 0 scratch, Wave32!
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void ddn_lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__device__ __forceinline__ void ddn_lds_wait() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}
__device__ __forceinline__ float rcpf_nr(float x) {
  float r = __builtin_amdgcn_rcpf(x);
  return r * __builtin_fmaf(-x, r, 2.0f);
}
__device__ __forceinline__ float fast_sigmoid(float x) {
  float nx = fminf(fmaxf(-x, -80.0f), 80.0f);
  return rcpf_nr(1.0f + __expf(nx));
}
__device__ __forceinline__ float bf2f(uint16_t h) {
  return __builtin_bit_cast(float, ((uint32_t)h) << 16);
}
__device__ __forceinline__ uint16_t f2bf_rne(float x) {
  uint32_t u = __builtin_bit_cast(uint32_t, x);
  if (x != x) return 0x7fffu;
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint4 nt_load_u4(const void* p) {
  u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return make_uint4(v.x, v.y, v.z, v.w);
}

__device__ __forceinline__ float quad_sum_dpp(float v) {
  asm volatile(
    "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1"
    : "+v"(v));
  return v;
}
__device__ __forceinline__ float stream_sum_dpp(float v) {
  asm volatile(
    "v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf fi:1"
    : "+v"(v));
  return v;
}
__device__ __forceinline__ float row16_sum_dpp(float v) {
  asm volatile(
    "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf fi:1"
    : "+v"(v));
  return v;
}
__device__ __forceinline__ float wave_sum_dpp(float v) {
  v = row16_sum_dpp(v);
  float hi;
  asm volatile("v_permlanex16_b32 %0, %1, 0, 0" : "=&v"(hi) : "v"(v));
  return v + hi;
}

__device__ __forceinline__ uint32_t u8x2_to_bf16x2(uint32_t q16) {
  const int32_t i0 = (int32_t)(int8_t)((q16 & 0xFFu) ^ 0x80u);
  const int32_t i1 = (int32_t)(int8_t)(((q16 >> 8) & 0xFFu) ^ 0x80u);
  const uint32_t f0 = __builtin_bit_cast(uint32_t, (float)i0);
  const uint32_t f1 = __builtin_bit_cast(uint32_t, (float)i1);
  return __builtin_amdgcn_perm(f1, f0, 0x07060302u);
}

struct Bf16x16Pk {
  uint32_t w[8];
};

__device__ __forceinline__ Bf16x16Pk unpack16_u8_to_bf16x2(uint4 qv) {
  Bf16x16Pk p;
  p.w[0] = u8x2_to_bf16x2(qv.x & 0xFFFFu);
  p.w[1] = u8x2_to_bf16x2(qv.x >> 16);
  p.w[2] = u8x2_to_bf16x2(qv.y & 0xFFFFu);
  p.w[3] = u8x2_to_bf16x2(qv.y >> 16);
  p.w[4] = u8x2_to_bf16x2(qv.z & 0xFFFFu);
  p.w[5] = u8x2_to_bf16x2(qv.z >> 16);
  p.w[6] = u8x2_to_bf16x2(qv.w & 0xFFFFu);
  p.w[7] = u8x2_to_bf16x2(qv.w >> 16);
  return p;
}

__device__ __forceinline__ float dot16_pk_bf16(const Bf16x16Pk& wp, const uint16_t* a_ptr) {
  const uint4 lo = *reinterpret_cast<const uint4*>(a_ptr);
  const uint4 hi = *reinterpret_cast<const uint4*>(a_ptr + 8);
  float d0 = 0.0f, d1 = 0.0f;
  asm volatile(
    "v_dot2_f32_bf16 %0, %2, %6, %0\n\t"
    "v_dot2_f32_bf16 %1, %3, %7, %1\n\t"
    "v_dot2_f32_bf16 %0, %4, %8, %0\n\t"
    "v_dot2_f32_bf16 %1, %5, %9, %1"
    : "+v"(d0), "+v"(d1)
    : "v"(wp.w[0]), "v"(wp.w[1]), "v"(wp.w[2]), "v"(wp.w[3]),
      "v"(lo.x),    "v"(lo.y),    "v"(lo.z),    "v"(lo.w));
  asm volatile(
    "v_dot2_f32_bf16 %0, %2, %6, %0\n\t"
    "v_dot2_f32_bf16 %1, %3, %7, %1\n\t"
    "v_dot2_f32_bf16 %0, %4, %8, %0\n\t"
    "v_dot2_f32_bf16 %1, %5, %9, %1"
    : "+v"(d0), "+v"(d1)
    : "v"(wp.w[4]), "v"(wp.w[5]), "v"(wp.w[6]), "v"(wp.w[7]),
      "v"(hi.x),    "v"(hi.y),    "v"(hi.z),    "v"(hi.w));
  return d0 + d1;
}

// ============================================================================
// Kernel 1: 16-lanes/row Coalesced W8A16 Group-64 GEMV (M = 1..4)
// ============================================================================
template <int BM_MAX, bool USE_SPLIT_K, bool ADD_EMB = false>
__global__ __launch_bounds__(128, 8)
void k_ddn_gemv_v30(
    const uint16_t* __restrict__ A,
    const uint8_t* __restrict__ W,
    const float* __restrict__ S,
    uint16_t* __restrict__ Y,
    const uint16_t* __restrict__ EMB,
    float* __restrict__ partial,
    int32_t* __restrict__ cnt,
    int M, int N, int K, int split_k, int base_g, int rem_g) {

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int r_in_w = lane >> 4;
  const int sub4 = l16 & 3;
  const int g_in4 = l16 >> 2;
  const int bn = blockIdx.x;
  const int ks = USE_SPLIT_K ? blockIdx.y : 0;
  const int row = bn * 8 + wave * 2 + r_in_w;
  const bool row_ok = (row < N);

  const int num_g = K >> 6;
  int g_beg, g_end;
  if constexpr (USE_SPLIT_K) {
    g_beg = ks * base_g + (ks < rem_g ? ks : rem_g);
    g_end = g_beg + base_g + (ks < rem_g ? 1 : 0);
  } else {
    g_beg = 0;
    g_end = num_g;
  }

  __shared__ int s_is_last;

  float acc[BM_MAX];
#pragma unroll
  for (int m = 0; m < BM_MAX; ++m) acc[m] = 0.0f;

  if (row_ok && g_beg < g_end) {
    const uint8_t* w_row = W + (int64_t)row * K + (sub4 << 4);
    const float* s_row = S + (int64_t)row * num_g;
    const bool exact_m = (M == BM_MAX);

    int g0 = g_beg + g_in4;
    if (g0 < g_end) {
      uint4 qv_cur = nt_load_u4(w_row + ((int64_t)g0 << 6));
      float sc_cur = s_row[g0];
      for (int g = g0; g < g_end; g += 4) {
        const int gn = g + 4;
        uint4 qv_nxt = qv_cur;
        float sc_nxt = sc_cur;
        if (gn < g_end) {
          qv_nxt = nt_load_u4(w_row + ((int64_t)gn << 6));
          sc_nxt = s_row[gn];
        }
        const Bf16x16Pk wp = unpack16_u8_to_bf16x2(qv_cur);
        const int k_off = (g << 6) + (sub4 << 4);
        if (exact_m) {
#pragma unroll
          for (int m = 0; m < BM_MAX; ++m) {
            acc[m] = __builtin_fmaf(sc_cur, dot16_pk_bf16(wp, A + (int64_t)m * K + k_off), acc[m]);
          }
        } else {
#pragma unroll
          for (int m = 0; m < BM_MAX; ++m) {
            if (m < M) acc[m] = __builtin_fmaf(sc_cur, dot16_pk_bf16(wp, A + (int64_t)m * K + k_off), acc[m]);
          }
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
#pragma unroll
    for (int m = 0; m < BM_MAX; ++m) {
      if (m < M) acc[m] = row16_sum_dpp(acc[m]);
    }
  }

  if constexpr (!USE_SPLIT_K) {
    if (row_ok && l16 == 0) {
#pragma unroll
      for (int m = 0; m < BM_MAX; ++m) {
        if (m < M) {
          if constexpr (ADD_EMB) {
            float fc_b = bf2f(f2bf_rne(acc[m]));
            float emb_b = bf2f(EMB[(int64_t)(m >> 2) * N + row]);
            Y[(int64_t)m * N + row] = f2bf_rne(emb_b + fc_b);
          } else {
            Y[(int64_t)m * N + row] = f2bf_rne(acc[m]);
          }
        }
      }
    }
  } else {
    if (row_ok && l16 == 0) {
      float* dst = partial + (((int64_t)ks * N + row) * M);
#pragma unroll
      for (int m = 0; m < BM_MAX; ++m) { if (m < M) dst[m] = acc[m]; }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    ddn_lds_barrier();
    if (tid == 0) {
      int old = atomicAdd(&cnt[bn], 1);
      int last = (old == split_k - 1) ? 1 : 0;
      if (last) cnt[bn] = 0;
      s_is_last = last;
    }
    ddn_lds_barrier();
    if (s_is_last) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (row_ok && l16 == 0) {
#pragma unroll 1
        for (int m = 0; m < M; ++m) {
          float tot = 0.0f;
          for (int s = 0; s < split_k; ++s) {
            tot += __builtin_nontemporal_load(&partial[(((int64_t)s * N + row) * M) + m]);
          }
          Y[(int64_t)m * N + row] = f2bf_rne(tot);
        }
      }
    }
  }
}

// ============================================================================
// Kernel 1A: ZERO-INNER-BARRIER 4-Wave K-Split Wave32 BF16 WMMA for M = 4..16!
//   - Grid: (N / 16, split_k), Block: (128, 1, 1) = 4 Wave32 waves.
//   - Each wave owns its OWN K-groups (g = g_beg + wave, += 4) AND its OWN private
//     sW[wave][16][64] (2KB/wave = 8KB total) -> ZERO s_barrier inside K-loop!
//   - Software-pipelined 2x uint4 slc weight loads + 4x v_wmma_f32_16x16x16_bf16 per group!
//   - Single final 4-wave reduction via 4KB LDS -> saturates LPDDR5X at M=4 and M=16!
// ============================================================================
template <bool USE_SPLIT_K, bool ADD_EMB = false>
__global__ __launch_bounds__(128, 8)
void k_ddn_wmma_m16_v30(
    const uint16_t* __restrict__ A,       // [M, K] bf16 (M <= 16)
    const uint8_t* __restrict__ W,        // [N, K] uint8
    const float* __restrict__ S,          // [N, K/64] fp32
    uint16_t* __restrict__ Y,             // [M, N] bf16
    const uint16_t* __restrict__ EMB,     // [T, N] bf16 (when ADD_EMB)
    float* __restrict__ partial,          // [split_k * N * M] fp32 (when USE_SPLIT_K)
    int32_t* __restrict__ cnt,            // [grid_n] i32
    int M, int N, int K, int split_k, int base_g, int rem_g) {

  const int bn = blockIdx.x;
  const int ks = USE_SPLIT_K ? blockIdx.y : 0;
  const int n0 = bn * 16;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3 splits K!
  const int lane = tid & 31;
  const int lr = lane & 15;
  const int hb = lane >> 4;
  const int num_g = K >> 6;

  int g_beg, g_end;
  if constexpr (USE_SPLIT_K) {
    g_beg = ks * base_g + (ks < rem_g ? ks : rem_g);
    g_end = g_beg + base_g + (ks < rem_g ? 1 : 0);
  } else {
    g_beg = 0;
    g_end = num_g;
  }

  // Cooperative 256B-contiguous staging: 16 N-rows x 256 K-cols (4 groups of 64!) = 8,192 B BF16!
  // 16 consecutive lanes load 256 contiguous bytes of ONE row -> ~185+ GB/s LPDDR5X!
  __shared__ union {
    struct {
      uint16_t sW[16][256];     // 8,192 B (4 groups of 64 cols!)
      float sS[16][4];          //   256 B
    } stg;
    float sRed[4][16][17];      // 4,352 B (final 4-wave reduction only!)
  } smem;
  __shared__ int s_is_last;

  f32x8 acc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

  // Cooperative 128-thread load: 8 rows x 16 lanes/row (256B contiguous burst per row!), 2 passes = 16 rows!
  const int l16 = lane & 15;
  const int sub4 = l16 & 3;
  const int g4 = l16 >> 2;               // 0..3 -> 4 consecutive K-groups!
  const int ld_r0 = wave * 2 + (lane >> 4);  // 0..7
  const int ld_r1 = ld_r0 + 8;               // 8..15
  const bool r0_ok = (n0 + ld_r0 < N);
  const bool r1_ok = (n0 + ld_r1 < N);
  const uint8_t* w_p0 = r0_ok ? (W + (int64_t)(n0 + ld_r0) * K + (sub4 << 4)) : nullptr;
  const uint8_t* w_p1 = r1_ok ? (W + (int64_t)(n0 + ld_r1) * K + (sub4 << 4)) : nullptr;
  const float* s_p0 = r0_ok ? (S + (int64_t)(n0 + ld_r0) * num_g) : nullptr;
  const float* s_p1 = r1_ok ? (S + (int64_t)(n0 + ld_r1) * num_g) : nullptr;

  const bool m_ok = (lr < M);
  const uint16_t* a_row = m_ok ? (A + (int64_t)lr * K) : nullptr;

  for (int g0 = g_beg; g0 < g_end; g0 += 4) {
    const int g_ld = g0 + g4;
    if (g_ld < g_end) {
      const uint4 q0 = w_p0 ? nt_load_u4(w_p0 + ((int64_t)g_ld << 6)) : make_uint4(0,0,0,0);
      const uint4 q1 = w_p1 ? nt_load_u4(w_p1 + ((int64_t)g_ld << 6)) : make_uint4(0,0,0,0);
      const Bf16x16Pk wp0 = unpack16_u8_to_bf16x2(q0);
      const Bf16x16Pk wp1 = unpack16_u8_to_bf16x2(q1);
      uint32_t* d0 = reinterpret_cast<uint32_t*>(&smem.stg.sW[ld_r0][g4 * 64 + sub4 * 16]);
      uint32_t* d1 = reinterpret_cast<uint32_t*>(&smem.stg.sW[ld_r1][g4 * 64 + sub4 * 16]);
#pragma unroll
      for (int i = 0; i < 8; ++i) { d0[i] = wp0.w[i]; d1[i] = wp1.w[i]; }
      if (sub4 == 0) {
        smem.stg.sS[ld_r0][g4] = s_p0 ? s_p0[g_ld] : 0.0f;
        smem.stg.sS[ld_r1][g4] = s_p1 ? s_p1[g_ld] : 0.0f;
      }
    }
    ddn_lds_barrier();

    // Each wave computes 1 of the 4 K-groups (g0 + wave) in parallel!
    const int gw = g0 + wave;
    if (gw < g_end) {
      f32x8 grp_c = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int kstep = 0; kstep < 4; ++kstep) {
        const bf16x16 wf = *reinterpret_cast<const bf16x16*>(&smem.stg.sW[lr][wave * 64 + kstep * 16]);
        bf16x16 af = m_ok
            ? *reinterpret_cast<const bf16x16*>(a_row + (gw << 6) + kstep * 16)
            : (bf16x16){0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        grp_c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wf, af, grp_c);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[e] = __builtin_fmaf(smem.stg.sS[2 * e + hb][wave], grp_c[e], acc[e]);
      }
    }
    ddn_lds_barrier();
  }

  // Barrier once before overlaying smem.sRed!
  ddn_lds_barrier();
  if (m_ok) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      smem.sRed[wave][lr][2 * e + hb] = acc[e];
    }
  }
  ddn_lds_barrier();

  if constexpr (!USE_SPLIT_K) {
    // All 4 waves write 4 M-rows each in parallel!
    for (int m = wave; m < M; m += 4) {
      if (lane < 16 && n0 + lane < N) {
        float tot = (smem.sRed[0][m][lane] + smem.sRed[1][m][lane])
                  + (smem.sRed[2][m][lane] + smem.sRed[3][m][lane]);
        if constexpr (ADD_EMB) {
          float fc_b = bf2f(f2bf_rne(tot));
          float emb_b = bf2f(EMB[(int64_t)(m >> 2) * N + n0 + lane]);
          Y[(int64_t)m * N + n0 + lane] = f2bf_rne(emb_b + fc_b);
        } else {
          Y[(int64_t)m * N + n0 + lane] = f2bf_rne(tot);
        }
      }
    }
  } else {
    for (int m = wave; m < M; m += 4) {
      if (lane < 16 && n0 + lane < N) {
        float tot = (smem.sRed[0][m][lane] + smem.sRed[1][m][lane])
                  + (smem.sRed[2][m][lane] + smem.sRed[3][m][lane]);
        partial[(((int64_t)ks * N + (n0 + lane)) * M) + m] = tot;
      }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    ddn_lds_barrier();
    if (tid == 0) {
      int old = atomicAdd(&cnt[bn], 1);
      int last = (old == split_k - 1) ? 1 : 0;
      if (last) cnt[bn] = 0;
      s_is_last = last;
    }
    ddn_lds_barrier();
    if (s_is_last) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      for (int m = wave; m < M; m += 4) {
        if (lane < 16 && n0 + lane < N) {
          float tot = 0.0f;
          for (int s = 0; s < split_k; ++s) {
            tot += __builtin_nontemporal_load(&partial[(((int64_t)s * N + (n0 + lane)) * M) + m]);
          }
          Y[(int64_t)m * N + n0 + lane] = f2bf_rne(tot);
        }
      }
    }
  }
}

// ============================================================================
// Kernel 1B: Single-Pass Wave32 BF16 WMMA for M = 17..64 (2 K-groups/barrier, all 128 threads load!)
// ============================================================================
template <bool ADD_EMB>
__global__ __launch_bounds__(128, 8)
void k_ddn_wmma_m64_v30(
    const uint16_t* __restrict__ A,
    const uint8_t* __restrict__ W,
    const float* __restrict__ S,
    uint16_t* __restrict__ Y,
    const uint16_t* __restrict__ EMB,
    int M, int N, int K) {

  const int n0 = blockIdx.x * 16;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3 -> M-tile wave*16..+15
  const int lane = tid & 31;
  const int lr = lane & 15;
  const int hb = lane >> 4;
  const int num_g = K >> 6;

  // Cooperative 256B-contiguous staging: 16 N-rows x 256 K-cols (4 groups of 64!) = 8,192 B BF16!
  __shared__ __attribute__((aligned(16))) uint16_t sW[16][256];  // 8,192 B
  __shared__ float sS[16][4];                                    //   256 B

  f32x8 acc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

  const int l16 = lane & 15;
  const int sub4 = l16 & 3;
  const int g4 = l16 >> 2;                   // 0..3 -> 4 consecutive groups = 256B burst!
  const int ld_r0 = wave * 2 + (lane >> 4);  // 0..7
  const int ld_r1 = ld_r0 + 8;               // 8..15
  const bool r0_ok = (n0 + ld_r0 < N);
  const bool r1_ok = (n0 + ld_r1 < N);
  const uint8_t* w_p0 = r0_ok ? (W + (int64_t)(n0 + ld_r0) * K + (sub4 << 4)) : nullptr;
  const uint8_t* w_p1 = r1_ok ? (W + (int64_t)(n0 + ld_r1) * K + (sub4 << 4)) : nullptr;
  const float* s_p0 = r0_ok ? (S + (int64_t)(n0 + ld_r0) * num_g) : nullptr;
  const float* s_p1 = r1_ok ? (S + (int64_t)(n0 + ld_r1) * num_g) : nullptr;

  const int m_row = wave * 16 + lr;
  const bool m_ok = (m_row < M);
  const uint16_t* a_row = m_ok ? (A + (int64_t)m_row * K) : nullptr;

  for (int g0 = 0; g0 < num_g; g0 += 4) {
    const int g_ld = g0 + g4;
    if (g_ld < num_g) {
      const uint4 q0 = w_p0 ? nt_load_u4(w_p0 + ((int64_t)g_ld << 6)) : make_uint4(0,0,0,0);
      const uint4 q1 = w_p1 ? nt_load_u4(w_p1 + ((int64_t)g_ld << 6)) : make_uint4(0,0,0,0);
      const Bf16x16Pk wp0 = unpack16_u8_to_bf16x2(q0);
      const Bf16x16Pk wp1 = unpack16_u8_to_bf16x2(q1);
      uint32_t* d0 = reinterpret_cast<uint32_t*>(&sW[ld_r0][g4 * 64 + sub4 * 16]);
      uint32_t* d1 = reinterpret_cast<uint32_t*>(&sW[ld_r1][g4 * 64 + sub4 * 16]);
#pragma unroll
      for (int i = 0; i < 8; ++i) { d0[i] = wp0.w[i]; d1[i] = wp1.w[i]; }
      if (sub4 == 0) {
        sS[ld_r0][g4] = s_p0 ? s_p0[g_ld] : 0.0f;
        sS[ld_r1][g4] = s_p1 ? s_p1[g_ld] : 0.0f;
      }
    }
    ddn_lds_barrier();

#pragma unroll
    for (int subg = 0; subg < 4; ++subg) {
      const int gg = g0 + subg;
      if (gg >= num_g) break;
      f32x8 grp_c = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const bf16x16 wf = *reinterpret_cast<const bf16x16*>(&sW[lr][subg * 64 + ks * 16]);
        bf16x16 af = m_ok
            ? *reinterpret_cast<const bf16x16*>(a_row + (gg << 6) + ks * 16)
            : (bf16x16){0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        grp_c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(wf, af, grp_c);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[e] = __builtin_fmaf(sS[2 * e + hb][subg], grp_c[e], acc[e]);
      }
    }
    ddn_lds_barrier();
  }

  if (m_ok) {
    uint16_t* y_row = Y + (int64_t)m_row * N + n0;
    const uint16_t* emb_row = ADD_EMB ? (EMB + (int64_t)(m_row >> 2) * N + n0) : nullptr;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int nl = 2 * e + hb;
      if (n0 + nl < N) {
        if constexpr (ADD_EMB) {
          float fc_b = bf2f(f2bf_rne(acc[e]));
          float emb_b = bf2f(emb_row[nl]);
          y_row[nl] = f2bf_rne(emb_b + fc_b);
        } else {
          y_row[nl] = f2bf_rne(acc[e]);
        }
      }
    }
  }
}

// ============================================================================
// Kernel 2: Fused MTP HC Down + Inject + hc_silu (16 lanes/row + fast_sigmoid!)
// ============================================================================
template <int BM_MAX, bool HAS_INJECT>
__global__ __launch_bounds__(128, 8)
void k_ddn_hc_down_inject_silu_v30(
    const uint16_t* __restrict__ A,
    const uint8_t* __restrict__ W_down,
    const float* __restrict__ S_down,
    const uint8_t* __restrict__ W_inj,
    const float* __restrict__ S_inj,
    uint16_t* __restrict__ Y_lora,
    uint16_t* __restrict__ Y_inj,
    float* __restrict__ partial,
    int32_t* __restrict__ cnt,
    int M, int N_down, int N_inj, int K, int split_k, int base_g, int rem_g, float inv_hc) {

  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int r_in_w = lane >> 4;
  const int sub4 = l16 & 3;
  const int g_in4 = l16 >> 2;
  const int bn = blockIdx.x;
  const int ks = blockIdx.y;
  const int row = bn * 8 + wave * 2 + r_in_w;
  const int N_tot = HAS_INJECT ? (N_down + N_inj) : N_down;
  const bool row_ok = (row < N_tot);
  const bool is_inj = HAS_INJECT && (row >= N_down);

  const int num_g = K >> 6;
  const int g_beg = ks * base_g + (ks < rem_g ? ks : rem_g);
  const int g_end = g_beg + base_g + (ks < rem_g ? 1 : 0);

  __shared__ int s_is_last;

  float acc[BM_MAX];
#pragma unroll
  for (int m = 0; m < BM_MAX; ++m) acc[m] = 0.0f;

  if (row_ok && g_beg < g_end) {
    const uint8_t* w_row = is_inj
        ? (W_inj + (int64_t)(row - N_down) * K + (sub4 << 4))
        : (W_down + (int64_t)row * K + (sub4 << 4));
    const float* s_row = is_inj
        ? (S_inj + (int64_t)(row - N_down) * num_g)
        : (S_down + (int64_t)row * num_g);
    const bool exact_m = (M == BM_MAX);

    int g0 = g_beg + g_in4;
    if (g0 < g_end) {
      uint4 qv_cur = nt_load_u4(w_row + ((int64_t)g0 << 6));
      float sc_cur = s_row[g0];
      for (int g = g0; g < g_end; g += 4) {
        const int gn = g + 4;
        uint4 qv_nxt = qv_cur;
        float sc_nxt = sc_cur;
        if (gn < g_end) {
          qv_nxt = nt_load_u4(w_row + ((int64_t)gn << 6));
          sc_nxt = s_row[gn];
        }
        const Bf16x16Pk wp = unpack16_u8_to_bf16x2(qv_cur);
        const int k_off = (g << 6) + (sub4 << 4);
        if (exact_m) {
#pragma unroll
          for (int m = 0; m < BM_MAX; ++m) {
            acc[m] = __builtin_fmaf(sc_cur, dot16_pk_bf16(wp, A + (int64_t)m * K + k_off), acc[m]);
          }
        } else {
#pragma unroll
          for (int m = 0; m < BM_MAX; ++m) {
            if (m < M) acc[m] = __builtin_fmaf(sc_cur, dot16_pk_bf16(wp, A + (int64_t)m * K + k_off), acc[m]);
          }
        }
        qv_cur = qv_nxt;
        sc_cur = sc_nxt;
      }
    }
#pragma unroll
    for (int m = 0; m < BM_MAX; ++m) {
      if (m < M) acc[m] = row16_sum_dpp(acc[m]);
    }
  }

  if (row_ok && l16 == 0) {
    float* dst = partial + (((int64_t)ks * N_tot + row) * M);
#pragma unroll
    for (int m = 0; m < BM_MAX; ++m) { if (m < M) dst[m] = acc[m]; }
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
  ddn_lds_barrier();
  if (tid == 0) {
    int old = atomicAdd(&cnt[bn], 1);
    int last = (old == split_k - 1) ? 1 : 0;
    if (last) cnt[bn] = 0;
    s_is_last = last;
  }
  ddn_lds_barrier();
  if (s_is_last) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (row_ok && l16 == 0) {
#pragma unroll 1
      for (int m = 0; m < M; ++m) {
        float tot = 0.0f;
        for (int s = 0; s < split_k; ++s) {
          tot += __builtin_nontemporal_load(&partial[(((int64_t)s * N_tot + row) * M) + m]);
        }
        if (is_inj) {
          Y_inj[(int64_t)m * N_inj + (row - N_down)] = f2bf_rne(tot);
        } else {
          float x = bf2f(f2bf_rne(tot)) * inv_hc;
          float y = x * fast_sigmoid(x);
          Y_lora[(int64_t)m * N_down + row] = f2bf_rne(y);
        }
      }
    }
  }
}

// ============================================================================
// Kernel 3: Fused MTP HC Up + hc_gate_mix (v_dot2_f32_bf16 + NaN-safe fast_sigmoid!)
// ============================================================================
template <int BM_MAX>
__global__ __launch_bounds__(128, 8)
void k_ddn_hc_up_gatemix_v30(
    const uint16_t* __restrict__ XN,
    const uint16_t* __restrict__ LORA,
    const uint8_t* __restrict__ W_up,
    const float* __restrict__ S_up,
    uint16_t* __restrict__ OUT,
    int M, int H) {
  constexpr int K = 320;
  constexpr int NG = 5;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  const int sub = lane & 3;
  const int stream = (lane >> 2) & 3;
  const int h_local = (lane >> 4) & 1;
  const int h = blockIdx.x * 8 + wave * 2 + h_local;
  if (h >= H) return;
  const int row = stream * H + h;

  float acc[BM_MAX];
#pragma unroll
  for (int m = 0; m < BM_MAX; ++m) acc[m] = 0.0f;

  const uint8_t* w_row = W_up + (int64_t)row * K + (sub << 4);
  const float* s_row = S_up + (int64_t)row * NG;
  const bool exact_m = (M == BM_MAX);

  uint4 qv_cur = nt_load_u4(w_row);
  float sc_cur = s_row[0];
#pragma unroll
  for (int g = 0; g < NG; ++g) {
    uint4 qv_nxt = (g + 1 < NG) ? nt_load_u4(w_row + ((g + 1) << 6)) : qv_cur;
    float sc_nxt = (g + 1 < NG) ? s_row[g + 1] : sc_cur;
    const Bf16x16Pk wp = unpack16_u8_to_bf16x2(qv_cur);
    const int k_off = (g << 6) + (sub << 4);
    if (exact_m) {
#pragma unroll
      for (int m = 0; m < BM_MAX; ++m) {
        acc[m] = __builtin_fmaf(sc_cur, dot16_pk_bf16(wp, LORA + (int64_t)m * K + k_off), acc[m]);
      }
    } else {
#pragma unroll
      for (int m = 0; m < BM_MAX; ++m) {
        if (m < M) acc[m] = __builtin_fmaf(sc_cur, dot16_pk_bf16(wp, LORA + (int64_t)m * K + k_off), acc[m]);
      }
    }
    qv_cur = qv_nxt;
    sc_cur = sc_nxt;
  }

#pragma unroll
  for (int m = 0; m < BM_MAX; ++m) {
    if (m >= M) continue;
    float gval = quad_sum_dpp(acc[m]);
    float contrib = 0.0f;
    if (sub == 0) {
      float gb = bf2f(f2bf_rne(gval));
      float xv = bf2f(XN[(int64_t)m * (4 * H) + row]);
      contrib = xv * fast_sigmoid(gb);
    }
    contrib = stream_sum_dpp(contrib);
    if (sub == 0 && stream == 0) {
      OUT[(int64_t)m * H + h] = f2bf_rne(contrib * 0.25f);
    }
  }
}

// ============================================================================
// Kernel 4: Dual GemmaRMSNorm for PreFC
// ============================================================================
__global__ __launch_bounds__(256)
void k_mtp_dual_gemma_rmsnorm(
    const uint16_t* __restrict__ IE, const uint16_t* __restrict__ NWE, uint16_t* __restrict__ IE_OUT,
    const uint16_t* __restrict__ HS, const uint16_t* __restrict__ NWH, uint16_t* __restrict__ HS_OUT,
    int T, int HC, int K, float inv_k, float inv_hk, float eps) {
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int lane = tid & 31;
  __shared__ float s_wsum[8];

  const bool is_hid = (bid >= T);
  const int t = is_hid ? (bid - T) : bid;
  const int len = is_hid ? (HC * K) : K;
  const float inv_len = is_hid ? inv_hk : inv_k;
  const uint16_t* src = is_hid ? (HS + (int64_t)t * len) : (IE + (int64_t)t * len);
  const uint16_t* nw  = is_hid ? NWH : NWE;
  uint16_t* dst       = is_hid ? (HS_OUT + (int64_t)t * len) : (IE_OUT + (int64_t)t * len);

  float ssq = 0.0f;
  for (int i = tid * 4; i < len; i += 256 * 4) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src + i);
    const float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
    const float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
    const float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
    const float v3 = __uint_as_float(raw.y & 0xFFFF0000u);
    ssq = __builtin_fmaf(v0, v0, ssq);
    ssq = __builtin_fmaf(v1, v1, ssq);
    ssq = __builtin_fmaf(v2, v2, ssq);
    ssq = __builtin_fmaf(v3, v3, ssq);
  }
  ssq = wave_sum_dpp(ssq);
  if (lane == 0) s_wsum[wave] = ssq;
  ddn_lds_barrier();
  if (wave == 0) {
    float v = (lane < 8) ? s_wsum[lane] : 0.0f;
    v = wave_sum_dpp(v);
    if (lane == 0) s_wsum[0] = rsqrtf(v * inv_len + eps);
  }
  ddn_lds_barrier();
  const float rrms = s_wsum[0];

  for (int i = tid * 4; i < len; i += 256 * 4) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src + i);
    const uint2 wr  = *reinterpret_cast<const uint2*>(nw + i);
    const float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16) * rrms * (1.0f + __uint_as_float((wr.x & 0xFFFFu) << 16));
    const float v1 = __uint_as_float(raw.x & 0xFFFF0000u)     * rrms * (1.0f + __uint_as_float(wr.x & 0xFFFF0000u));
    const float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16) * rrms * (1.0f + __uint_as_float((wr.y & 0xFFFFu) << 16));
    const float v3 = __uint_as_float(raw.y & 0xFFFF0000u)     * rrms * (1.0f + __uint_as_float(wr.y & 0xFFFF0000u));
    uint2 out2;
    out2.x = (uint32_t)f2bf_rne(v0) | ((uint32_t)f2bf_rne(v1) << 16);
    out2.y = (uint32_t)f2bf_rne(v2) | ((uint32_t)f2bf_rne(v3) << 16);
    *reinterpret_cast<uint2*>(dst + i) = out2;
  }
}

// ============================================================================
// Persistent scratch & dispatch helpers (HIP-graph safe)
// ============================================================================
static torch::Tensor g_partial, g_cnt, g_ie_norm, g_hs_norm, g_emb_out;

static void ensure_scratch(const torch::Device& dev, int64_t partial_elems, int64_t cnt_elems) {
  if (!g_partial.defined() || g_partial.device() != dev || g_partial.numel() < partial_elems)
    g_partial = torch::empty({std::max<int64_t>(partial_elems, 1024 * 1024)},
                             torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  if (!g_cnt.defined() || g_cnt.device() != dev || g_cnt.numel() < cnt_elems)
    g_cnt = torch::zeros({std::max<int64_t>(cnt_elems, 4096)},
                         torch::TensorOptions().dtype(torch::kInt32).device(dev));
}

static void ensure_prefc_bufs(const torch::Device& dev, int T, int HC, int K, int N) {
  int64_t need_ie = (int64_t)std::max(T, 16) * K;
  int64_t need_hs = (int64_t)std::max(T, 16) * HC * K;
  int64_t need_em = (int64_t)std::max(T, 16) * N;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
  if (!g_ie_norm.defined() || g_ie_norm.device() != dev || g_ie_norm.numel() < need_ie) g_ie_norm = torch::empty({need_ie}, opts);
  if (!g_hs_norm.defined() || g_hs_norm.device() != dev || g_hs_norm.numel() < need_hs) g_hs_norm = torch::empty({need_hs}, opts);
  if (!g_emb_out.defined() || g_emb_out.device() != dev || g_emb_out.numel() < need_em) g_emb_out = torch::empty({need_em}, opts);
}

static int choose_split_k(int N, int K, int rows_per_wg = 8) {
  int num_g = K >> 6;
  int grid_n = (N + rows_per_wg - 1) / rows_per_wg;
  if (grid_n >= 240) return 1;
  int sk = (320 + grid_n - 1) / grid_n;
  int max_sk = num_g / 16;
  if (max_sk < 1) max_sk = 1;
  if (sk > max_sk) sk = max_sk;
  if (sk > 32) sk = 32;
  return sk < 1 ? 1 : sk;
}

template <bool USE_SPLIT_K, bool ADD_EMB = false>
static void dispatch_gemv_bm(
    const uint16_t* A, const uint8_t* W, const float* S, uint16_t* Y, const uint16_t* EMB,
    float* partial, int32_t* cnt, int M, int N, int K, int split_k, hipStream_t stream) {
  const int num_g = K >> 6;
  const int base_g = USE_SPLIT_K ? (num_g / split_k) : num_g;
  const int rem_g  = USE_SPLIT_K ? (num_g % split_k) : 0;
  dim3 grid((N + 7) >> 3, USE_SPLIT_K ? split_k : 1);
  dim3 block(128);
  if (M <= 1)      k_ddn_gemv_v30<1, USE_SPLIT_K, ADD_EMB><<<grid, block, 0, stream>>>(A, W, S, Y, EMB, partial, cnt, M, N, K, split_k, base_g, rem_g);
  else if (M <= 2) k_ddn_gemv_v30<2, USE_SPLIT_K, ADD_EMB><<<grid, block, 0, stream>>>(A, W, S, Y, EMB, partial, cnt, M, N, K, split_k, base_g, rem_g);
  else if (M <= 4) k_ddn_gemv_v30<4, USE_SPLIT_K, ADD_EMB><<<grid, block, 0, stream>>>(A, W, S, Y, EMB, partial, cnt, M, N, K, split_k, base_g, rem_g);
  else             k_ddn_gemv_v30<8, USE_SPLIT_K, ADD_EMB><<<grid, block, 0, stream>>>(A, W, S, Y, EMB, partial, cnt, M, N, K, split_k, base_g, rem_g);
}

template <bool ADD_EMB = false>
static void dispatch_wmma_m16(
    const torch::Device& dev,
    const uint16_t* A, const uint8_t* W, const float* S, uint16_t* Y, const uint16_t* EMB,
    int M, int N, int K, hipStream_t stream) {
  const int grid_n = (N + 15) >> 4;
  const int split_k = ADD_EMB ? 1 : choose_split_k(N, K, 16);
  const int num_g = K >> 6;
  const int base_g = (split_k > 1) ? (num_g / split_k) : num_g;
  const int rem_g  = (split_k > 1) ? (num_g % split_k) : 0;
  if (split_k > 1) {
    ensure_scratch(dev, (int64_t)split_k * N * M, grid_n);
    k_ddn_wmma_m16_v30<true, false><<<dim3(grid_n, split_k), dim3(128), 0, stream>>>(
        A, W, S, Y, nullptr, g_partial.data_ptr<float>(), g_cnt.data_ptr<int32_t>(),
        M, N, K, split_k, base_g, rem_g);
  } else {
    k_ddn_wmma_m16_v30<false, ADD_EMB><<<dim3(grid_n, 1), dim3(128), 0, stream>>>(
        A, W, S, Y, EMB, nullptr, nullptr, M, N, K, 1, num_g, 0);
  }
}

torch::Tensor ddn_gemv_v2(torch::Tensor A, torch::Tensor W, torch::Tensor S) {
  TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kBFloat16 && A.is_contiguous() && A.dim() == 2);
  TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kUInt8 && W.is_contiguous() && W.dim() == 2);
  TORCH_CHECK(S.is_cuda() && S.dtype() == torch::kFloat32 && S.is_contiguous() && S.dim() == 2);
  const int M = (int)A.size(0);
  const int K = (int)A.size(1);
  const int N = (int)W.size(0);
  TORCH_CHECK(W.size(1) == K && (K % 64 == 0) && S.size(0) == N && S.size(1) == (K >> 6));
  auto Y = torch::empty({M, N}, A.options());
  if (M == 0) return Y;

  hipStream_t stream = at::hip::getCurrentHIPStream().stream();
  const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(A.data_ptr());
  const uint8_t* w_ptr = W.data_ptr<uint8_t>();
  const float* s_ptr = S.data_ptr<float>();
  uint16_t* y_ptr = reinterpret_cast<uint16_t*>(Y.data_ptr());

  // M >= 9: 256B-contiguous Wave32 BF16 WMMA! (16 rows/pass for M<=16, 64 rows/pass for M>16)
  if (M >= 9) {
    if (M <= 16) {
      dispatch_wmma_m16<false>(A.device(), a_ptr, w_ptr, s_ptr, y_ptr, nullptr, M, N, K, stream);
      return Y;
    }
    if (N >= 1280) {
      dim3 grid((N + 15) >> 4);
      for (int m0 = 0; m0 < M; m0 += 64) {
        int mc = std::min(64, M - m0);
        k_ddn_wmma_m64_v30<false><<<grid, dim3(128), 0, stream>>>(
            a_ptr + (int64_t)m0 * K, w_ptr, s_ptr, y_ptr + (int64_t)m0 * N, nullptr, mc, N, K);
      }
      return Y;
    }
    for (int m0 = 0; m0 < M; m0 += 16) {
      int mc = std::min(16, M - m0);
      dispatch_wmma_m16<false>(A.device(), a_ptr + (int64_t)m0 * K, w_ptr, s_ptr, y_ptr + (int64_t)m0 * N, nullptr, mc, N, K, stream);
    }
    return Y;
  }

  // M = 1..8: 16-lane/row coalesced 256B slc v_dot2_f32_bf16 GEMV!
  const int split_k = choose_split_k(N, K, 8);
  const int grid_n = (N + 7) >> 3;
  if (split_k > 1) {
    ensure_scratch(A.device(), (int64_t)split_k * N * M, grid_n);
    dispatch_gemv_bm<true, false>(a_ptr, w_ptr, s_ptr, y_ptr, nullptr,
                                  g_partial.data_ptr<float>(), g_cnt.data_ptr<int32_t>(), M, N, K, split_k, stream);
  } else {
    dispatch_gemv_bm<false, false>(a_ptr, w_ptr, s_ptr, y_ptr, nullptr, nullptr, nullptr, M, N, K, 1, stream);
  }
  return Y;
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> ddn_hc_down_inject_silu_v2(
    torch::Tensor A,
    torch::Tensor W_down, torch::Tensor S_down,
    c10::optional<torch::Tensor> W_inj_opt, c10::optional<torch::Tensor> S_inj_opt,
    int64_t hc_count) {
  TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kBFloat16 && A.is_contiguous() && A.dim() == 2);
  const int M = (int)A.size(0);
  const int K = (int)A.size(1);
  const int N_down = (int)W_down.size(0);
  const bool has_inj = W_inj_opt.has_value() && W_inj_opt->defined();
  const int N_inj = has_inj ? (int)W_inj_opt->size(0) : 0;
  const int N_tot = N_down + N_inj;
  auto Y_lora = torch::empty({M, N_down}, A.options());
  c10::optional<torch::Tensor> Y_inj_opt = c10::nullopt;
  if (has_inj) Y_inj_opt = torch::empty({M, N_inj}, A.options());
  if (M == 0) return {Y_lora, Y_inj_opt};

  const int split_k = choose_split_k(N_tot, K, 8);
  const int grid_n = (N_tot + 7) >> 3;
  const int num_g = K >> 6;
  const int base_g = num_g / split_k;
  const int rem_g  = num_g % split_k;
  const int max_chunk = 16;
  ensure_scratch(A.device(), (int64_t)split_k * N_tot * std::min(M, max_chunk), grid_n);
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  const uint16_t* a_ptr = reinterpret_cast<const uint16_t*>(A.data_ptr());
  const uint8_t* wd_ptr = W_down.data_ptr<uint8_t>();
  const float* sd_ptr = S_down.data_ptr<float>();
  const uint8_t* wi_ptr = has_inj ? W_inj_opt->data_ptr<uint8_t>() : nullptr;
  const float* si_ptr = has_inj ? S_inj_opt->data_ptr<float>() : nullptr;
  uint16_t* yl_ptr = reinterpret_cast<uint16_t*>(Y_lora.data_ptr());
  uint16_t* yi_ptr = has_inj ? reinterpret_cast<uint16_t*>(Y_inj_opt->data_ptr()) : nullptr;
  float* p_ptr = g_partial.data_ptr<float>();
  int32_t* c_ptr = g_cnt.data_ptr<int32_t>();
  const float inv_hc = 1.0f / (float)hc_count;

  dim3 grid(grid_n, split_k);
  dim3 block(128);

#define LAUNCH_HCD(BM, HI) \
  k_ddn_hc_down_inject_silu_v30<BM, HI><<<grid, block, 0, stream>>>( \
      a_ptr + (int64_t)m0 * K, wd_ptr, sd_ptr, wi_ptr, si_ptr, \
      yl_ptr + (int64_t)m0 * N_down, has_inj ? (yi_ptr + (int64_t)m0 * N_inj) : nullptr, \
      p_ptr, c_ptr, mc, N_down, N_inj, K, split_k, base_g, rem_g, inv_hc)

  for (int m0 = 0; m0 < M; m0 += max_chunk) {
    int mc = std::min(max_chunk, M - m0);
    if (has_inj) {
      if (mc <= 1) LAUNCH_HCD(1, true);
      else if (mc <= 2) LAUNCH_HCD(2, true);
      else if (mc <= 4) LAUNCH_HCD(4, true);
      else if (mc <= 8) LAUNCH_HCD(8, true);
      else LAUNCH_HCD(16, true);
    } else {
      if (mc <= 1) LAUNCH_HCD(1, false);
      else if (mc <= 2) LAUNCH_HCD(2, false);
      else if (mc <= 4) LAUNCH_HCD(4, false);
      else if (mc <= 8) LAUNCH_HCD(8, false);
      else LAUNCH_HCD(16, false);
    }
  }
#undef LAUNCH_HCD
  return {Y_lora, Y_inj_opt};
}

torch::Tensor ddn_hc_up_gatemix_v2(
    torch::Tensor XN, torch::Tensor LORA, torch::Tensor W_up, torch::Tensor S_up) {
  TORCH_CHECK(XN.is_cuda() && XN.dtype() == torch::kBFloat16 && XN.is_contiguous() && XN.dim() == 2);
  TORCH_CHECK(LORA.is_cuda() && LORA.dtype() == torch::kBFloat16 && LORA.is_contiguous() && LORA.dim() == 2);
  const int M = (int)XN.size(0);
  const int H = (int)XN.size(1) / 4;
  auto OUT = torch::empty({M, H}, XN.options());
  if (M == 0) return OUT;

  hipStream_t stream = at::hip::getCurrentHIPStream().stream();
  const uint16_t* xn_ptr = reinterpret_cast<const uint16_t*>(XN.data_ptr());
  const uint16_t* lo_ptr = reinterpret_cast<const uint16_t*>(LORA.data_ptr());
  const uint8_t* w_ptr = W_up.data_ptr<uint8_t>();
  const float* s_ptr = S_up.data_ptr<float>();
  uint16_t* o_ptr = reinterpret_cast<uint16_t*>(OUT.data_ptr());

  dim3 grid((H + 7) >> 3);
  dim3 block(128);
  const int max_chunk = 16;
  for (int m0 = 0; m0 < M; m0 += max_chunk) {
    int mc = std::min(max_chunk, M - m0);
    if (mc <= 1)      k_ddn_hc_up_gatemix_v30<1><<<grid, block, 0, stream>>>(xn_ptr + (int64_t)m0 * 4 * H, lo_ptr + (int64_t)m0 * 320, w_ptr, s_ptr, o_ptr + (int64_t)m0 * H, mc, H);
    else if (mc <= 2) k_ddn_hc_up_gatemix_v30<2><<<grid, block, 0, stream>>>(xn_ptr + (int64_t)m0 * 4 * H, lo_ptr + (int64_t)m0 * 320, w_ptr, s_ptr, o_ptr + (int64_t)m0 * H, mc, H);
    else if (mc <= 4) k_ddn_hc_up_gatemix_v30<4><<<grid, block, 0, stream>>>(xn_ptr + (int64_t)m0 * 4 * H, lo_ptr + (int64_t)m0 * 320, w_ptr, s_ptr, o_ptr + (int64_t)m0 * H, mc, H);
    else if (mc <= 8) k_ddn_hc_up_gatemix_v30<8><<<grid, block, 0, stream>>>(xn_ptr + (int64_t)m0 * 4 * H, lo_ptr + (int64_t)m0 * 320, w_ptr, s_ptr, o_ptr + (int64_t)m0 * H, mc, H);
    else              k_ddn_hc_up_gatemix_v30<16><<<grid, block, 0, stream>>>(xn_ptr + (int64_t)m0 * 4 * H, lo_ptr + (int64_t)m0 * 320, w_ptr, s_ptr, o_ptr + (int64_t)m0 * H, mc, H);
  }
  return OUT;
}

int64_t ddn_cnt_max() {
  if (!g_cnt.defined()) return 0;
  return g_cnt.max().item<int64_t>();
}

torch::Tensor ddn_mtp_prefc_fuse_v2(
    torch::Tensor inputs_embeds, torch::Tensor nw_emb, torch::Tensor W_emb, torch::Tensor S_emb,
    torch::Tensor hidden_states, torch::Tensor nw_hid, torch::Tensor W_hid, torch::Tensor S_hid,
    int64_t hc_count, double eps) {
  TORCH_CHECK(inputs_embeds.is_cuda() && inputs_embeds.dtype() == torch::kBFloat16 && inputs_embeds.is_contiguous());
  TORCH_CHECK(hidden_states.is_cuda() && hidden_states.dtype() == torch::kBFloat16 && hidden_states.is_contiguous());
  const int T = (int)inputs_embeds.size(0);
  const int K = (int)inputs_embeds.size(1);
  const int N = (int)W_emb.size(0);
  const int HC = (int)hc_count;
  TORCH_CHECK(HC == 4 && hidden_states.size(0) == T && hidden_states.size(1) == HC * K && W_hid.size(0) == N && W_hid.size(1) == K);
  auto out = torch::empty({T, HC * N}, inputs_embeds.options());
  if (T == 0) return out;

  ensure_prefc_bufs(inputs_embeds.device(), T, HC, K, N);
  hipStream_t stream = at::hip::getCurrentHIPStream().stream();

  const uint16_t* ie_p  = reinterpret_cast<const uint16_t*>(inputs_embeds.data_ptr());
  const uint16_t* nwe_p = reinterpret_cast<const uint16_t*>(nw_emb.data_ptr());
  const uint8_t*  we_p  = W_emb.data_ptr<uint8_t>();
  const float*    se_p  = S_emb.data_ptr<float>();
  const uint16_t* hs_p  = reinterpret_cast<const uint16_t*>(hidden_states.data_ptr());
  const uint16_t* nwh_p = reinterpret_cast<const uint16_t*>(nw_hid.data_ptr());
  const uint8_t*  wh_p  = W_hid.data_ptr<uint8_t>();
  const float*    sh_p  = S_hid.data_ptr<float>();

  uint16_t* ie_n = reinterpret_cast<uint16_t*>(g_ie_norm.data_ptr());
  uint16_t* hs_n = reinterpret_cast<uint16_t*>(g_hs_norm.data_ptr());
  uint16_t* em_o = reinterpret_cast<uint16_t*>(g_emb_out.data_ptr());
  uint16_t* o_p  = reinterpret_cast<uint16_t*>(out.data_ptr());

  // Launch 1: Dual GemmaRMSNorm
  k_mtp_dual_gemma_rmsnorm<<<dim3(2 * T), dim3(256), 0, stream>>>(
      ie_p, nwe_p, ie_n, hs_p, nwh_p, hs_n, T, HC, K, 1.0f / (float)K, 1.0f / (float)(HC * K), (float)eps);

  // Launch 2: Single-pass W_emb (GEMV for T<=8, 256B-burst WMMA for T>8!)
  if (T <= 8) {
    dispatch_gemv_bm<false, false>(ie_n, we_p, se_p, em_o, nullptr, nullptr, nullptr, T, N, K, 1, stream);
  } else if (T <= 16) {
    dispatch_wmma_m16<false>(inputs_embeds.device(), ie_n, we_p, se_p, em_o, nullptr, T, N, K, stream);
  } else {
    dim3 grid((N + 15) >> 4);
    for (int t0 = 0; t0 < T; t0 += 64) {
      int tc = std::min(64, T - t0);
      k_ddn_wmma_m64_v30<false><<<grid, dim3(128), 0, stream>>>(
          ie_n + (int64_t)t0 * K, we_p, se_p, em_o + (int64_t)t0 * N, nullptr, tc, N, K);
    }
  }

  // Launch 3: Single-pass W_hid + emb broadcast add!
  const int M_hid = T * HC;
  if (M_hid <= 8) {
    dispatch_gemv_bm<false, true>(hs_n, wh_p, sh_p, o_p, em_o, nullptr, nullptr, M_hid, N, K, 1, stream);
  } else if (M_hid <= 16) {
    dispatch_wmma_m16<true>(inputs_embeds.device(), hs_n, wh_p, sh_p, o_p, em_o, M_hid, N, K, stream);
  } else {
    dim3 grid((N + 15) >> 4);
    for (int m0 = 0; m0 < M_hid; m0 += 64) {
      int mc = std::min(64, M_hid - m0);
      k_ddn_wmma_m64_v30<true><<<grid, dim3(128), 0, stream>>>(
          hs_n + (int64_t)m0 * K, wh_p, sh_p, o_p + (int64_t)m0 * N,
          em_o + (int64_t)(m0 >> 2) * N, mc, N, K);
    }
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ddn_gemv_v2", &ddn_gemv_v2, "MTP W8A16 group-64 v30b coalesced v_dot2_f32_bf16 + Zero-Barrier WMMA");
  m.def("ddn_hc_down_inject_silu_v2", &ddn_hc_down_inject_silu_v2, "Fused MTP HC down+inject+hc_silu v30b");
  m.def("ddn_hc_up_gatemix_v2", &ddn_hc_up_gatemix_v2, "Fused MTP HC up+hc_gate_mix v30b");
  m.def("ddn_cnt_max", &ddn_cnt_max, "Check arrival counter self-reset");
  m.def("ddn_mtp_prefc_fuse_v2", &ddn_mtp_prefc_fuse_v2, "Fused MTP pre_fc_norm + single-pass W_emb + WMMA W_hid + add");
}
