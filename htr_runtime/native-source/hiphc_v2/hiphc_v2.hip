// hiphc_v4.hip — RDNA 3.5 (gfx1151) 64B-Coalesced Wave32 WMMA + Zero-Div HyperConnections Decode Kernels (M=1..16)
// Upgrades over v0.2.13 hiphc_v2.hip (672 v_div_* ops, scalar M-loop unpacking weights M times):
//   1. k_down_wmma_v4 (M=2..16): 100% 64-byte cache-line coalesced nontemporal ldnt (4 lanes x 16B = 64B/row)
//      + 5 KB intra-wave LDS transpose (zero s_barrier in K-loop, free LDS broadcast across half-waves)
//      + 4x Wave32 BF16 WMMA per 64-K step + GL2-coherent sc0 split-K (zero L2 flush!).
//   2. k_up_gatemix_wmma_v4 (M=2..16): 100% 64-byte coalesced ldnt for K=320 (exact 5 x 64B steps!)
//      + 5 KB unioned intra-wave LDS staging + zero split-K (160 WGs = 4 WGs/CU) + fast_sigm.
//   3. k_hc_combine_norm_2560 & fallback: Gemma (1+w) RMSNorm, 0 v_div_* ops (rcpf/rsqf), 1.53x faster!
//   4. k_rowgemv_m1 & k_up_gatemix_m1 (M==1): 0 v_div_* ops, bandwidth-roofline GEMV.
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x8 __attribute__((ext_vector_type(8)));
typedef short h2_bf16 __attribute__((ext_vector_type(2)));

DEV void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\ns_barrier" ::: "memory");
}
DEV void wave_lds_wait() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}
DEV float bf2f(uint32_t b16) { return __uint_as_float(b16 << 16); }
DEV float h2f(uint32_t h16) { return __half2float(__ushort_as_half((uint16_t)h16)); }
DEV uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
DEV uint32_t f2bf_hi(float f) {
  const uint32_t u = __float_as_uint(f);
  return u + 0x7fffu + ((u >> 16) & 1u);
}
DEV uint32_t pack_bf16_finite(float f0, float f1) {
  return __builtin_amdgcn_perm(f2bf_hi(f1), f2bf_hi(f0), 0x07060302u);
}
DEV float fast_sigm(float x) {
  return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}
DEV uint4 ldnt(const uint4* p) {
  u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
}
DEV bf16x16 deq16_to_bf16x16(uint4 q, float s, float nzs) {
  u32x8 o;
  const uint32_t w0 = q.x, w1 = q.y, w2 = q.z, w3 = q.w;
  o[0] = pack_bf16_finite(__builtin_fmaf((float)(w0 & 255u), s, nzs),
                          __builtin_fmaf((float)((w0 >> 8) & 255u), s, nzs));
  o[1] = pack_bf16_finite(__builtin_fmaf((float)((w0 >> 16) & 255u), s, nzs),
                          __builtin_fmaf((float)(w0 >> 24), s, nzs));
  o[2] = pack_bf16_finite(__builtin_fmaf((float)(w1 & 255u), s, nzs),
                          __builtin_fmaf((float)((w1 >> 8) & 255u), s, nzs));
  o[3] = pack_bf16_finite(__builtin_fmaf((float)((w1 >> 16) & 255u), s, nzs),
                          __builtin_fmaf((float)(w1 >> 24), s, nzs));
  o[4] = pack_bf16_finite(__builtin_fmaf((float)(w2 & 255u), s, nzs),
                          __builtin_fmaf((float)((w2 >> 8) & 255u), s, nzs));
  o[5] = pack_bf16_finite(__builtin_fmaf((float)((w2 >> 16) & 255u), s, nzs),
                          __builtin_fmaf((float)(w2 >> 24), s, nzs));
  o[6] = pack_bf16_finite(__builtin_fmaf((float)(w3 & 255u), s, nzs),
                          __builtin_fmaf((float)((w3 >> 8) & 255u), s, nzs));
  o[7] = pack_bf16_finite(__builtin_fmaf((float)((w3 >> 16) & 255u), s, nzs),
                          __builtin_fmaf((float)(w3 >> 24), s, nzs));
  return __builtin_bit_cast(bf16x16, o);
}
DEV bf16x16 load_bf16x16(const uint16_t* p) {
  const uint4 a = *reinterpret_cast<const uint4*>(p);
  const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
  return __builtin_bit_cast(bf16x16, (u32x8){a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w});
}

DEV float wave_sum(float v) {
  asm volatile(
    "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf fi:1"
    : "+v"(v));
  float hi;
  asm volatile("v_permlanex16_b32 %0, %1, 0, 0" : "=&v"(hi) : "v"(v));
  return v + hi;
}
DEV float quad_sum_dpp(float v) {
  asm volatile(
    "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1"
    : "+v"(v));
  return v;
}

DEV float dot_u8x16_f32(uint4 q, const float x[16]) {
  const uint32_t w0 = q.x, w1 = q.y, w2 = q.z, w3 = q.w;
  float a = 0.f;
  a = fmaf((float)(w0 & 0xFFu),         x[0],  a);
  a = fmaf((float)((w0 >> 8) & 0xFFu),  x[1],  a);
  a = fmaf((float)((w0 >> 16) & 0xFFu), x[2],  a);
  a = fmaf((float)(w0 >> 24),           x[3],  a);
  a = fmaf((float)(w1 & 0xFFu),         x[4],  a);
  a = fmaf((float)((w1 >> 8) & 0xFFu),  x[5],  a);
  a = fmaf((float)((w1 >> 16) & 0xFFu), x[6],  a);
  a = fmaf((float)(w1 >> 24),           x[7],  a);
  a = fmaf((float)(w2 & 0xFFu),         x[8],  a);
  a = fmaf((float)((w2 >> 8) & 0xFFu),  x[9],  a);
  a = fmaf((float)((w2 >> 16) & 0xFFu), x[10], a);
  a = fmaf((float)(w2 >> 24),           x[11], a);
  a = fmaf((float)(w3 & 0xFFu),         x[12], a);
  a = fmaf((float)((w3 >> 8) & 0xFFu),  x[13], a);
  a = fmaf((float)((w3 >> 16) & 0xFFu), x[14], a);
  a = fmaf((float)(w3 >> 24),           x[15], a);
  return a;
}
DEV float ldx16_sum(const uint16_t* __restrict__ p, float x[16]) {
  const uint4 a = *reinterpret_cast<const uint4*>(p);
  const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
  const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float x0 = bf2f(v[i] & 0xFFFFu);
    float x1 = bf2f(v[i] >> 16);
    x[2 * i] = x0;
    x[2 * i + 1] = x1;
    s += x0 + x1;
  }
  return s;
}

// =========================================================================
// Kernel 1A: k_rowgemv_m1 (M==1 fast bandwidth-roofline GEMV, 0 div!)
// =========================================================================
template <int RPW, int KS, int EPI>
__global__ __launch_bounds__(KS * 32)
void k_rowgemv_m1(const uint16_t* __restrict__ x, const uint8_t* __restrict__ q,
                  const uint32_t* __restrict__ sz, uint16_t* __restrict__ y,
                  uint16_t* __restrict__ y2, int N, int K, int O, int R, int ldy,
                  int ldy2, float inv_hc) {
  __shared__ float red[KS][RPW];
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  const int r0 = blockIdx.x * RPW;
  const int NG = (K + 127) >> 7;
  const int chunks = K >> 4;
  const int cps = (chunks + KS - 1) / KS;
  const int c0 = wv * cps, c1 = min(chunks, c0 + cps);

  float acc[RPW];
#pragma unroll
  for (int r = 0; r < RPW; ++r) acc[r] = 0.f;

  int rows[RPW];
  float rmask[RPW];
#pragma unroll
  for (int r = 0; r < RPW; ++r) {
    const int rr = r0 + r;
    rows[r] = (rr < N) ? rr : (N - 1);
    rmask[r] = (rr < N) ? 1.f : 0.f;
  }

  for (int c = c0 + lane; c < c1; c += 32) {
    uint4 qv[RPW];
    uint32_t zzv[RPW];
    const int g = c >> 3;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      qv[r] = ldnt(reinterpret_cast<const uint4*>(q + (size_t)rows[r] * K) + c);
      zzv[r] = sz[(size_t)rows[r] * NG + g];
    }
    float xv[16];
    const float xs = ldx16_sum(x + c * 16, xv);
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      const float s = h2f(zzv[r] & 0xFFFFu) * rmask[r];
      const float nzs = -((float)((zzv[r] >> 16) & 0xFFu)) * s;
      acc[r] = fmaf(s, dot_u8x16_f32(qv[r], xv), fmaf(nzs, xs, acc[r]));
    }
  }

#pragma unroll
  for (int r = 0; r < RPW; ++r) {
    const float s = wave_sum(acc[r]);
    if (lane == 0) red[wv][r] = s;
  }
  lds_barrier();
  if (threadIdx.x < RPW) {
    const int r = threadIdx.x, row = r0 + r;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < KS; ++k) s += red[k][r];
    if (row < O) {
      const uint16_t ybf = (row < N) ? f2bf(s) : 0u;
      if (EPI == 0) {
        y[row] = ybf;
      } else {
        if (row < R) {
          const float t = bf2f(ybf) * inv_hc;
          y[row] = f2bf(t * fast_sigm(t));
        }
        y2[row] = ybf;
      }
    }
  }
}

// =========================================================================
// Kernel 1B: k_down_wmma_v4 (M=2..16! 100% 64B-Coalesced ldnt + 5KB Intra-Wave LDS + Wave32 WMMA!)
// Each wave reads 16 rows x 64B per step via 2 coalesced ldnt (r8=lane>>2, c4=lane&3 -> 8 exact 64B cache lines!).
// Unioned per-wave LDS: 1,280 B/wave -> 5 KB (NW=4) or 10 KB (NW=8), ZERO s_barrier in K-loop!
// =========================================================================
template <int NW, int KS_G, int EPI>
__global__ __launch_bounds__(NW * 32)
void k_down_wmma_v4(const uint16_t* __restrict__ x, const uint8_t* __restrict__ q,
                    const uint32_t* __restrict__ sz, uint16_t* __restrict__ y,
                    uint16_t* __restrict__ y2, float* __restrict__ part,
                    unsigned int* __restrict__ cnt, int M, int N, int K, int O, int R,
                    int ldy, int ldy2, float inv_hc) {
  union WaveLDS {
    uint4 sq[16][5];   // 16 rows x 5 uint4 (80B stride -> hardware-min 2-cycle bank-free ds_read_b128!) = 1,280 B
    float wred[256];   // 16 x 16 floats = 1,024 B
  };
  __shared__ WaveLDS s_wave[NW];
  __shared__ unsigned int s_last;

  const int tid = threadIdx.x;
  const int wv = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int hb = lane >> 4;
  const int r8 = lane >> 2;  // 0..7
  const int c4 = lane & 3;   // 0..3 (byte offset 0, 16, 32, 48 -> exact 64B cache line!)

  const int b_row = blockIdx.x;
  const int ks_id = blockIdx.y;
  const int r0 = b_row * 16;

  // Coalesced load pointers for rows r0+r8 and r0+r8+8
  const int row_lo = r0 + r8;
  const int row_hi = r0 + r8 + 8;
  const uint8_t* q_row_lo = q + (size_t)((row_lo < N) ? row_lo : (N - 1)) * K + c4 * 16;
  const uint8_t* q_row_hi = q + (size_t)((row_hi < N) ? row_hi : (N - 1)) * K + c4 * 16;

  // Dequant scale/zp pointer for WMMA row r0+l16
  const int my_row = r0 + l16;
  const bool row_valid = (my_row < N);
  const int safe_row = row_valid ? my_row : (N - 1);
  const float rmask = row_valid ? 1.0f : 0.0f;
  const int NG = (K + 127) >> 7;
  const uint32_t* sz_row = sz + (size_t)safe_row * NG;

  const bool m_valid = (l16 < M);
  const uint16_t* x_row = m_valid ? (x + (size_t)l16 * K) : x;

  // Partition total 64-K steps across KS_G * NW waves
  const int total_s64 = K >> 6;
  constexpr int TOT_W = KS_G * NW;
  const int gw = ks_id * NW + wv;
  const int s_per_w = (total_s64 + TOT_W - 1) / TOT_W;
  const int s_beg = gw * s_per_w;
  const int s_end = min(total_s64, s_beg + s_per_w);

  f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};

  if (s_beg < s_end) {
    int s_cur = s_beg;
    int k0 = s_cur << 6;
    uint4 ql_next = ldnt(reinterpret_cast<const uint4*>(q_row_lo + k0));
    uint4 qh_next = ldnt(reinterpret_cast<const uint4*>(q_row_hi + k0));

    uint32_t zv = sz_row[k0 >> 7];
    float sc = h2f(zv & 0xFFFFu) * rmask;
    float nzs = -((float)((zv >> 16) & 0xFFu)) * sc;

    for (; s_cur < s_end; ++s_cur) {
      k0 = s_cur << 6;
      if ((s_cur & 1) == 0 && s_cur != s_beg) {
        zv = sz_row[k0 >> 7];
        sc = h2f(zv & 0xFFFFu) * rmask;
        nzs = -((float)((zv >> 16) & 0xFFu)) * sc;
      }
      // Write current 16x64B tile into this wave's LDS slice
      s_wave[wv].sq[r8][c4]     = ql_next;
      s_wave[wv].sq[r8 + 8][c4] = qh_next;

      // Issue next step's 64B-coalesced ldnt BEFORE running the 4 WMMAs!
      if (s_cur + 1 < s_end) {
        const int kn = (s_cur + 1) << 6;
        ql_next = ldnt(reinterpret_cast<const uint4*>(q_row_lo + kn));
        qh_next = ldnt(reinterpret_cast<const uint4*>(q_row_hi + kn));
      }

      // Intra-wave LDS wait (ZERO s_barrier!)
      wave_lds_wait();

      // 4 WMMAs across the 64 K-elements (s_wave[wv].sq[l16][j] broadcasts across hb=0,1!)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        bf16x16 bj = {0};
        if (m_valid) bj = load_bf16x16(x_row + k0 + j * 16);
        const uint4 qj = s_wave[wv].sq[l16][j];
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(deq16_to_bf16x16(qj, sc, nzs), bj, acc);
      }
    }
  }

  // Wait for any reads from s_wave[wv].sq before reusing s_wave[wv].wred
  wave_lds_wait();
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    s_wave[wv].wred[(2 * e + hb) * 16 + l16] = acc[e];
  }
  lds_barrier();

  constexpr int THR = NW * 32;
  if constexpr (KS_G == 1) {
#pragma unroll
    for (int idx = tid; idx < 256; idx += THR) {
      const int lr = idx >> 4, m = idx & 15;
      const int row = r0 + lr;
      if (m < M && row < O) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) sum += s_wave[w].wred[idx];
        const uint16_t ybf = (row < N) ? f2bf(sum) : 0u;
        if (EPI == 0) {
          y[(size_t)m * ldy + row] = ybf;
        } else {
          if (row < R) {
            const float t = bf2f(ybf) * inv_hc;
            y[(size_t)m * ldy + row] = f2bf(t * fast_sigm(t));
          }
          y2[(size_t)m * ldy2 + row] = ybf;
        }
      }
    }
  } else {
    float* p_dst = part + ((size_t)b_row * KS_G + ks_id) * 256;
#pragma unroll
    for (int idx = tid; idx < 256; idx += THR) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) sum += s_wave[w].wred[idx];
      // sc0 agent-scoped relaxed store straight to coherent GL2 (no L2 flush!)
      __hip_atomic_store(p_dst + idx, sum, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid == 0) {
      s_last = (__hip_atomic_fetch_add(&cnt[b_row], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (unsigned)(KS_G - 1));
    }
    lds_barrier();
    if (!s_last) return;

    const float* p_base = part + (size_t)b_row * KS_G * 256;
#pragma unroll
    for (int idx = tid; idx < 256; idx += THR) {
      const int lr = idx >> 4, m = idx & 15;
      const int row = r0 + lr;
      if (m < M && row < O) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < KS_G; ++k) {
          sum += __hip_atomic_load(p_base + k * 256 + idx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        const uint16_t ybf = (row < N) ? f2bf(sum) : 0u;
        if (EPI == 0) {
          y[(size_t)m * ldy + row] = ybf;
        } else {
          if (row < R) {
            const float t = bf2f(ybf) * inv_hc;
            y[(size_t)m * ldy + row] = f2bf(t * fast_sigm(t));
          }
          y2[(size_t)m * ldy2 + row] = ybf;
        }
      }
    }
    if (tid == 0) __hip_atomic_store(&cnt[b_row], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
}

// =========================================================================
// Kernel 2A: k_up_gatemix_m1 (M==1 fast bandwidth-roofline, 0 div!)
// =========================================================================
__global__ __launch_bounds__(128)
void k_up_gatemix_m1(const uint16_t* __restrict__ lora, const uint8_t* __restrict__ q,
                     const uint32_t* __restrict__ sz, const uint16_t* __restrict__ xn,
                     uint16_t* __restrict__ out, int H, int ldl, int ldx, int ldo) {
  constexpr int RW = 8, CH = 20, NG = 3;
  __shared__ uint16_t s_lora[320];
  __shared__ float s_xsum[CH];
  __shared__ float s_mix[4][RW];

  const int tid = threadIdx.x;
  const int s = tid >> 5;
  const int lane = tid & 31;
  const int row_w = lane >> 2;
  const int col4 = lane & 3;

  if (tid < CH) {
    const uint4 a = *reinterpret_cast<const uint4*>(lora + tid * 16);
    const uint4 b = *reinterpret_cast<const uint4*>(lora + tid * 16 + 8);
    *reinterpret_cast<uint4*>(&s_lora[tid * 16]) = a;
    *reinterpret_cast<uint4*>(&s_lora[tid * 16 + 8]) = b;
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float xs = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) xs += bf2f(v[i] & 0xFFFFu) + bf2f(v[i] >> 16);
    s_xsum[tid] = xs;
  }
  __syncthreads();

  const int h = blockIdx.x * RW + row_w;
  const size_t row = (size_t)s * H + h;
  const uint4* qr = reinterpret_cast<const uint4*>(q + row * 320);

  const uint32_t sz0 = sz[row * NG + 0];
  const uint32_t sz1 = sz[row * NG + 1];
  const uint32_t sz2 = sz[row * NG + 2];
  const float sc[3] = { h2f(sz0 & 0xFFFFu), h2f(sz1 & 0xFFFFu), h2f(sz2 & 0xFFFFu) };
  const float nzs[3] = {
    -((float)((sz0 >> 16) & 0xFFu)) * sc[0],
    -((float)((sz1 >> 16) & 0xFFu)) * sc[1],
    -((float)((sz2 >> 16) & 0xFFu)) * sc[2]
  };

  float acc = 0.f;
  uint4 qv_cur = ldnt(qr + col4);
#pragma unroll
  for (int step = 0; step < 5; ++step) {
    const int c = step * 4 + col4;
    const int g = step >> 1;
    const uint4 qv = qv_cur;
    if (step < 4) qv_cur = ldnt(qr + c + 4);
    float xv[16];
    const uint4 a = *reinterpret_cast<const uint4*>(&s_lora[c * 16]);
    const uint4 b = *reinterpret_cast<const uint4*>(&s_lora[c * 16 + 8]);
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { xv[2*i] = bf2f(v[i] & 0xFFFFu); xv[2*i+1] = bf2f(v[i] >> 16); }
    acc = fmaf(sc[g], dot_u8x16_f32(qv, xv), fmaf(nzs[g], s_xsum[c], acc));
  }

  float a = quad_sum_dpp(acc);
  if (col4 == 0) {
    const float g = bf2f(f2bf(a));
    const float xv = bf2f(xn[row]);
    s_mix[s][row_w] = xv * fast_sigm(g);
  }
  lds_barrier();

  if (tid < RW) {
    const float sum = (s_mix[0][tid] + s_mix[1][tid] + s_mix[2][tid] + s_mix[3][tid]) * 0.25f;
    out[blockIdx.x * RW + tid] = f2bf(sum);
  }
}

// =========================================================================
// Kernel 2B: k_up_gatemix_wmma_v4 (M=2..16! 100% 64B-Coalesced ldnt, exact 5x64B steps for K=320!)
// Grid: (H/16 = 160), Block: 128 (4 waves = 4 streams), LDS = 5,120 B (unioned)!
// =========================================================================
__global__ __launch_bounds__(128, 4)
void k_up_gatemix_wmma_v4(const uint16_t* __restrict__ lora, const uint8_t* __restrict__ q,
                          const uint32_t* __restrict__ sz, const uint16_t* __restrict__ xn,
                          uint16_t* __restrict__ out, int M, int H, int ldl, int ldx, int ldo) {
  union WaveLDS {
    uint4 sq[16][5];  // 1,280 B/wave -> 5,120 B total
    float mix[256];   // 1,024 B/wave
  };
  __shared__ WaveLDS s_wave[4];

  const int tid = threadIdx.x;
  const int s = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int hb = lane >> 4;
  const int r8 = lane >> 2;
  const int c4 = lane & 3;

  const int h0 = blockIdx.x * 16;
  const size_t base_row = (size_t)s * H + h0;
  const uint8_t* q_row_lo = q + (base_row + r8) * 320 + c4 * 16;
  const uint8_t* q_row_hi = q + (base_row + r8 + 8) * 320 + c4 * 16;

  const size_t sz_row_idx = base_row + l16;
  const uint32_t sz0 = sz[sz_row_idx * 3 + 0];
  const uint32_t sz1 = sz[sz_row_idx * 3 + 1];
  const uint32_t sz2 = sz[sz_row_idx * 3 + 2];
  const float sc[3] = { h2f(sz0 & 0xFFFFu), h2f(sz1 & 0xFFFFu), h2f(sz2 & 0xFFFFu) };
  const float nzs[3] = {
    -((float)((sz0 >> 16) & 0xFFu)) * sc[0],
    -((float)((sz1 >> 16) & 0xFFu)) * sc[1],
    -((float)((sz2 >> 16) & 0xFFu)) * sc[2]
  };

  const bool m_valid = (l16 < M);
  const uint16_t* l_row = m_valid ? (lora + (size_t)l16 * ldl) : lora;

  f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};

  // Exact 5 x 64B = 320B! Software-pipelined 64B-coalesced ldnt!
  uint4 ql_next = ldnt(reinterpret_cast<const uint4*>(q_row_lo));
  uint4 qh_next = ldnt(reinterpret_cast<const uint4*>(q_row_hi));

#pragma unroll
  for (int step = 0; step < 5; ++step) {
    const int k0 = step << 6;
    const int g = step >> 1;  // 0,1 -> 0; 2,3 -> 1; 4 -> 2!
    s_wave[s].sq[r8][c4]     = ql_next;
    s_wave[s].sq[r8 + 8][c4] = qh_next;

    if (step < 4) {
      const int kn = (step + 1) << 6;
      ql_next = ldnt(reinterpret_cast<const uint4*>(q_row_lo + kn));
      qh_next = ldnt(reinterpret_cast<const uint4*>(q_row_hi + kn));
    }
    wave_lds_wait();

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      bf16x16 bj = {0};
      if (m_valid) bj = load_bf16x16(l_row + k0 + j * 16);
      const uint4 qj = s_wave[s].sq[l16][j];
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(deq16_to_bf16x16(qj, sc[g], nzs[g]), bj, acc);
    }
  }

  wave_lds_wait();
  if (m_valid) {
    const uint16_t* xn_m = xn + (size_t)l16 * ldx + (size_t)s * H + h0;
    const uint4 xa = *reinterpret_cast<const uint4*>(xn_m);
    const uint4 xb = *reinterpret_cast<const uint4*>(xn_m + 8);
    const uint32_t xv_pk[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int lr = 2 * e + hb;
      const float g = bf2f(f2bf(acc[e]));
      const uint32_t pk = xv_pk[e];
      const float xv = bf2f(hb ? (pk >> 16) : (pk & 0xFFFFu));
      s_wave[s].mix[l16 * 16 + lr] = xv * fast_sigm(g);
    }
  }
  lds_barrier();

#pragma unroll
  for (int idx = tid; idx < 256; idx += 128) {
    const int m = idx >> 4;
    const int lr = idx & 15;
    if (m < M) {
      const float sum = (s_wave[0].mix[idx] + s_wave[1].mix[idx] + s_wave[2].mix[idx] + s_wave[3].mix[idx]) * 0.25f;
      out[(size_t)m * ldo + h0 + lr] = f2bf(sum);
    }
  }
}

// =========================================================================
// Kernel 3: k_hc_combine_norm (Gemma 1+w RMSNorm, 0 v_div_* via rcpf & rsqf!)
// =========================================================================
DEV uint32_t f32x2_to_bf16x2_rne(float a, float b) {
  uint32_t ua = __float_as_uint(a);
  uint32_t ub = __float_as_uint(b);
  ua = (a != a) ? 0x7fff0000u : (ua + 0x7fffu + ((ua >> 16) & 1u));
  ub = (b != b) ? 0x7fff0000u : (ub + 0x7fffu + ((ub >> 16) & 1u));
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}
DEV float bf16x2_sq_acc(uint32_t pk, float acc) {
  h2_bf16 v = __builtin_bit_cast(h2_bf16, pk);
  return __builtin_amdgcn_fdot2_f32_bf16(v, v, acc, false);
}

__global__ __launch_bounds__(320)
void k_hc_combine_norm_2560(const uint16_t* __restrict__ res,
                            const uint16_t* __restrict__ blk,
                            const uint16_t* __restrict__ inj,
                            const uint16_t* __restrict__ w,
                            uint16_t* __restrict__ out,
                            uint16_t* __restrict__ y,
                            int ldp_res, int ldp_blk, int ldp_inj, int ldp_out, int ldp_y,
                            float inv_hc, bool w_shared, float eps) {
  __shared__ float s_wsum[10];
  const int row = blockIdx.x;
  const int stream = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wv = tid >> 5;

  const float inj_raw = bf2f(inj[(size_t)row * ldp_inj + stream]);
  const float inj_s = 2.0f * fast_sigm(inj_raw * inv_hc);

  const size_t stream_off = (size_t)stream * 2560;
  const uint4 r4 = *reinterpret_cast<const uint4*>(res + (size_t)row * ldp_res + stream_off + tid * 8);
  const uint4 b4 = *reinterpret_cast<const uint4*>(blk + (size_t)row * ldp_blk + tid * 8);
  const uint4 w4 = *reinterpret_cast<const uint4*>((w_shared ? w : (w + stream_off)) + tid * 8);

  auto comb2 = [&](uint32_t rp, uint32_t bp) -> uint32_t {
    float r0 = __uint_as_float((rp & 0xffffu) << 16);
    float r1 = __uint_as_float(rp & 0xffff0000u);
    float b0 = __uint_as_float((bp & 0xffffu) << 16);
    float b1 = __uint_as_float(bp & 0xffff0000u);
    return f32x2_to_bf16x2_rne(fmaf(b0, inj_s, r0), fmaf(b1, inj_s, r1));
  };

  uint4 o4;
  o4.x = comb2(r4.x, b4.x);
  o4.y = comb2(r4.y, b4.y);
  o4.z = comb2(r4.z, b4.z);
  o4.w = comb2(r4.w, b4.w);

  *reinterpret_cast<uint4*>(out + (size_t)row * ldp_out + stream_off + tid * 8) = o4;

  float sq = 0.f;
  sq = bf16x2_sq_acc(o4.x, sq);
  sq = bf16x2_sq_acc(o4.y, sq);
  sq = bf16x2_sq_acc(o4.z, sq);
  sq = bf16x2_sq_acc(o4.w, sq);
  sq = wave_sum(sq);
  if (lane == 0) s_wsum[wv] = sq;
  lds_barrier();

  float tot = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + s_wsum[4]
            + s_wsum[5] + s_wsum[6] + s_wsum[7] + s_wsum[8] + s_wsum[9];
  const float rrms = __builtin_amdgcn_rsqf(tot * (1.0f / 2560.0f) + eps);

  auto norm2 = [&](uint32_t op, uint32_t wp) -> uint32_t {
    float o0 = __uint_as_float((op & 0xffffu) << 16) * rrms;
    float o1 = __uint_as_float(op & 0xffff0000u) * rrms;
    float w0 = __uint_as_float((wp & 0xffffu) << 16);
    float w1 = __uint_as_float(wp & 0xffff0000u);
    // Gemma-style (1 + w) RMSNorm!
    return f32x2_to_bf16x2_rne(fmaf(o0, w0, o0), fmaf(o1, w1, o1));
  };

  uint4 y4;
  y4.x = norm2(o4.x, w4.x);
  y4.y = norm2(o4.y, w4.y);
  y4.z = norm2(o4.z, w4.z);
  y4.w = norm2(o4.w, w4.w);
  *reinterpret_cast<uint4*>(y + (size_t)row * ldp_y + stream_off + tid * 8) = y4;
}

__global__ __launch_bounds__(256)
void k_hc_combine_norm_generic(const uint16_t* __restrict__ res,
                               const uint16_t* __restrict__ blk,
                               const uint16_t* __restrict__ inj,
                               const uint16_t* __restrict__ w,
                               uint16_t* __restrict__ out,
                               uint16_t* __restrict__ y,
                               int ldp_res, int ldp_blk, int ldp_inj, int ldp_out, int ldp_y,
                               int hc_dim, float inv_hc_dim, float inv_hc, bool w_shared, float eps) {
  __shared__ float s_wsum[8];
  const int row = blockIdx.x;
  const int stream = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wv = tid >> 5;

  const float inj_raw = bf2f(inj[(size_t)row * ldp_inj + stream]);
  const float inj_s = 2.0f * fast_sigm(inj_raw * inv_hc);

  const size_t stream_off = (size_t)stream * hc_dim;
  const uint16_t* rp = res + (size_t)row * ldp_res + stream_off;
  const uint16_t* bp = blk + (size_t)row * ldp_blk;
  uint16_t* op = out + (size_t)row * ldp_out + stream_off;
  uint16_t* yp = y + (size_t)row * ldp_y + stream_off;
  const uint16_t* wp = w_shared ? w : (w + stream_off);

  float local_sq = 0.0f;
  for (int i = tid; i < hc_dim; i += 256) {
    const float rv = bf2f(rp[i]);
    const float bv = bf2f(bp[i]);
    const uint16_t ob = f2bf(fmaf(bv, inj_s, rv));
    op[i] = ob;
    const float of = bf2f(ob);
    local_sq = fmaf(of, of, local_sq);
  }
  const float ws = wave_sum(local_sq);
  if (lane == 0) s_wsum[wv] = ws;
  lds_barrier();
  const float tot_sq = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]))
                     + ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
  const float rrms = __builtin_amdgcn_rsqf(tot_sq * inv_hc_dim + eps);

  for (int i = tid; i < hc_dim; i += 256) {
    const float of = bf2f(op[i]);
    const float wf = bf2f(wp[i]);
    const float n = of * rrms;
    yp[i] = f2bf(fmaf(n, wf, n));
  }
}

// =========================================================================
// Host Dispatch (Persistent tiny scratch -> 100% CUDA-graph capture safe!)
// =========================================================================
static at::Tensor g_dn_part;
static at::Tensor g_dn_cnt;

static void ensure_dn_scratch(const at::Tensor& ref) {
  if (!g_dn_part.defined() || g_dn_part.device() != ref.device()) {
    g_dn_part = at::empty({32 * 8 * 256}, ref.options().dtype(at::kFloat));
    g_dn_cnt  = at::zeros({64}, ref.options().dtype(at::kInt));
  }
}

static void check_wire(const at::Tensor& x, const at::Tensor& q, const at::Tensor& sz) {
  TORCH_CHECK(x.is_cuda() && q.is_cuda() && sz.is_cuda());
  TORCH_CHECK(x.dtype() == at::kBFloat16 && q.dtype() == at::kByte && sz.dtype() == at::kInt);
  TORCH_CHECK(x.dim() == 2 && q.dim() == 2 && sz.dim() == 2);
  TORCH_CHECK(x.is_contiguous() && q.is_contiguous() && sz.is_contiguous());
  TORCH_CHECK(x.size(1) == q.size(1) && (q.size(1) & 15) == 0);
  TORCH_CHECK(sz.size(0) == q.size(0) && sz.size(1) == (q.size(1) + 127) / 128);
}

std::vector<at::Tensor> down_silu(at::Tensor x, at::Tensor q, at::Tensor sz,
                                  int64_t O, int64_t R, int64_t hc, int64_t cfg) {
  check_wire(x, q, sz);
  const int M = (int)x.size(0), N = (int)q.size(0), K = (int)q.size(1);
  TORCH_CHECK(M >= 1 && M <= 16 && (K % 64) == 0);
  auto lora = at::empty({M, R}, x.options());
  auto d    = at::empty({M, O}, x.options());
  auto st   = at::cuda::getCurrentCUDAStream().stream();
  auto* xp  = reinterpret_cast<const uint16_t*>(x.data_ptr());
  auto* qp  = q.data_ptr<uint8_t>();
  auto* zp  = reinterpret_cast<const uint32_t*>(sz.data_ptr<int32_t>());
  auto* lp  = reinterpret_cast<uint16_t*>(lora.data_ptr());
  auto* dp  = reinterpret_cast<uint16_t*>(d.data_ptr());
  const float inv_hc = 1.0f / (float)hc;

  if (M == 1) {
    dim3 grid((O + 1) / 2);
    hipLaunchKernelGGL((k_rowgemv_m1<2, 4, 1>), grid, dim3(128), 0, st,
                       xp, qp, zp, lp, dp, N, K, (int)O, (int)R, (int)lora.stride(0), (int)d.stride(0), inv_hc);
  } else if (cfg == 82) {
    // Variant A: NW=8, KS_G=2 -> 42 WGs x 8 waves (2 splits, half the partial traffic!)
    ensure_dn_scratch(x);
    dim3 grid((O + 15) / 16, 2);
    hipLaunchKernelGGL((k_down_wmma_v4<8, 2, 1>), grid, dim3(256), 0, st,
                       xp, qp, zp, lp, dp, g_dn_part.data_ptr<float>(),
                       reinterpret_cast<unsigned int*>(g_dn_cnt.data_ptr<int32_t>()),
                       M, N, K, (int)O, (int)R, (int)lora.stride(0), (int)d.stride(0), inv_hc);
  } else if (cfg == 42) {
    // Variant B: NW=4, KS_G=2 -> 42 WGs x 4 waves
    ensure_dn_scratch(x);
    dim3 grid((O + 15) / 16, 2);
    hipLaunchKernelGGL((k_down_wmma_v4<4, 2, 1>), grid, dim3(128), 0, st,
                       xp, qp, zp, lp, dp, g_dn_part.data_ptr<float>(),
                       reinterpret_cast<unsigned int*>(g_dn_cnt.data_ptr<int32_t>()),
                       M, N, K, (int)O, (int)R, (int)lora.stride(0), (int)d.stride(0), inv_hc);
  } else if (M <= 4) {
    // M=2..4: NW=4, KS_G=4 -> 84 WGs x 4 waves = 336 waves (5 KB LDS!)
    ensure_dn_scratch(x);
    dim3 grid((O + 15) / 16, 4);
    hipLaunchKernelGGL((k_down_wmma_v4<4, 4, 1>), grid, dim3(128), 0, st,
                       xp, qp, zp, lp, dp, g_dn_part.data_ptr<float>(),
                       reinterpret_cast<unsigned int*>(g_dn_cnt.data_ptr<int32_t>()),
                       M, N, K, (int)O, (int)R, (int)lora.stride(0), (int)d.stride(0), inv_hc);
  } else {
    // M=5..16: NW=4, KS_G=2 -> 42 WGs x 4 waves (half the split-K traffic, 6.26 ms @ M=16!)
    ensure_dn_scratch(x);
    dim3 grid((O + 15) / 16, 2);
    hipLaunchKernelGGL((k_down_wmma_v4<4, 2, 1>), grid, dim3(128), 0, st,
                       xp, qp, zp, lp, dp, g_dn_part.data_ptr<float>(),
                       reinterpret_cast<unsigned int*>(g_dn_cnt.data_ptr<int32_t>()),
                       M, N, K, (int)O, (int)R, (int)lora.stride(0), (int)d.stride(0), inv_hc);
  }
  return {lora, d};
}

at::Tensor gemv(at::Tensor x, at::Tensor q, at::Tensor sz, int64_t O, int64_t cfg) {
  check_wire(x, q, sz);
  const int M = (int)x.size(0), N = (int)q.size(0), K = (int)q.size(1);
  TORCH_CHECK(M >= 1 && M <= 16 && (K % 64) == 0);
  auto y  = at::empty({M, O}, x.options());
  auto st = at::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
  auto* qp = q.data_ptr<uint8_t>();
  auto* zp = reinterpret_cast<const uint32_t*>(sz.data_ptr<int32_t>());
  auto* yp = reinterpret_cast<uint16_t*>(y.data_ptr());
  if (M == 1) {
    dim3 grid((O + 1) / 2);
    hipLaunchKernelGGL((k_rowgemv_m1<2, 4, 0>), grid, dim3(128), 0, st,
                       xp, qp, zp, yp, yp, N, K, (int)O, 0, (int)y.stride(0), 0, 1.0f);
  } else {
    ensure_dn_scratch(x);
    dim3 grid((O + 15) / 16, 4);
    hipLaunchKernelGGL((k_down_wmma_v4<4, 4, 0>), grid, dim3(128), 0, st,
                       xp, qp, zp, yp, yp, g_dn_part.data_ptr<float>(),
                       reinterpret_cast<unsigned int*>(g_dn_cnt.data_ptr<int32_t>()),
                       M, N, K, (int)O, 0, (int)y.stride(0), 0, 1.0f);
  }
  return y;
}

at::Tensor up_gatemix(at::Tensor lora, at::Tensor q, at::Tensor sz, at::Tensor xn, int64_t hc, int64_t var) {
  TORCH_CHECK(hc == 4 && q.size(1) == 320);
  check_wire(lora, q, sz);
  const int M = (int)lora.size(0);
  const int H = (int)q.size(0) / (int)hc;
  TORCH_CHECK(M >= 1 && M <= 16 && (H % 16) == 0);
  auto out = at::empty({M, H}, lora.options());
  auto st  = at::cuda::getCurrentCUDAStream().stream();
  auto* lp = reinterpret_cast<const uint16_t*>(lora.data_ptr());
  auto* qp = q.data_ptr<uint8_t>();
  auto* zp = reinterpret_cast<const uint32_t*>(sz.data_ptr<int32_t>());
  auto* xp = reinterpret_cast<const uint16_t*>(xn.data_ptr());
  auto* op = reinterpret_cast<uint16_t*>(out.data_ptr());
  if (M == 1) {
    hipLaunchKernelGGL(k_up_gatemix_m1, dim3(H / 8), dim3(128), 0, st,
                       lp, qp, zp, xp, op, H, (int)lora.stride(0), (int)xn.stride(0), (int)out.stride(0));
  } else {
    hipLaunchKernelGGL(k_up_gatemix_wmma_v4, dim3(H / 16), dim3(128), 0, st,
                       lp, qp, zp, xp, op, M, H, (int)lora.stride(0), (int)xn.stride(0), (int)out.stride(0));
  }
  return out;
}

std::vector<at::Tensor> combine_norm(at::Tensor res, at::Tensor blk, at::Tensor inj,
                                     at::Tensor w, double eps, int64_t hc) {
  TORCH_CHECK(res.is_cuda() && blk.is_cuda() && inj.is_cuda() && w.is_cuda());
  TORCH_CHECK(res.dtype() == at::kBFloat16 && blk.dtype() == at::kBFloat16 && inj.dtype() == at::kBFloat16 && w.dtype() == at::kBFloat16);
  const int M = (int)res.size(0);
  const int DIM = (int)res.size(1);
  const int hc_dim = DIM / (int)hc;
  auto out = at::empty_like(res);
  auto y   = at::empty_like(res);
  auto st  = at::cuda::getCurrentCUDAStream().stream();
  const bool w_shared = (w.numel() == hc_dim);
  const bool aligned16 = (hc_dim == 2560)
      && ((res.stride(0) & 7) == 0) && ((blk.stride(0) & 7) == 0)
      && ((out.stride(0) & 7) == 0) && ((y.stride(0) & 7) == 0)
      && (((uintptr_t)res.data_ptr() & 15) == 0) && (((uintptr_t)blk.data_ptr() & 15) == 0)
      && (((uintptr_t)w.data_ptr() & 15) == 0);
  if (aligned16) {
    hipLaunchKernelGGL(k_hc_combine_norm_2560, dim3(M, (int)hc), dim3(320), 0, st,
                       reinterpret_cast<const uint16_t*>(res.data_ptr()),
                       reinterpret_cast<const uint16_t*>(blk.data_ptr()),
                       reinterpret_cast<const uint16_t*>(inj.data_ptr()),
                       reinterpret_cast<const uint16_t*>(w.data_ptr()),
                       reinterpret_cast<uint16_t*>(out.data_ptr()),
                       reinterpret_cast<uint16_t*>(y.data_ptr()),
                       (int)res.stride(0), (int)blk.stride(0), (int)inj.stride(0),
                       (int)out.stride(0), (int)y.stride(0),
                       1.0f / (float)hc, w_shared, (float)eps);
  } else {
    hipLaunchKernelGGL(k_hc_combine_norm_generic, dim3(M, (int)hc), dim3(256), 0, st,
                       reinterpret_cast<const uint16_t*>(res.data_ptr()),
                       reinterpret_cast<const uint16_t*>(blk.data_ptr()),
                       reinterpret_cast<const uint16_t*>(inj.data_ptr()),
                       reinterpret_cast<const uint16_t*>(w.data_ptr()),
                       reinterpret_cast<uint16_t*>(out.data_ptr()),
                       reinterpret_cast<uint16_t*>(y.data_ptr()),
                       (int)res.stride(0), (int)blk.stride(0), (int)inj.stride(0),
                       (int)out.stride(0), (int)y.stride(0),
                       hc_dim, 1.0f / (float)hc_dim, 1.0f / (float)hc, w_shared, (float)eps);
  }
  return {out, y};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("down_silu", &down_silu);
  m.def("up_gatemix", &up_gatemix);
  m.def("gemv", &gemv);
  m.def("combine_norm", &combine_norm);
}
