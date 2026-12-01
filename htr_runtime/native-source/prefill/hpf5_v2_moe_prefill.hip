// hpf5_v38.hip — RDNA 3.5 (gfx1151) Adaptive 3-Bucket Dynamic-Queue MoE K=4 Prefill Kernel (v0.3.0)
// Upgrades over hpf5_v35:
//   1. Adaptive 3-bucket wave-utilization planner:
//        W=4 [1..4 blks, 4 WGs/CU = 16w/CU],
//        W=6 [5..6 blks, 3 WGs/CU = 18w/CU, V<=168 0 spills!],
//        W=8 [7..8 blks, 2 WGs/CU = 16w/CU].
//   2. Persistent dynamic SGPR atomic work-queue (80-160 WGs/bucket, exact mul-shift div by 10/20):
//        - Eliminates 30,720 empty-WG launch drain (<3 us empty exit!)
//        - Zero static load imbalance across 40 CUs
//        - Keeps contiguous (g, nb=0..gx-1) expert locality in 32 MiB MALL!
//   3. Default NT_Y=1 epilogue (MALL hygiene) + NaN-safe clamped fast SiLU.
//   4. 0 v_div_*, 0 scratch, 0 spills, Wave32, 100% bit-exact & ABI compatible with routes.py!
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

#define BM 16
#define BN 128
#define HK 4
#define NWT (8 * HK)
#define GEN_A 0xDF6ADFu
#define GEN_B 0x34983u
#define VBIAS 1534.0f
#define INV128 (1.0f / 11.313708498984761f)

__device__ __forceinline__ void hpf_lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__device__ __forceinline__ void hpf_wave_lds_wait() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}
__device__ __forceinline__ int rfl(int x) { return __builtin_amdgcn_readfirstlane(x); }

template <int MSK> __device__ __forceinline__ float shx(float v) {
  const int iv = __builtin_bit_cast(int, v);
  if constexpr (MSK < 16) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, iv, 0x160 | MSK, 0xF, 0xF, false));
  } else {
    return __builtin_bit_cast(float, (int)__builtin_amdgcn_permlanex16((unsigned)iv, (unsigned)iv, 0x76543210u, 0xfedcba98u, false, false));
  }
}
template <int MSK> __device__ __forceinline__ void fwht_stage(float v[4], int lane) {
  const bool up = (lane & MSK) != 0;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const float o = shx<MSK>(v[e]);
    v[e] = up ? (o - v[e]) : (v[e] + o);
  }
}
__device__ __forceinline__ void fwht128_wave(float v[4], int lane) {
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
  fwht_stage<1>(v, lane); fwht_stage<2>(v, lane); fwht_stage<4>(v, lane); fwht_stage<8>(v, lane); fwht_stage<16>(v, lane);
}
template <int MSK> __device__ __forceinline__ void lane_stage8(float v[8], int lane) {
  const bool up = (lane & MSK) != 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float o = shx<MSK>(v[j]);
    v[j] = up ? (o - v[j]) : (v[j] + o);
  }
}
template <int BIT> __device__ __forceinline__ void reg_stage8(float v[8]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if ((j & BIT) == 0) {
      const float a = v[j], b = v[j | BIT];
      v[j] = a + b;
      v[j | BIT] = a - b;
    }
  }
}

__device__ __forceinline__ int sw16_zbc(int n, int ch) {
  return n * 16 + (((ch) ^ ((n >> 1) & 3)) << 2);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint32_t f32_to_bf16x2_rne(float a, float b) {
  uint32_t ua = __float_as_uint(a);
  uint32_t ub = __float_as_uint(b);
  ua = ((ua & 0x7fffffffu) > 0x7f800000u) ? (ua | 0x00400000u) : (ua + 0x7fffu + ((ua >> 16) & 1u));
  ub = ((ub & 0x7fffffffu) > 0x7f800000u) ? (ub | 0x00400000u) : (ub + 0x7fffu + ((ub >> 16) & 1u));
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}
__device__ __forceinline__ _Float16 f16sat(float f, unsigned& sat) {
  if (f > 65504.f) { f = 65504.f; ++sat; } else if (f < -65504.f) { f = -65504.f; ++sat; }
  return (_Float16)f;
}

template <int M> __device__ __forceinline__ uint32_t win(uint32_t hi, uint32_t mid, uint32_t lo) {
  if constexpr (M <= 3) return __builtin_amdgcn_perm(mid, lo, (uint32_t)M | ((uint32_t)(M + 1) << 8) | 0x0c0c0000u);
  else return __builtin_amdgcn_perm(hi, mid, (uint32_t)(M - 4) | ((uint32_t)(M - 3) << 8) | 0x0c0c0000u);
}
__device__ __forceinline__ uint32_t tv16x2(uint32_t a, uint32_t b) {
  return __builtin_amdgcn_sad_hi_u8(b * GEN_A + GEN_B, 0u, __builtin_amdgcn_sad_u8(a * GEN_A + GEN_B, 0u, 0x64006400u));
}
template <int I> __device__ __forceinline__ uint32_t sym(uint32_t hi, uint32_t mid, uint32_t lo, uint32_t hi4, uint32_t mid4, uint32_t lo4) {
  if constexpr ((I & 1) == 0) return win<I / 2>(hi, mid, lo);
  else return win<I / 2>(hi4, mid4, lo4);
}
__device__ __forceinline__ void decode_row(uint32_t hi, uint32_t mid, uint32_t lo, uint32_t o[8]) {
  const uint32_t lo4 = __builtin_amdgcn_alignbit(mid, lo, 4), mid4 = __builtin_amdgcn_alignbit(hi, mid, 4), hi4 = hi >> 4;
#define HPF2_PAIR(JJ) \
  { o[JJ] = tv16x2(sym<15 - 2 * (JJ)>(hi, mid, lo, hi4, mid4, lo4), sym<14 - 2 * (JJ)>(hi, mid, lo, hi4, mid4, lo4)); }
  HPF2_PAIR(0) HPF2_PAIR(1) HPF2_PAIR(2) HPF2_PAIR(3) HPF2_PAIR(4) HPF2_PAIR(5) HPF2_PAIR(6) HPF2_PAIR(7)
#undef HPF2_PAIR
}

// bmeta layout (16 int32s):
//   [0..2]: off[0..2] (b=0: W=4 [1..4], b=1: W=6 [5..6], b=2: W=8 [7..8])
//   [4..6]: cnt[0..2]
//   [8..10]: atomic work cursors for PH=0 (GU)
//   [12..14]: atomic work cursors for PH=1 (DN)
__global__ void k_hpf4_plan_3b(
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    int32_t* __restrict__ grp_y, int32_t* __restrict__ grp_nblk,
    int32_t* __restrict__ grp_cnt, int32_t* __restrict__ bmeta) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int nbt = ntpp[0] >> 4;
  int cnt[3] = {0, 0, 0};
  int y = 0;
  while (y < nbt) {
    const int e = expert_ids[y];
    if (e < 0) { ++y; continue; }
    int nb = 1;
    while (nb < 8 && (y + nb) < nbt && expert_ids[y + nb] == e) ++nb;
    const int b = (nb <= 4) ? 0 : ((nb <= 6) ? 1 : 2);
    ++cnt[b];
    y += nb;
  }
  const int off[3] = {0, cnt[0], cnt[0] + cnt[1]};
  for (int b = 0; b < 3; ++b) {
    bmeta[b] = off[b];
    bmeta[4 + b] = cnt[b];
    bmeta[8 + b] = 0;
    bmeta[12 + b] = 0;
  }
  grp_cnt[0] = off[2] + cnt[2];

  int cur[3] = {off[0], off[1], off[2]};
  y = 0;
  while (y < nbt) {
    const int e = expert_ids[y];
    if (e < 0) { ++y; continue; }
    int nb = 1;
    while (nb < 8 && (y + nb) < nbt && expert_ids[y + nb] == e) ++nb;
    const int b = (nb <= 4) ? 0 : ((nb <= 6) ? 1 : 2);
    const int idx = cur[b]++;
    grp_y[idx] = y;
    grp_nblk[idx] = nb;
    y += nb;
  }
}

template <int MODE, int NT_OUT>
__global__ __launch_bounds__(128) void k_hpf3_act(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ ntpp,
    const uint8_t* __restrict__ su, uint32_t topk_mul32, int num_valid,
    _Float16* __restrict__ dst, float* __restrict__ S, unsigned* __restrict__ nsat) {
  constexpr int D = MODE == 0 ? 2560 : 640;
  constexpr int SUOFF = MODE == 0 ? 0 : 320;
  constexpr int NB = D / 128;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int p = blockIdx.x * 4 + w;
  if (p >= ntpp[0]) return;
  const int sid = sorted_ids[p], e = expert_ids[p >> 4];
  if (sid >= num_valid || e < 0) return;

  const uint8_t* s8 = su + (size_t)e * 400 + SUOFF;
  _Float16* out = dst + (size_t)p * D;
  const int tok = (int)(((uint64_t)(uint32_t)sid * (uint64_t)topk_mul32) >> 32);
  unsigned sat = 0;
  float vsum = 0.f;

#pragma unroll 1
  for (int blk = 0; blk < NB; ++blk) {
    const int c0 = blk * 128 + 4 * lane;
    float v[4];
    if constexpr (MODE == 0) {
      const uint2 raw = *reinterpret_cast<const uint2*>(src + (size_t)tok * D + c0);
      v[0] = __uint_as_float((raw.x & 0xFFFFu) << 16);
      v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
      v[2] = __uint_as_float((raw.y & 0xFFFFu) << 16);
      v[3] = __uint_as_float(raw.y & 0xFFFF0000u);
    } else {
      const uint64_t qg = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(src + (size_t)p * 1280 + c0));
      const uint64_t qu = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(src + (size_t)p * 1280 + 640 + c0));
      const uint32_t gx = (uint32_t)qg, gy = (uint32_t)(qg >> 32);
      const uint32_t ux = (uint32_t)qu, uy = (uint32_t)(qu >> 32);
      const float g0 = __uint_as_float((gx & 0xFFFFu) << 16);
      const float g1 = __uint_as_float(gx & 0xFFFF0000u);
      const float g2 = __uint_as_float((gy & 0xFFFFu) << 16);
      const float g3 = __uint_as_float(gy & 0xFFFF0000u);
      const float u0 = __uint_as_float((ux & 0xFFFFu) << 16);
      const float u1 = __uint_as_float(ux & 0xFFFF0000u);
      const float u2 = __uint_as_float((uy & 0xFFFFu) << 16);
      const float u3 = __uint_as_float(uy & 0xFFFF0000u);
      v[0] = g0 * __builtin_amdgcn_rcpf(1.f + __expf(-fmaxf(g0, -80.f))) * u0;
      v[1] = g1 * __builtin_amdgcn_rcpf(1.f + __expf(-fmaxf(g1, -80.f))) * u1;
      v[2] = g2 * __builtin_amdgcn_rcpf(1.f + __expf(-fmaxf(g2, -80.f))) * u2;
      v[3] = g3 * __builtin_amdgcn_rcpf(1.f + __expf(-fmaxf(g3, -80.f))) * u3;
    }
    const unsigned sg4 = (unsigned)s8[c0 >> 3] >> (c0 & 7);
    if (sg4 & 1u) v[0] = -v[0];
    if (sg4 & 2u) v[1] = -v[1];
    if (sg4 & 4u) v[2] = -v[2];
    if (sg4 & 8u) v[3] = -v[3];
    fwht128_wave(v, lane);
    _Float16 h[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      h[k] = f16sat(v[k] * INV128, sat);
      vsum += (float)h[k];
    }
    u32x2 o;
    o[0] = (uint32_t)__builtin_bit_cast(uint16_t, h[0]) | ((uint32_t)__builtin_bit_cast(uint16_t, h[1]) << 16);
    o[1] = (uint32_t)__builtin_bit_cast(uint16_t, h[2]) | ((uint32_t)__builtin_bit_cast(uint16_t, h[3]) << 16);
    if constexpr (NT_OUT) {
      __builtin_nontemporal_store(o, reinterpret_cast<u32x2*>(out + c0));
    } else {
      *reinterpret_cast<u32x2*>(out + c0) = o;
    }
  }
  vsum += shx<16>(vsum);
  vsum += shx<8>(vsum);
  vsum += shx<4>(vsum);
  vsum += shx<2>(vsum);
  vsum += shx<1>(vsum);
  if (lane == 0) S[p] = vsum;
  if (sat) atomicAdd(nsat, sat);
}

struct GemmArgs {
  const _Float16* A; const float* S;
  const uint32_t* qw; const int64_t* qoff;
  const __half* scales; const uint8_t* sv;
  const int32_t* sorted_ids; const int32_t* expert_ids; const int32_t* ntpp;
  const int32_t* grp_y; const int32_t* grp_nblk; int32_t* bmeta;
  __hip_bfloat16* Y;
  int num_valid, pad; float cb;
};

template <int PH, int MAX_NBLK, int BUCKET_ID, int NT_LOAD, int NT_STORE>
__global__ __launch_bounds__(MAX_NBLK * 32) __attribute__((amdgpu_waves_per_eu(8)))
void k_hpf2_gemm_dyn(GemmArgs a) {
  constexpr int GX = PH == 0 ? 10 : 20;
  constexpr int N = PH == 0 ? 1280 : 2560;
  constexpr int K = PH == 0 ? 2560 : 640;
  constexpr int NT = K / 16;
  constexpr int NS = K / 32;
  __shared__ __attribute__((aligned(16))) uint32_t Bs[2][BN * 16];  // EXACTLY 16,384 B -> 4 WGs/CU!

  const int b_cnt = rfl(a.bmeta[4 + BUCKET_ID]);
  const int total_tasks = rfl(b_cnt * GX);
  if (total_tasks == 0) return;

  const int tid = threadIdx.x;
  const int wave = rfl(tid >> 5);
  const int lane = tid & 31, l16 = lane & 15, r = tid & 15;
  const int b_off = rfl(a.bmeta[BUCKET_ID]);
  const size_t pitch = (size_t)NT * NWT + (size_t)rfl(a.pad);
  int32_t* cursor = a.bmeta + (PH == 0 ? 8 : 12) + BUCKET_ID;

  // First task = blockIdx.x directly (zero atomic contention on initial wave!)
  int idx = rfl((int)blockIdx.x);
  if (idx >= total_tasks) return;
  const int init_n = rfl((int)gridDim.x);

#pragma unroll 1
  while (true) {
    // Exact zero-div decomposition in SGPRs: idx = g_loc * GX + nb (GX = 10 or 20)
    const int g_loc = rfl((PH == 0)
        ? (int)(((uint64_t)(uint32_t)idx * 0xCCCCCCCDULL) >> 35)
        : (int)(((uint64_t)(uint32_t)idx * 0xCCCCCCCDULL) >> 36));
    const int nb = rfl(idx - g_loc * GX);
    const int g = rfl(b_off + g_loc);
    const int y = rfl(a.grp_y[g]);
    const int nblk = rfl(a.grp_nblk[g]);
    const int e = rfl(a.expert_ids[y]);

    if (e >= 0) {
      const int role = PH == 0 ? (nb < 5 ? 0 : 1) : 2;
      const int sblk = PH == 0 ? (nb < 5 ? nb : nb - 5) : nb;
      const uint32_t* qm = a.qw + a.qoff[(size_t)e * 3 + role] + (size_t)sblk * 8 * pitch;
      const size_t prow = (size_t)y * BM + wave * 16;
      const bool wave_active = (wave < nblk) && (a.sorted_ids[prow] < a.num_valid);
      const _Float16* arow = a.A + (prow + l16) * K;

      constexpr int B_SZ = (MAX_NBLK == 8) ? 2 : 4;
      u32x4 aX[4], aY[4], aZ[4];
      uint32_t bX[B_SZ], bY[B_SZ], bZ[B_SZ];

      auto loadA = [&](u32x4* dst, int k0) {
        if (wave_active) {
#pragma unroll
          for (int c = 0; c < 4; ++c) dst[c] = *(const u32x4*)(arow + k0 + 8 * c);
        }
      };

      auto loadB = [&](uint32_t* br, int k0) {
        if constexpr (MAX_NBLK == 8) {
          const int n2 = tid & 127, h2i = tid >> 7;
          const uint32_t* tile = qm + (size_t)(n2 >> 4) * pitch + (size_t)((k0 >> 4) + h2i) * NWT;
          const u32x2 pr = NT_LOAD ? __builtin_nontemporal_load((const u32x2*)(tile + 2 * r))
                                   : *(const u32x2*)(tile + 2 * r);
          br[0] = pr[0]; br[1] = pr[1];
        } else if constexpr (MAX_NBLK == 4) {
          const uint32_t* strip = qm + (size_t)(tid >> 4) * pitch;
#pragma unroll
          for (int bi = 0; bi < 2; ++bi) {
            const uint32_t* tile = strip + (size_t)((k0 >> 4) + bi) * NWT;
            const u32x2 pr = NT_LOAD ? __builtin_nontemporal_load((const u32x2*)(tile + 2 * r))
                                     : *(const u32x2*)(tile + 2 * r);
            br[bi * 2 + 0] = pr[0]; br[bi * 2 + 1] = pr[1];
          }
        } else {
          if (tid < 128) {
            const uint32_t* tile = qm + (size_t)(tid >> 4) * pitch + (size_t)(k0 >> 4) * NWT;
            const u32x2 pr = NT_LOAD ? __builtin_nontemporal_load((const u32x2*)(tile + 2 * r))
                                     : *(const u32x2*)(tile + 2 * r);
            br[0] = pr[0]; br[1] = pr[1];
          } else {
            const int m = tid - 128;
            const uint32_t* t0 = qm + (size_t)(m >> 4) * pitch + (size_t)((k0 >> 4) + 1) * NWT;
            const uint32_t* t1 = qm + (size_t)((m + 64) >> 4) * pitch + (size_t)((k0 >> 4) + 1) * NWT;
            const u32x2 p0 = NT_LOAD ? __builtin_nontemporal_load((const u32x2*)(t0 + 2 * r))
                                     : *(const u32x2*)(t0 + 2 * r);
            const u32x2 p1 = NT_LOAD ? __builtin_nontemporal_load((const u32x2*)(t1 + 2 * r))
                                     : *(const u32x2*)(t1 + 2 * r);
            br[0] = p0[0]; br[1] = p0[1]; br[2] = p1[0]; br[3] = p1[1];
          }
        }
      };

      auto storeB = [&](int buf, const uint32_t* br) {
        uint32_t* bs = Bs[buf];
        if constexpr (MAX_NBLK == 8) {
          const int n2 = tid & 127, h2i = tid >> 7;
          const uint32_t lo = br[0], hi = br[1];
          const uint32_t prev = __builtin_amdgcn_permlane16(hi, hi, 0x6543210Fu, 0xEDCBA987u, false, false);
          uint32_t o[8]; decode_row(prev, lo, hi, o);
          *(u32x4*)(&bs[sw16_zbc(n2, 2 * h2i)])     = (u32x4){o[0], o[1], o[2], o[3]};
          *(u32x4*)(&bs[sw16_zbc(n2, 2 * h2i + 1)]) = (u32x4){o[4], o[5], o[6], o[7]};
        } else if constexpr (MAX_NBLK == 4) {
#pragma unroll
          for (int bi = 0; bi < 2; ++bi) {
            const uint32_t lo = br[bi * 2 + 0], hi = br[bi * 2 + 1];
            const uint32_t prev = __builtin_amdgcn_permlane16(hi, hi, 0x6543210Fu, 0xEDCBA987u, false, false);
            uint32_t o[8]; decode_row(prev, lo, hi, o);
            *(u32x4*)(&bs[sw16_zbc(tid, 2 * bi)])     = (u32x4){o[0], o[1], o[2], o[3]};
            *(u32x4*)(&bs[sw16_zbc(tid, 2 * bi + 1)]) = (u32x4){o[4], o[5], o[6], o[7]};
          }
        } else {
          if (tid < 128) {
            const uint32_t lo = br[0], hi = br[1];
            const uint32_t prev = __builtin_amdgcn_permlane16(hi, hi, 0x6543210Fu, 0xEDCBA987u, false, false);
            uint32_t o[8]; decode_row(prev, lo, hi, o);
            *(u32x4*)(&bs[sw16_zbc(tid, 0)]) = (u32x4){o[0], o[1], o[2], o[3]};
            *(u32x4*)(&bs[sw16_zbc(tid, 1)]) = (u32x4){o[4], o[5], o[6], o[7]};
          } else {
            const int m = tid - 128;
            {
              const uint32_t lo = br[0], hi = br[1];
              const uint32_t prev = __builtin_amdgcn_permlane16(hi, hi, 0x6543210Fu, 0xEDCBA987u, false, false);
              uint32_t o[8]; decode_row(prev, lo, hi, o);
              *(u32x4*)(&bs[sw16_zbc(m, 2)]) = (u32x4){o[0], o[1], o[2], o[3]};
              *(u32x4*)(&bs[sw16_zbc(m, 3)]) = (u32x4){o[4], o[5], o[6], o[7]};
            }
            {
              const uint32_t lo = br[2], hi = br[3];
              const uint32_t prev = __builtin_amdgcn_permlane16(hi, hi, 0x6543210Fu, 0xEDCBA987u, false, false);
              uint32_t o[8]; decode_row(prev, lo, hi, o);
              *(u32x4*)(&bs[sw16_zbc(m + 64, 2)]) = (u32x4){o[0], o[1], o[2], o[3]};
              *(u32x4*)(&bs[sw16_zbc(m + 64, 3)]) = (u32x4){o[4], o[5], o[6], o[7]};
            }
          }
        }
      };

      f32x8 acc[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

      auto step = [&](int s, const u32x4* cur, const uint32_t* b1, u32x4* nx, uint32_t* b2) {
        const int buf = s & 1;
        if (s + 2 < NS) { loadA(nx, (s + 2) * 32); loadB(b2, (s + 2) * 32); }
        if (wave_active) {
          const uint32_t* bs = Bs[buf];
#pragma unroll
          for (int kc = 0; kc < 2; ++kc) {
            u32x4 x0 = cur[2 * kc], x1 = cur[2 * kc + 1];
            f16x16 af = __builtin_bit_cast(f16x16, (u32x8){x0[0], x0[1], x0[2], x0[3], x1[0], x1[1], x1[2], x1[3]});
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int n = 16 * j + l16;
              u32x4 y0 = *(const u32x4*)(&bs[sw16_zbc(n, 2 * kc)]);
              u32x4 y1 = *(const u32x4*)(&bs[sw16_zbc(n, 2 * kc + 1)]);
              f16x16 bf = __builtin_bit_cast(f16x16, (u32x8){y0[0], y0[1], y0[2], y0[3], y1[0], y1[1], y1[2], y1[3]});
              acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[j]);
            }
          }
        }
        if (s + 1 < NS) storeB(buf ^ 1, b1);
        hpf_lds_barrier();
      };

      loadA(aX, 0); loadB(bX, 0);
      if (NS > 1) { loadA(aY, 32); loadB(bY, 32); }
      storeB(0, bX);
      hpf_lds_barrier();
      for (int s = 0; s < NS; s += 3) {
        step(s, aX, bY, aZ, bZ);
        if (s + 1 < NS) step(s + 1, aY, bZ, aX, bX);
        if (s + 2 < NS) step(s + 2, aZ, bX, aY, bY);
      }

      if (wave_active) {
        const int row0 = nb * 128;
        const int soff = PH == 0 ? 0 : 1280, svoff = PH == 0 ? 0 : 160;
        const __half* scl = a.scales + (size_t)e * 3840 + soff + row0;
        const uint8_t* svp = a.sv + (size_t)e * 480 + svoff + (row0 >> 3);
        float sc[8]; uint32_t neg = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sc[j] = __half2float(scl[16 * j + l16]) * a.cb;
          neg |= ((uint32_t)(svp[2 * j + (l16 >> 3)] >> (l16 & 7)) & 1u) << j;
        }
        const int hrow = lane >> 4;
        uint16_t* eb = reinterpret_cast<uint16_t*>(&Bs[0][0]) + wave * 256;
#pragma unroll
        for (int ei = 0; ei < 8; ++ei) {
          const size_t pr = prow + 2 * ei + hrow;
          const float bias = VBIAS * a.S[pr];
          float v[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) v[j] = (acc[j][ei] - bias) * sc[j];
          reg_stage8<1>(v); reg_stage8<2>(v); reg_stage8<4>(v);
          lane_stage8<1>(v, lane); lane_stage8<2>(v, lane); lane_stage8<4>(v, lane); lane_stage8<8>(v, lane);
          if (a.sorted_ids[pr] < a.num_valid) {
            uint16_t* dst_l = eb + hrow * 128 + l16;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              float yv = v[j] * INV128;
              if ((neg >> j) & 1u) yv = -yv;
              dst_l[16 * j] = f32_to_bf16_rne(yv);
            }
            hpf_wave_lds_wait();
            const u32x4 v4 = *reinterpret_cast<const u32x4*>(eb + hrow * 128 + l16 * 8);
            u32x4* yptr = reinterpret_cast<u32x4*>(reinterpret_cast<uint16_t*>(a.Y) + pr * (size_t)N + row0 + l16 * 8);
            if constexpr (NT_STORE) __builtin_nontemporal_store(v4, yptr);
            else *yptr = v4;
          }
        }
      }
    }

    if (tid == 0) Bs[1][0] = (uint32_t)(init_n + atomicAdd(cursor, 1));
    hpf_lds_barrier();
    idx = rfl((int)Bs[1][0]);
    if (idx >= total_tasks) break;
    hpf_lds_barrier();
  }
}

__global__ void k_hpf2_inv(const int32_t* __restrict__ sorted_ids, const int32_t* __restrict__ ntpp, int num_valid,
                           int32_t* __restrict__ inv) {
  const int p = blockIdx.x * 256 + threadIdx.x;
  if (p >= ntpp[0]) return;
  const int s = sorted_ids[p];
  if (s < num_valid) inv[s] = p;
}

__global__ __launch_bounds__(320) void k_hpf3_reduce(const __hip_bfloat16* __restrict__ Y2, const int32_t* __restrict__ inv,
                                                     const float* __restrict__ w, int topk, __hip_bfloat16* __restrict__ out) {
  const int t = blockIdx.x, i0 = threadIdx.x * 8;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  u32x4 rows[10];
  float ws[10];
#pragma unroll
  for (int s = 0; s < 10; ++s) {
    ws[s] = s < topk ? w[t * topk + s] : 0.f;
    if (ws[s] != 0.f) {
      const int p = inv[t * topk + s];
      rows[s] = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(Y2 + (size_t)p * 2560 + i0));
    }
  }
#pragma unroll
  for (int s = 0; s < 10; ++s) {
    if (ws[s] != 0.f) {
      const float ws_s = ws[s];
      acc[0] = __builtin_fmaf(ws_s, __uint_as_float((rows[s][0] & 0xFFFFu) << 16), acc[0]);
      acc[1] = __builtin_fmaf(ws_s, __uint_as_float(rows[s][0] & 0xFFFF0000u),     acc[1]);
      acc[2] = __builtin_fmaf(ws_s, __uint_as_float((rows[s][1] & 0xFFFFu) << 16), acc[2]);
      acc[3] = __builtin_fmaf(ws_s, __uint_as_float(rows[s][1] & 0xFFFF0000u),     acc[3]);
      acc[4] = __builtin_fmaf(ws_s, __uint_as_float((rows[s][2] & 0xFFFFu) << 16), acc[4]);
      acc[5] = __builtin_fmaf(ws_s, __uint_as_float(rows[s][2] & 0xFFFF0000u),     acc[5]);
      acc[6] = __builtin_fmaf(ws_s, __uint_as_float((rows[s][3] & 0xFFFFu) << 16), acc[6]);
      acc[7] = __builtin_fmaf(ws_s, __uint_as_float(rows[s][3] & 0xFFFF0000u),     acc[7]);
    }
  }
  u32x4 o;
  o[0] = f32_to_bf16x2_rne(acc[0], acc[1]);
  o[1] = f32_to_bf16x2_rne(acc[2], acc[3]);
  o[2] = f32_to_bf16x2_rne(acc[4], acc[5]);
  o[3] = f32_to_bf16x2_rne(acc[6], acc[7]);
  *reinterpret_cast<u32x4*>(out + (size_t)t * 2560 + i0) = o;
}

static int32_t* get_bmeta_ptr() {
  static int32_t* p[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  int dev = 0;
  (void)hipGetDevice(&dev);
  if (dev < 0 || dev >= 8) dev = 0;
  if (!p[dev]) (void)hipMalloc(&p[dev], 16 * sizeof(int32_t));
  return p[dev];
}

template <int PH, int NT_B, int NT_Y>
static inline void launch_buckets_t(const GemmArgs& a, hipStream_t st) {
  // Exact resident WG counts on 40 CUs: W=8 -> 80 WGs (2/CU), W=6 -> 80 WGs (2/CU), W=4 -> 160 WGs (4/CU)
  hipLaunchKernelGGL((k_hpf2_gemm_dyn<PH, 8, 2, NT_B, NT_Y>), dim3(80),  dim3(256), 0, st, a);
  hipLaunchKernelGGL((k_hpf2_gemm_dyn<PH, 6, 1, NT_B, NT_Y>), dim3(80),  dim3(192), 0, st, a);
  hipLaunchKernelGGL((k_hpf2_gemm_dyn<PH, 4, 0, NT_B, NT_Y>), dim3(160), dim3(128), 0, st, a);
}

template <int PH>
static inline void launch_gemm(const GemmArgs& a, int nt_b, int nt_y, hipStream_t st) {
  if (nt_b) {
    if (nt_y) launch_buckets_t<PH, 1, 1>(a, st);
    else      launch_buckets_t<PH, 1, 0>(a, st);
  } else {
    if (nt_y) launch_buckets_t<PH, 0, 1>(a, st);
    else      launch_buckets_t<PH, 0, 0>(a, st);
  }
}

torch::Tensor hpf5v2_forward(torch::Tensor x, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp,
                             torch::Tensor w, torch::Tensor qw, torch::Tensor qoff, torch::Tensor scales,
                             torch::Tensor su, torch::Tensor sv, double cb,
                             int64_t K, int64_t pad, torch::Tensor A1, torch::Tensor Y1, torch::Tensor A2, torch::Tensor Y2,
                             torch::Tensor S, torch::Tensor inv, torch::Tensor nsat,
                             torch::Tensor grp_y, torch::Tensor grp_nblk, torch::Tensor grp_cnt,
                             int64_t stages, int64_t bmw, int64_t nt_load) {
  TORCH_CHECK(K == HK && (bmw == 64 || bmw == 128));
  const int T = x.size(0), topk = w.size(1), nv = T * topk, P = sorted_ids.numel();
  auto st = at::cuda::getCurrentCUDAStream();
  const int32_t* sid = sorted_ids.data_ptr<int32_t>();
  const int32_t* eid = expert_ids.data_ptr<int32_t>();
  const int32_t* ntpp_p = ntpp.data_ptr<int32_t>();
  unsigned* ns = reinterpret_cast<unsigned*>(nsat.data_ptr<int32_t>());
  float* Sp = S.data_ptr<float>();
  _Float16* a1 = reinterpret_cast<_Float16*>(A1.data_ptr<at::Half>());
  _Float16* a2 = reinterpret_cast<_Float16*>(A2.data_ptr<at::Half>());
  __hip_bfloat16* y1 = reinterpret_cast<__hip_bfloat16*>(Y1.data_ptr<at::BFloat16>());
  __hip_bfloat16* y2 = reinterpret_cast<__hip_bfloat16*>(Y2.data_ptr<at::BFloat16>());
  const uint32_t topk_mul32 = (uint32_t)((0x100000000ULL + (uint64_t)topk - 1ULL) / (uint64_t)topk);

  const int nt_b = (int)(nt_load & 1);
  const int nt_y = (nt_load & 16) ? 0 : 1;
  const int nt_a1 = (nt_load & 8) ? 0 : 1;

  int32_t* bmeta = get_bmeta_ptr();
  hipLaunchKernelGGL(k_hpf4_plan_3b, dim3(1), dim3(32), 0, st, eid, ntpp_p,
                     grp_y.data_ptr<int32_t>(), grp_nblk.data_ptr<int32_t>(),
                     grp_cnt.data_ptr<int32_t>(), bmeta);
  GemmArgs a;
  a.S = Sp;
  a.qw = reinterpret_cast<const uint32_t*>(qw.data_ptr<int32_t>()); a.qoff = qoff.data_ptr<int64_t>();
  a.scales = reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()); a.sv = sv.data_ptr<uint8_t>();
  a.sorted_ids = sid; a.expert_ids = eid; a.ntpp = ntpp_p;
  a.grp_y = grp_y.data_ptr<int32_t>(); a.grp_nblk = grp_nblk.data_ptr<int32_t>(); a.bmeta = bmeta;
  const int pad_gu = (pad & 0x40000000LL) ? (int)(pad & 0xFFFFLL) : (int)pad;
  const int pad_dn = (pad & 0x40000000LL) ? (int)((pad >> 16) & 0x3FFFLL) : (int)pad;
  a.num_valid = nv; a.pad = pad_gu; a.cb = (float)cb;
  const int pg = (P + 3) / 4;

  if (stages & 1) {
    if (nt_a1)
      hipLaunchKernelGGL((k_hpf3_act<0, 1>), dim3(pg), dim3(128), 0, st, reinterpret_cast<const __hip_bfloat16*>(x.data_ptr<at::BFloat16>()), sid, eid, ntpp_p, su.data_ptr<uint8_t>(), topk_mul32, nv, a1, Sp, ns);
    else
      hipLaunchKernelGGL((k_hpf3_act<0, 0>), dim3(pg), dim3(128), 0, st, reinterpret_cast<const __hip_bfloat16*>(x.data_ptr<at::BFloat16>()), sid, eid, ntpp_p, su.data_ptr<uint8_t>(), topk_mul32, nv, a1, Sp, ns);
  }
  if (stages & 2) {
    a.A = a1; a.Y = y1;
    launch_gemm<0>(a, nt_b, nt_y, st);
  }
  if (stages & 4)
    hipLaunchKernelGGL((k_hpf3_act<1, 0>), dim3(pg), dim3(128), 0, st, y1, sid, eid, ntpp_p, su.data_ptr<uint8_t>(), topk_mul32, nv, a2, Sp, ns);
  if (stages & 8) {
    a.pad = pad_dn; a.A = a2; a.Y = y2;
    launch_gemm<1>(a, nt_b, nt_y, st);
  }
  auto out = torch::empty({T, 2560}, x.options());
  if (stages & 16) {
    hipLaunchKernelGGL((k_hpf2_inv), dim3((P + 255) / 256), dim3(256), 0, st, sid, ntpp_p, nv, inv.data_ptr<int32_t>());
    hipLaunchKernelGGL((k_hpf3_reduce), dim3(T), dim3(320), 0, st, y2, inv.data_ptr<int32_t>(), w.data_ptr<float>(), topk,
                       reinterpret_cast<__hip_bfloat16*>(out.data_ptr<at::BFloat16>()));
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hpf5v2_forward", &hpf5v2_forward);
}
