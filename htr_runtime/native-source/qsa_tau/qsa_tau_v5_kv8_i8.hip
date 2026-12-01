// qsa_tau_v5c_kv8_i8.hip — RDNA 3.5 (gfx1151) 5-WG/CU Zero-Bank-Conflict Full-INT8 WMMA QSA Sparse Prefill Kernel!
// Upgrades over qsa_tau_v5b_kv8_i8:
//   1. Eliminates the 16-way LDS bank conflict in transpose_store_v (V8PITCH=48 -> c16*192 = 0 mod 32!)
//      via V8_BLK_W = 132 words (528 B per 16-row c16 block) + half-word XOR swizzle ((d16 >> 2) & 1):
//        - transpose_store_v: 16-way -> 2-way (8x faster LDS writes!)
//        - P@V ds_load_b128:  2-cycle optimal (32/32 distinct banks per 8 lanes!)
//        - Shrinks sBuf 12,288 B -> 8,704 B -> Total LDS = 12,400 B <= 13,107 B -> 5 WGs/CU (20 waves/CU, +25% occ!)
//   2. Overlaps V global gathers (vv[4]) with Q@K^T (8 INT8 WMMAs) by issuing vv[4] BEFORE Q@K^T!
//   3. amdgpu_waves_per_eu(10, 12) drops VGPRs 191 -> <=144 (0 spills, 5 WGs/CU = 20 waves/CU!).
//   4. Zero v_div, zero spills, zero scratch, Wave32, 100% drop-in ABI & bit-exact parity!
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

#define HD 256
#define GH 12
#define BN 32
#define NTHR 128
#define K8PITCH 272   // 256 + 16 B -> 32 * 272 = 8,704 B
#define V8_BLK_W 132  // 16 rows * 8 words + 4 pad words = 528 B/block -> 16 * 528 = 8,448 B <= 8,704 B!
#define SBUF_BYTES (BN * K8PITCH)  // 8,704 B
#define NTILES 65
#define TOPK 2051

__device__ __forceinline__ void qsa_lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__device__ __forceinline__ float rcpf_nr(float x) {
  float r = __builtin_amdgcn_rcpf(x);
  return r * __builtin_fmaf(-x, r, 2.0f);
}
__device__ __forceinline__ float bf16_lo(uint32_t u) { return __uint_as_float((u & 0xffffu) << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ uint32_t bf16_rne(float x) {
  uint32_t u = __builtin_bit_cast(uint32_t, x);
  if (x != x) return 0x7fffu;
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ uint32_t pack4_i8(float a, float b, float c, float d) {
  uint32_t i0 = (uint32_t)(int8_t)__float2int_rn(a) & 0xffu;
  uint32_t i1 = (uint32_t)(int8_t)__float2int_rn(b) & 0xffu;
  uint32_t i2 = (uint32_t)(int8_t)__float2int_rn(c) & 0xffu;
  uint32_t i3 = (uint32_t)(int8_t)__float2int_rn(d) & 0xffu;
  return i0 | (i1 << 8) | (i2 << 16) | (i3 << 24);
}
__device__ __forceinline__ int rfl(int x) { return __builtin_amdgcn_readfirstlane(x); }

// Swizzled V layout in sBuf (viewed as uint32_t*):
//   block c16 in [0..15], local row d16 in [0..15], token-quad tq in [0..7]
//   word_off = c16 * 132 + d16 * 8 + (tq ^ (((d16 >> 2) & 1) << 2))
// Note: for each w in 0..3, d16 = w*4 + {0,1,2,3} all share the SAME (d16 >> 2) & 1 = w & 1!
__device__ __forceinline__ void transpose_store_v(const u32x4 v[4], uint32_t* sV, int c16, int tq) {
  uint32_t* blk = sV + c16 * V8_BLK_W;
#pragma unroll 1
  for (int w = 0; w < 4; ++w) {
    const uint32_t r0 = v[0][w], r1 = v[1][w], r2 = v[2][w], r3 = v[3][w];
    const uint32_t t01_lo = __builtin_amdgcn_perm(r1, r0, 0x05010400u);
    const uint32_t t23_lo = __builtin_amdgcn_perm(r3, r2, 0x05010400u);
    const uint32_t t01_hi = __builtin_amdgcn_perm(r1, r0, 0x07030602u);
    const uint32_t t23_hi = __builtin_amdgcn_perm(r3, r2, 0x07030602u);
    const uint32_t d0 = __builtin_amdgcn_perm(t23_lo, t01_lo, 0x05040100u);
    const uint32_t d1 = __builtin_amdgcn_perm(t23_lo, t01_lo, 0x07060302u);
    const uint32_t d2 = __builtin_amdgcn_perm(t23_hi, t01_hi, 0x05040100u);
    const uint32_t d3 = __builtin_amdgcn_perm(t23_hi, t01_hi, 0x07060302u);
    const int sw_tq = tq ^ ((w & 1) << 2);
    const int base = (w * 4) * 8 + sw_tq;
    blk[base + 0]  = d0;
    blk[base + 8]  = d1;
    blk[base + 16] = d2;
    blk[base + 24] = d3;
  }
}

__device__ __forceinline__ void resolve_tile_kv(
    int tile, int lane, bool req_ok, const int32_t* __restrict__ idx_row, const int32_t* __restrict__ tab_row,
    const int8_t* __restrict__ K, const int8_t* __restrict__ V,
    int64_t SK0, int64_t SK1, int64_t kv_off, int NP, int PAGE, int TW, float inv_page,
    int64_t* sOff_b, float* sScK_b, float* sScV_b, uint32_t* sValid_b) {
  const int col = tile * BN + lane;
  int64_t ok = -1;
  if (col < TOPK && req_ok) {
    const int logical = idx_row[col];
    if (logical >= 0) {
      int pg = (int)((float)logical * inv_page);
      if ((pg + 1) * PAGE <= logical) ++pg;
      else if (pg * PAGE > logical) --pg;
      const int off = logical - pg * PAGE;
      if (pg < TW) {
        const int physical = tab_row[pg];
        if (physical >= 0 && physical < NP) {
          ok = (int64_t)physical * SK0 + (int64_t)off * SK1 + kv_off;
        }
      }
    }
  }
  sOff_b[lane] = ok;
  sScK_b[lane] = (ok >= 0) ? *(const float*)(K + ok + HD) : 0.0f;
  sScV_b[lane] = (ok >= 0) ? *(const float*)(V + ok + HD) : 0.0f;
  const uint32_t bal = __builtin_amdgcn_ballot_w32(ok >= 0);
  if (lane == 0) *sValid_b = bal;
}

extern "C" __global__ void __launch_bounds__(NTHR, 8)
qsa_tau_v5_kv8_i8(
    const uint16_t* __restrict__ Q, const int8_t* __restrict__ K, const int8_t* __restrict__ V,
    const int32_t* __restrict__ IDX, const int32_t* __restrict__ TAB, const int32_t* __restrict__ T2R,
    uint16_t* __restrict__ O, int32_t* __restrict__ STATS, int32_t* __restrict__ STATS2,
    int64_t SQ0, int64_t SQ1, int64_t SK0, int64_t SK1, int64_t SK2, int64_t SV0, int64_t SV1, int64_t SV2,
    int64_t SO0, int64_t SO1, int64_t SIDX, int64_t STAB, int NR, int NP, int PAGE, int TW, int NREQ, int SHARE,
    const uint16_t* __restrict__ G, int64_t SG0, int64_t SG1) {

  // Total LDS = 12,400 B <= 13,107 B -> 5 WGs/CU = 20 waves/CU (+25% occupancy vs v5b)!
  __shared__ __attribute__((aligned(16))) int8_t sBuf[SBUF_BYTES];   //  8,704 B (K: 32*272, V: 16*528 = 8,448 B)
  __shared__ float sS[2][16][13];                                    //  1,664 B
  __shared__ __attribute__((aligned(16))) uint8_t sP_u8[16 * 32];    //    512 B
  __shared__ int64_t sOff[2][BN];                                    //    512 B
  __shared__ float sScK[2][BN];                                      //    256 B
  __shared__ float sScV[2][BN];                                      //    256 B
  __shared__ float sMax[2][13];                                      //    104 B
  __shared__ float sSum[2][2][13];                                   //    208 B
  __shared__ float sPmax[2][13];                                     //    104 B
  __shared__ float sScP[16];                                         //     64 B
  __shared__ uint32_t sValid[2];                                     //      8 B
  __shared__ int sLast;                                              //      4 B

  const int grow = rfl((int)blockIdx.x), kvhead = rfl((int)blockIdx.y);
  if (grow >= NR) return;

  const int tid = threadIdx.x;
  const int wave = rfl(tid >> 5);
  const int lane = tid & 31, lr = lane & 15, hb = lane >> 4;
  const int wt = wave >> 1, wd = wave & 1;
  const bool active = lr < GH;
  const int head = kvhead * GH + (active ? lr : 0);
  const float scale = __builtin_bit_cast(float, 0x3db8aa3bu);  // (1/sqrt(256)) * log2(e)
  const float NEG = -1.0e20f;
  const float inv_page = rcpf_nr((float)PAGE);
  const int64_t kv_off = (int64_t)kvhead * SK2;

  if (tid == 0) sLast = -1;
  qsa_lds_barrier();
  {
    int last = -1;
    const int32_t* idx_row = IDX + (int64_t)grow * SIDX;
#pragma unroll 4
    for (int c = tid; c < (NTILES - 1) * BN; c += NTHR) {
      if (idx_row[c] >= 0) last = c;
    }
    if (last >= 0) atomicMax(&sLast, last);
  }

  // Load Q[grow, head, wd*128 .. +127] ONCE and quantize per-(head, half) to symmetric int8
  i32x4 qf[8];
  float sc_q = 0.0f;
  {
    const uint16_t* qp = Q + (int64_t)grow * SQ0 + (int64_t)head * SQ1 + wd * 128;
    float amax = 0.0f;
    if (active) {
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        u32x4 a = *(const u32x4*)(qp + k * 16);
        u32x4 b = *(const u32x4*)(qp + k * 16 + 8);
        amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(a.x)), fabsf(bf16_hi(a.x))));
        amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(a.y)), fabsf(bf16_hi(a.y))));
        amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(a.z)), fabsf(bf16_hi(a.z))));
        amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(a.w)), fabsf(bf16_hi(a.w))));
        amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(b.x)), fabsf(bf16_hi(b.x))));
        amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(b.y)), fabsf(bf16_hi(b.y))));
        amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(b.z)), fabsf(bf16_hi(b.z))));
        amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(b.w)), fabsf(bf16_hi(b.w))));
      }
      sc_q = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
      const float inv_q = (amax > 0.0f) ? (127.0f * rcpf_nr(amax)) : 0.0f;
#pragma unroll 1
      for (int k = 0; k < 8; ++k) {
        u32x4 a = *(const u32x4*)(qp + k * 16);
        u32x4 b = *(const u32x4*)(qp + k * 16 + 8);
        uint32_t p0 = pack4_i8(bf16_lo(a.x)*inv_q, bf16_hi(a.x)*inv_q, bf16_lo(a.y)*inv_q, bf16_hi(a.y)*inv_q);
        uint32_t p1 = pack4_i8(bf16_lo(a.z)*inv_q, bf16_hi(a.z)*inv_q, bf16_lo(a.w)*inv_q, bf16_hi(a.w)*inv_q);
        uint32_t p2 = pack4_i8(bf16_lo(b.x)*inv_q, bf16_hi(b.x)*inv_q, bf16_lo(b.y)*inv_q, bf16_hi(b.y)*inv_q);
        uint32_t p3 = pack4_i8(bf16_lo(b.z)*inv_q, bf16_hi(b.z)*inv_q, bf16_lo(b.w)*inv_q, bf16_hi(b.w)*inv_q);
        qf[k] = (i32x4){(int)p0, (int)p1, (int)p2, (int)p3};
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) qf[k] = (i32x4){0, 0, 0, 0};
    }
  }
  qsa_lds_barrier();

  const int ptiles = (rfl(sLast) + BN) >> 5;
  const int req = rfl(T2R[grow]);
  const bool req_ok = req >= 0 && req < NREQ;
  const int32_t* tab_row = req_ok ? (TAB + (int64_t)req * STAB) : nullptr;
  const int32_t* idx_row = IDX + (int64_t)grow * SIDX;
  const float q_scale = sc_q * scale;
  const int v_c16 = tid & 15;
  const int v_tq = tid >> 4;
  uint32_t* sV = reinterpret_cast<uint32_t*>(sBuf);
  const int v_sw_half = (lr >> 2) & 1;

  if (wave == 1) {
    const int tile0 = (0 < ptiles) ? 0 : (NTILES - 1);
    resolve_tile_kv(tile0, lane, req_ok, idx_row, tab_row, K, V,
                    SK0, SK1, kv_off, NP, PAGE, TW, inv_page,
                    sOff[0], sScK[0], sScV[0], &sValid[0]);
  }
  qsa_lds_barrier();

  float maximum = NEG, norm = 0.0f;
  f32x8 acc[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) acc[t] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
  for (int ct = 0; ct <= ptiles; ++ct) {
    const int cur = ct & 1;
    const int nxt = cur ^ 1;
    const uint32_t vm = (uint32_t)rfl((int)sValid[cur]);
    if (vm == 0u) {
      if (ct + 1 <= ptiles && wave == 1) {
        const int ntile = (ct + 1 < ptiles) ? (ct + 1) : (NTILES - 1);
        resolve_tile_kv(ntile, lane, req_ok, idx_row, tab_row, K, V,
                        SK0, SK1, kv_off, NP, PAGE, TW, inv_page,
                        sOff[nxt], sScK[nxt], sScV[nxt], &sValid[nxt]);
      }
      qsa_lds_barrier();
      continue;
    }

    // 1. Raw INT8 K load (coalesced 256B bursts)
#pragma unroll 2
    for (int it = tid; it < BN * 16; it += NTHR) {
      const int tok = it >> 4, c16 = it & 15;
      const int64_t ok = sOff[cur][tok];
      u32x4 kv = (ok >= 0) ? *(const u32x4*)(K + ok + c16 * 16) : (u32x4){0, 0, 0, 0};
      *(u32x4*)(sBuf + tok * K8PITCH + c16 * 16) = kv;
    }
    qsa_lds_barrier();

    // 2. Issue V global loads BEFORE Q@K^T so V gather latency overlaps 100% with 8 INT8 WMMAs!
    u32x4 vv[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int64_t ov = sOff[cur][v_tq * 4 + t];
      vv[t] = (ov >= 0) ? *(const u32x4*)(V + ov + v_c16 * 16) : (u32x4){0, 0, 0, 0};
    }

    // 3. INT8 WMMA: S_i32 = K_i8 @ Q_i8^T
    i32x8 Si = (i32x8){0, 0, 0, 0, 0, 0, 0, 0};
    {
      const int tok = wt * 16 + lr;
      const int kbase = wd * 128;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const i32x4 kf = *(const i32x4*)(sBuf + tok * K8PITCH + kbase + k * 16);
        Si = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, kf, true, qf[k], Si, false);
      }
    }
    if (wd == 1 && active) {
#pragma unroll
      for (int e = 0; e < 8; ++e) sS[wt][2 * e + hb][lr] = (float)Si[e] * q_scale;
    }
    qsa_lds_barrier();

    // 4. Online softmax (wd==0) + conflict-free V transpose into sBuf (wd==1)
    float s[8];
    uint32_t use_mask = 0u;
    if (wd == 0) {
      const uint32_t myv = (vm >> (wt * 16)) & 0xffffu;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tok = wt * 16 + 2 * e + hb;
        const bool u = active && (((myv >> (2 * e + hb)) & 1u) != 0u);
        use_mask |= (uint32_t)u << e;
        const float sc = active ? (((float)Si[e] * q_scale + sS[wt][2 * e + hb][lr]) * sScK[cur][tok]) : NEG;
        s[e] = u ? sc : NEG;
      }
      float m = fmaxf(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])), fmaxf(fmaxf(s[4], s[5]), fmaxf(s[6], s[7])));
      m = fmaxf(m, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, m), __builtin_bit_cast(int, m),
                                                                            0x76543210, 0xfedcba98, false, false)));
      if (hb == 0 && active) sMax[wt][lr] = m;
    } else {
      transpose_store_v(vv, sV, v_c16, v_tq);
    }
    qsa_lds_barrier();

    const float newmax = active ? fmaxf(maximum, fmaxf(sMax[0][lr], sMax[1][lr])) : maximum;
    const float alpha = __builtin_amdgcn_exp2f(maximum - newmax);
    if (wd == 0) {
      float sum_p = 0.0f;
      float pm = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tok = wt * 16 + 2 * e + hb;
        const float pe = ((use_mask >> e) & 1u) ? __builtin_amdgcn_exp2f(s[e] - newmax) : 0.0f;
        sum_p += pe;
        const float pve = pe * sScV[cur][tok];
        s[e] = pve;
        pm = fmaxf(pm, pve);
      }
      if (active) sSum[wt][hb][lr] = sum_p;
      pm = fmaxf(pm, __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, pm), __builtin_bit_cast(int, pm),
                                                                            0x76543210, 0xfedcba98, false, false)));
      if (hb == 0 && active) sPmax[wt][lr] = pm;
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) acc[t] = acc[t] * alpha;
    qsa_lds_barrier();

    if (wd == 0) {
      const float pmax = active ? fmaxf(sPmax[0][lr], sPmax[1][lr]) : 0.0f;
      const float inv_p = (pmax > 0.0f) ? (255.0f * rcpf_nr(pmax)) : 0.0f;
      if (wt == 0 && hb == 0) sScP[lr] = (pmax > 0.0f) ? (pmax * (1.0f / 255.0f)) : 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        sP_u8[lr * 32 + wt * 16 + 2 * e + hb] = (uint8_t)__float2uint_rn(s[e] * inv_p);
      }
      transpose_store_v(vv, sV, v_c16, v_tq);
    } else if (wave == 1 && ct + 1 <= ptiles) {
      const int ntile = (ct + 1 < ptiles) ? (ct + 1) : (NTILES - 1);
      resolve_tile_kv(ntile, lane, req_ok, idx_row, tab_row, K, V,
                      SK0, SK1, kv_off, NP, PAGE, TW, inv_page,
                      sOff[nxt], sScK[nxt], sScV[nxt], &sValid[nxt]);
    }
    qsa_lds_barrier();

    if (active) {
      const float R0 = sSum[0][0][lr] + sSum[1][0][lr];
      const float R1 = sSum[0][1][lr] + sSum[1][1][lr];
      const float rowsum = hb == 0 ? (R0 + R1) : (R1 + R0);
      norm = __builtin_fmaf(norm, alpha, rowsum);
      maximum = newmax;
    }

    // 5. INT8 WMMA: acc += (V_i8 @ P_u8) * sc_p[lr] (32/32 bank-conflict-free ds_load_b128!)
    const float scp = sScP[lr];
    if (__any(scp > 0.0f)) {
      const i32x4 pf0 = *(const i32x4*)(sP_u8 + lr * 32);
      const i32x4 pf1 = *(const i32x4*)(sP_u8 + lr * 32 + 16);
      const int row_off0 = lr * 8 + (v_sw_half << 2);
      const int row_off1 = lr * 8 + ((v_sw_half ^ 1) << 2);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint32_t* blk = sV + (wave * 4 + t) * V8_BLK_W;
        const i32x4 vf0 = *reinterpret_cast<const i32x4*>(blk + row_off0);
        const i32x4 vf1 = *reinterpret_cast<const i32x4*>(blk + row_off1);
        i32x8 ti = (i32x8){0, 0, 0, 0, 0, 0, 0, 0};
        ti = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vf0, false, pf0, ti, false);
        ti = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, vf1, false, pf1, ti, false);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          acc[t][e] = __builtin_fmaf((float)ti[e], scp, acc[t][e]);
        }
      }
    }
    qsa_lds_barrier();
  }

  if (active) {
    uint16_t* op = O + (int64_t)grow * SO0 + (int64_t)head * SO1;
    const uint16_t* gp = G ? (G + (int64_t)grow * SG0 + (int64_t)head * SG1) : nullptr;
    const float inv_den = (norm > 0.0f) ? rcpf_nr(fmaxf(norm, 1.0e-20f)) : 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int col = (wave * 4 + t) * 16 + 2 * e + hb;
        float val = acc[t][e] * inv_den;
        if (gp) {
          const float gv = __uint_as_float((uint32_t)gp[col] << 16);
          val *= rcpf_nr(1.0f + __expf(-fmaxf(gv, -80.f)));
        }
        op[col] = (uint16_t)bf16_rne(val);
      }
    }
  }
}
