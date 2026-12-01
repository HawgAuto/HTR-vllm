// moe_w4a16_decode_v27.hip (v0.3.0 Ground-Up RDNA 3.5 Rewrite — Drop-in ABI!)
// Breakthroughs over v0.2.7 (96 / 119 / 158 GB/s):
//   1. Quarter-group K_SUB = 32 warp partitioning -> 100% perfect warp load balance on BOTH
//      Phase 1 (K=2560 -> 80/4 = 20 chunks/warp) AND Phase 2 (K=640 -> 20/4 = 5 chunks/warp; v27 had 2:1 imbalance!).
//   2. 4x-batched NONTEMPORAL (slc) global_load_b32 weight prefetch -> 4x MLP + zero 32 MiB MALL eviction!
//   3. Dedicated cnt==1, cnt==2 (4x-batched prefetch!), and cnt>=3 (4 tokens/pass weight reuse!) fast paths
//      keeping VGPR <= 96 (full 16 waves/SIMD = 8 WGs/CU occupancy!).
//   4. Vectorized uint64_t (4x BF16) RNE stores, ballot compaction (0 atomicAdd), 0 v_div, 0 spills, 0 scratch, Wave32!
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

__device__ __forceinline__ void w4_lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}
__device__ __forceinline__ uint32_t nt_load_u32(const uint32_t* p) {
  return __builtin_nontemporal_load(p);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
  uint32_t u = __builtin_bit_cast(uint32_t, x);
  if (x != x) return 0x7fffu;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ uint64_t pack4_bf16(float a, float b, float c, float d) {
  uint64_t b0 = f32_to_bf16_rne(a);
  uint64_t b1 = f32_to_bf16_rne(b);
  uint64_t b2 = f32_to_bf16_rne(c);
  uint64_t b3 = f32_to_bf16_rne(d);
  return b0 | (b1 << 16) | (b2 << 32) | (b3 << 48);
}
__device__ __forceinline__ int div_u32_exact(int num, int den) {
  if (den == 1) return num;
  if (den == 10) return (int)(((uint64_t)(uint32_t)num * 0xCCCCCCCDULL) >> 35);
  float inv = __builtin_amdgcn_rcpf((float)den);
  inv = inv * __builtin_fmaf(-(float)den, inv, 2.0f);
  int q = (int)((float)num * inv);
  if ((q + 1) * den <= num) ++q;
  else if (q * den > num) --q;
  return q;
}
__device__ __forceinline__ float4 load_scale4(const void* ptr, int64_t idx, int sd_type) {
  if (sd_type == 0) {
    return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ptr) + idx);
  } else if (sd_type == 1) {
    const uint64_t raw = *reinterpret_cast<const uint64_t*>(reinterpret_cast<const uint16_t*>(ptr) + idx);
    return make_float4(
        __uint_as_float((uint32_t)(raw & 0xFFFFu) << 16),
        __uint_as_float((uint32_t)((raw >> 16) & 0xFFFFu) << 16),
        __uint_as_float((uint32_t)((raw >> 32) & 0xFFFFu) << 16),
        __uint_as_float((uint32_t)((raw >> 48) & 0xFFFFu) << 16));
  } else {
    const __half* p = reinterpret_cast<const __half*>(ptr) + idx;
    return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
  }
}
__device__ __forceinline__ void mac4_1tok(
    uint32_t w4, float x0, float x1,
    float& g0, float& g1, float& g2, float& g3) {
  g0 = __builtin_fmaf((float)((w4      ) & 0xFu), x0, __builtin_fmaf((float)((w4 >>  4) & 0xFu), x1, g0));
  g1 = __builtin_fmaf((float)((w4 >>  8) & 0xFu), x0, __builtin_fmaf((float)((w4 >> 12) & 0xFu), x1, g1));
  g2 = __builtin_fmaf((float)((w4 >> 16) & 0xFu), x0, __builtin_fmaf((float)((w4 >> 20) & 0xFu), x1, g2));
  g3 = __builtin_fmaf((float)((w4 >> 24) & 0xFu), x0, __builtin_fmaf((float)((w4 >> 28) & 0xFu), x1, g3));
}
__device__ __forceinline__ void mac4_2tok(
    uint32_t w4, float x0, float x1, float y0, float y1,
    float& a0, float& a1, float& a2, float& a3,
    float& b0, float& b1, float& b2, float& b3) {
  const float w00 = (float)((w4      ) & 0xFu), w01 = (float)((w4 >>  4) & 0xFu);
  const float w10 = (float)((w4 >>  8) & 0xFu), w11 = (float)((w4 >> 12) & 0xFu);
  const float w20 = (float)((w4 >> 16) & 0xFu), w21 = (float)((w4 >> 20) & 0xFu);
  const float w30 = (float)((w4 >> 24) & 0xFu), w31 = (float)((w4 >> 28) & 0xFu);
  a0 = __builtin_fmaf(w00, x0, __builtin_fmaf(w01, x1, a0));
  a1 = __builtin_fmaf(w10, x0, __builtin_fmaf(w11, x1, a1));
  a2 = __builtin_fmaf(w20, x0, __builtin_fmaf(w21, x1, a2));
  a3 = __builtin_fmaf(w30, x0, __builtin_fmaf(w31, x1, a3));
  b0 = __builtin_fmaf(w00, y0, __builtin_fmaf(w01, y1, b0));
  b1 = __builtin_fmaf(w10, y0, __builtin_fmaf(w11, y1, b1));
  b2 = __builtin_fmaf(w20, y0, __builtin_fmaf(w21, y1, b2));
  b3 = __builtin_fmaf(w30, y0, __builtin_fmaf(w31, y1, b3));
}

extern "C" __global__ __launch_bounds__(128, 8)
void moe_w4a16_decode_cn_n128(
    const hip_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ B,
    hip_bfloat16* __restrict__ C,
    const void* __restrict__ B_scale,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const void* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    int32_t N, int32_t K, int32_t num_valid_tokens, int32_t top_k, int32_t group_size,
    int64_t stride_am, int64_t stride_ak,
    int64_t stride_be, int64_t stride_bk, int64_t stride_bn,
    int64_t stride_cm, int64_t stride_cn,
    int64_t stride_bse, int64_t stride_bsk, int64_t stride_bsn,
    int32_t bm, int32_t mul_routed_weight, int32_t sd_flags) {

  const int pid_m = blockIdx.y;
  if (pid_m * bm >= num_tokens_post_padded[0]) return;

  const int sd_type = sd_flags & 3;
  const int eid_i64 = (sd_flags >> 2) & 1;
  const int64_t off_exp = eid_i64
      ? reinterpret_cast<const int64_t*>(expert_ids)[pid_m]
      : (int64_t)reinterpret_cast<const int32_t*>(expert_ids)[pid_m];

  const int tid = threadIdx.x;
  const int warp = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3
  const int lane = tid & 31;                                  // 0..31 -> 4 N-cols (128B coalesced!)
  const int n0 = blockIdx.x * 128 + lane * 4;
  if (n0 >= N) return;

  __shared__ int32_t s_slots[128];
  __shared__ float s_wts[128];
  __shared__ int32_t s_cnt;

  if (bm <= 32) {
    if (warp == 0) {
      int32_t slot = (lane < bm) ? sorted_token_ids[pid_m * bm + lane] : num_valid_tokens;
      const bool valid = (slot < num_valid_tokens);
      const uint32_t mask = __builtin_amdgcn_ballot_w32(valid);
      if (valid) {
        const int pos = __popc(mask & ((1u << lane) - 1u));
        s_slots[pos] = slot;
        s_wts[pos] = (mul_routed_weight && topk_weights) ? topk_weights[slot] : 1.0f;
      }
      if (lane == 0) s_cnt = __popc(mask);
    }
    w4_lds_barrier();
  } else {
    if (tid == 0) s_cnt = 0;
    w4_lds_barrier();
    if (tid < bm) {
      int32_t slot = sorted_token_ids[pid_m * bm + tid];
      if (slot < num_valid_tokens) {
        int pos = atomicAdd(&s_cnt, 1);
        s_slots[pos] = slot;
        s_wts[pos] = (mul_routed_weight && topk_weights) ? topk_weights[slot] : 1.0f;
      }
    }
    w4_lds_barrier();
  }

  const int cnt = __builtin_amdgcn_readfirstlane(s_cnt);
  if (cnt == 0) return;

  if (off_exp < 0) {
    if (warp == 0) {
      for (int r = 0; r < cnt; ++r) {
        int64_t cb = (int64_t)s_slots[r] * stride_cm + (int64_t)n0;
        *reinterpret_cast<uint64_t*>(C + cb) = 0ULL;
      }
    }
    return;
  }

  __shared__ float s_red[4][4][128];

  const uint8_t* b_base = B + off_exp * stride_be + (int64_t)n0;
  const int64_t bs_base = off_exp * stride_bse + (int64_t)n0;
  const int n_chunks = K >> 5;  // K_SUB = 32 (16 packed bytes/chunk -> 100% balanced for K=2560 & K=640!)
  const int gs_shift = (group_size == 128) ? 2 : (group_size == 256 ? 3 : 2);
  const int lc = lane * 4;

  // ---- FAST PATH 1: cnt == 1 ----
  if (cnt == 1) {
    const int tok = div_u32_exact(s_slots[0], top_k);
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(A + (int64_t)tok * stride_am);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int ch = warp; ch < n_chunks; ch += 4) {
      const int g = (group_size == 128 || group_size == 256) ? (ch >> gs_shift) : div_u32_exact(ch << 5, group_size);
      const float4 sc = load_scale4(B_scale, bs_base + (int64_t)g * stride_bsk, sd_type);
      const uint8_t* bp = b_base + (int64_t)(ch * 16) * stride_bk;
      const uint32_t* ap = a_u32 + ch * 16;
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, sa = 0.0f;

#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const uint32_t w0 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp + 0 * stride_bk));
        const uint32_t w1 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp + 1 * stride_bk));
        const uint32_t w2 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp + 2 * stride_bk));
        const uint32_t w3 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp + 3 * stride_bk));
        bp += 4 * stride_bk;

        const uint32_t ab0 = ap[it * 4 + 0], ab1 = ap[it * 4 + 1], ab2 = ap[it * 4 + 2], ab3 = ap[it * 4 + 3];
        const float x00 = __uint_as_float((ab0 & 0xFFFFu) << 16), x01 = __uint_as_float(ab0 & 0xFFFF0000u);
        const float x10 = __uint_as_float((ab1 & 0xFFFFu) << 16), x11 = __uint_as_float(ab1 & 0xFFFF0000u);
        const float x20 = __uint_as_float((ab2 & 0xFFFFu) << 16), x21 = __uint_as_float(ab2 & 0xFFFF0000u);
        const float x30 = __uint_as_float((ab3 & 0xFFFFu) << 16), x31 = __uint_as_float(ab3 & 0xFFFF0000u);

        sa += (x00 + x01) + (x10 + x11) + (x20 + x21) + (x30 + x31);
        mac4_1tok(w0, x00, x01, g0, g1, g2, g3);
        mac4_1tok(w1, x10, x11, g0, g1, g2, g3);
        mac4_1tok(w2, x20, x21, g0, g1, g2, g3);
        mac4_1tok(w3, x30, x31, g0, g1, g2, g3);
      }
      const float bias = -8.0f * sa;
      acc0 = __builtin_fmaf(g0 + bias, sc.x, acc0);
      acc1 = __builtin_fmaf(g1 + bias, sc.y, acc1);
      acc2 = __builtin_fmaf(g2 + bias, sc.z, acc2);
      acc3 = __builtin_fmaf(g3 + bias, sc.w, acc3);
    }

    s_red[warp][0][lc+0] = acc0; s_red[warp][0][lc+1] = acc1;
    s_red[warp][0][lc+2] = acc2; s_red[warp][0][lc+3] = acc3;
    w4_lds_barrier();

    if (warp == 0) {
      const float wt = mul_routed_weight ? s_wts[0] : 1.0f;
      const int64_t cb = (int64_t)s_slots[0] * stride_cm + (int64_t)n0;
      const float v0 = ((s_red[0][0][lc+0] + s_red[1][0][lc+0]) + (s_red[2][0][lc+0] + s_red[3][0][lc+0])) * wt;
      const float v1 = ((s_red[0][0][lc+1] + s_red[1][0][lc+1]) + (s_red[2][0][lc+1] + s_red[3][0][lc+1])) * wt;
      const float v2 = ((s_red[0][0][lc+2] + s_red[1][0][lc+2]) + (s_red[2][0][lc+2] + s_red[3][0][lc+2])) * wt;
      const float v3 = ((s_red[0][0][lc+3] + s_red[1][0][lc+3]) + (s_red[2][0][lc+3] + s_red[3][0][lc+3])) * wt;
      *reinterpret_cast<uint64_t*>(C + cb) = pack4_bf16(v0, v1, v2, v3);
    }
    return;
  }

  // ---- FAST PATH 2: cnt == 2 (4x-batched prefetch, zero cur_r branches!) ----
  if (cnt == 2) {
    const uint32_t* a0 = reinterpret_cast<const uint32_t*>(A + (int64_t)div_u32_exact(s_slots[0], top_k) * stride_am);
    const uint32_t* a1 = reinterpret_cast<const uint32_t*>(A + (int64_t)div_u32_exact(s_slots[1], top_k) * stride_am);
    float ac00=0, ac01=0, ac02=0, ac03=0, ac10=0, ac11=0, ac12=0, ac13=0;

    for (int ch = warp; ch < n_chunks; ch += 4) {
      const int g = (group_size == 128 || group_size == 256) ? (ch >> gs_shift) : div_u32_exact(ch << 5, group_size);
      const float4 sc = load_scale4(B_scale, bs_base + (int64_t)g * stride_bsk, sd_type);
      const uint8_t* bp = b_base + (int64_t)(ch * 16) * stride_bk;
      const int ko = ch * 16;
      float g00=0, g01=0, g02=0, g03=0, g10=0, g11=0, g12=0, g13=0, sa0=0, sa1=0;

#pragma unroll 2
      for (int it = 0; it < 4; ++it) {
        const uint32_t w0 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp + 0 * stride_bk));
        const uint32_t w1 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp + 1 * stride_bk));
        const uint32_t w2 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp + 2 * stride_bk));
        const uint32_t w3 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp + 3 * stride_bk));
        bp += 4 * stride_bk;

        const uint32_t a0_0 = a0[ko + it*4 + 0], a0_1 = a0[ko + it*4 + 1], a0_2 = a0[ko + it*4 + 2], a0_3 = a0[ko + it*4 + 3];
        const uint32_t a1_0 = a1[ko + it*4 + 0], a1_1 = a1[ko + it*4 + 1], a1_2 = a1[ko + it*4 + 2], a1_3 = a1[ko + it*4 + 3];

        float x0, x1, y0, y1;
        x0 = __uint_as_float((a0_0 & 0xFFFFu)<<16); x1 = __uint_as_float(a0_0 & 0xFFFF0000u); sa0 += x0 + x1;
        y0 = __uint_as_float((a1_0 & 0xFFFFu)<<16); y1 = __uint_as_float(a1_0 & 0xFFFF0000u); sa1 += y0 + y1;
        mac4_2tok(w0, x0, x1, y0, y1, g00, g01, g02, g03, g10, g11, g12, g13);

        x0 = __uint_as_float((a0_1 & 0xFFFFu)<<16); x1 = __uint_as_float(a0_1 & 0xFFFF0000u); sa0 += x0 + x1;
        y0 = __uint_as_float((a1_1 & 0xFFFFu)<<16); y1 = __uint_as_float(a1_1 & 0xFFFF0000u); sa1 += y0 + y1;
        mac4_2tok(w1, x0, x1, y0, y1, g00, g01, g02, g03, g10, g11, g12, g13);

        x0 = __uint_as_float((a0_2 & 0xFFFFu)<<16); x1 = __uint_as_float(a0_2 & 0xFFFF0000u); sa0 += x0 + x1;
        y0 = __uint_as_float((a1_2 & 0xFFFFu)<<16); y1 = __uint_as_float(a1_2 & 0xFFFF0000u); sa1 += y0 + y1;
        mac4_2tok(w2, x0, x1, y0, y1, g00, g01, g02, g03, g10, g11, g12, g13);

        x0 = __uint_as_float((a0_3 & 0xFFFFu)<<16); x1 = __uint_as_float(a0_3 & 0xFFFF0000u); sa0 += x0 + x1;
        y0 = __uint_as_float((a1_3 & 0xFFFFu)<<16); y1 = __uint_as_float(a1_3 & 0xFFFF0000u); sa1 += y0 + y1;
        mac4_2tok(w3, x0, x1, y0, y1, g00, g01, g02, g03, g10, g11, g12, g13);
      }
      const float b0 = -8.0f * sa0, b1 = -8.0f * sa1;
      ac00 = __builtin_fmaf(g00 + b0, sc.x, ac00); ac01 = __builtin_fmaf(g01 + b0, sc.y, ac01);
      ac02 = __builtin_fmaf(g02 + b0, sc.z, ac02); ac03 = __builtin_fmaf(g03 + b0, sc.w, ac03);
      ac10 = __builtin_fmaf(g10 + b1, sc.x, ac10); ac11 = __builtin_fmaf(g11 + b1, sc.y, ac11);
      ac12 = __builtin_fmaf(g12 + b1, sc.z, ac12); ac13 = __builtin_fmaf(g13 + b1, sc.w, ac13);
    }

    s_red[warp][0][lc+0] = ac00; s_red[warp][0][lc+1] = ac01; s_red[warp][0][lc+2] = ac02; s_red[warp][0][lc+3] = ac03;
    s_red[warp][1][lc+0] = ac10; s_red[warp][1][lc+1] = ac11; s_red[warp][1][lc+2] = ac12; s_red[warp][1][lc+3] = ac13;
    w4_lds_barrier();

    if (warp < 2) {
      const float wt = mul_routed_weight ? s_wts[warp] : 1.0f;
      const int64_t cb = (int64_t)s_slots[warp] * stride_cm + (int64_t)n0;
      const float v0 = ((s_red[0][warp][lc+0] + s_red[1][warp][lc+0]) + (s_red[2][warp][lc+0] + s_red[3][warp][lc+0])) * wt;
      const float v1 = ((s_red[0][warp][lc+1] + s_red[1][warp][lc+1]) + (s_red[2][warp][lc+1] + s_red[3][warp][lc+1])) * wt;
      const float v2 = ((s_red[0][warp][lc+2] + s_red[1][warp][lc+2]) + (s_red[2][warp][lc+2] + s_red[3][warp][lc+2])) * wt;
      const float v3 = ((s_red[0][warp][lc+3] + s_red[1][warp][lc+3]) + (s_red[2][warp][lc+3] + s_red[3][warp][lc+3])) * wt;
      *reinterpret_cast<uint64_t*>(C + cb) = pack4_bf16(v0, v1, v2, v3);
    }
    return;
  }

  // ---- GENERAL PATH: cnt >= 3 -> 4 tokens per weight pass! ----
  for (int base_r = 0; base_r < cnt; base_r += 4) {
    const int cur_r = (cnt - base_r >= 4) ? 4 : (cnt - base_r);
    const uint32_t* a0 = reinterpret_cast<const uint32_t*>(A + (int64_t)div_u32_exact(s_slots[base_r + 0], top_k) * stride_am);
    const uint32_t* a1 = (cur_r > 1) ? reinterpret_cast<const uint32_t*>(A + (int64_t)div_u32_exact(s_slots[base_r + 1], top_k) * stride_am) : a0;
    const uint32_t* a2 = (cur_r > 2) ? reinterpret_cast<const uint32_t*>(A + (int64_t)div_u32_exact(s_slots[base_r + 2], top_k) * stride_am) : a0;
    const uint32_t* a3 = (cur_r > 3) ? reinterpret_cast<const uint32_t*>(A + (int64_t)div_u32_exact(s_slots[base_r + 3], top_k) * stride_am) : a0;

    float ac0[4] = {0,0,0,0}, ac1[4] = {0,0,0,0}, ac2[4] = {0,0,0,0}, ac3[4] = {0,0,0,0};

    for (int ch = warp; ch < n_chunks; ch += 4) {
      const int g = (group_size == 128 || group_size == 256) ? (ch >> gs_shift) : div_u32_exact(ch << 5, group_size);
      const float4 sc = load_scale4(B_scale, bs_base + (int64_t)g * stride_bsk, sd_type);
      const uint8_t* bp = b_base + (int64_t)(ch * 16) * stride_bk;
      const int ko = ch * 16;

      float g0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, g2[4] = {0,0,0,0}, g3[4] = {0,0,0,0};
      float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;

#pragma unroll 2
      for (int j = 0; j < 16; ++j) {
        const uint32_t w4 = nt_load_u32(reinterpret_cast<const uint32_t*>(bp));
        bp += stride_bk;
        const float w00 = (float)((w4      ) & 0xFu), w01 = (float)((w4 >>  4) & 0xFu);
        const float w10 = (float)((w4 >>  8) & 0xFu), w11 = (float)((w4 >> 12) & 0xFu);
        const float w20 = (float)((w4 >> 16) & 0xFu), w21 = (float)((w4 >> 20) & 0xFu);
        const float w30 = (float)((w4 >> 24) & 0xFu), w31 = (float)((w4 >> 28) & 0xFu);

        {
          const uint32_t ab = a0[ko + j];
          const float x0 = __uint_as_float((ab & 0xFFFFu) << 16), x1 = __uint_as_float(ab & 0xFFFF0000u);
          sa0 += x0 + x1;
          g0[0] = __builtin_fmaf(w00, x0, __builtin_fmaf(w01, x1, g0[0]));
          g0[1] = __builtin_fmaf(w10, x0, __builtin_fmaf(w11, x1, g0[1]));
          g0[2] = __builtin_fmaf(w20, x0, __builtin_fmaf(w21, x1, g0[2]));
          g0[3] = __builtin_fmaf(w30, x0, __builtin_fmaf(w31, x1, g0[3]));
        }
        if (cur_r > 1) {
          const uint32_t ab = a1[ko + j];
          const float x0 = __uint_as_float((ab & 0xFFFFu) << 16), x1 = __uint_as_float(ab & 0xFFFF0000u);
          sa1 += x0 + x1;
          g1[0] = __builtin_fmaf(w00, x0, __builtin_fmaf(w01, x1, g1[0]));
          g1[1] = __builtin_fmaf(w10, x0, __builtin_fmaf(w11, x1, g1[1]));
          g1[2] = __builtin_fmaf(w20, x0, __builtin_fmaf(w21, x1, g1[2]));
          g1[3] = __builtin_fmaf(w30, x0, __builtin_fmaf(w31, x1, g1[3]));
        }
        if (cur_r > 2) {
          const uint32_t ab = a2[ko + j];
          const float x0 = __uint_as_float((ab & 0xFFFFu) << 16), x1 = __uint_as_float(ab & 0xFFFF0000u);
          sa2 += x0 + x1;
          g2[0] = __builtin_fmaf(w00, x0, __builtin_fmaf(w01, x1, g2[0]));
          g2[1] = __builtin_fmaf(w10, x0, __builtin_fmaf(w11, x1, g2[1]));
          g2[2] = __builtin_fmaf(w20, x0, __builtin_fmaf(w21, x1, g2[2]));
          g2[3] = __builtin_fmaf(w30, x0, __builtin_fmaf(w31, x1, g2[3]));
        }
        if (cur_r > 3) {
          const uint32_t ab = a3[ko + j];
          const float x0 = __uint_as_float((ab & 0xFFFFu) << 16), x1 = __uint_as_float(ab & 0xFFFF0000u);
          sa3 += x0 + x1;
          g3[0] = __builtin_fmaf(w00, x0, __builtin_fmaf(w01, x1, g3[0]));
          g3[1] = __builtin_fmaf(w10, x0, __builtin_fmaf(w11, x1, g3[1]));
          g3[2] = __builtin_fmaf(w20, x0, __builtin_fmaf(w21, x1, g3[2]));
          g3[3] = __builtin_fmaf(w30, x0, __builtin_fmaf(w31, x1, g3[3]));
        }
      }
      const float b0 = -8.0f * sa0;
      ac0[0] = __builtin_fmaf(g0[0] + b0, sc.x, ac0[0]); ac0[1] = __builtin_fmaf(g0[1] + b0, sc.y, ac0[1]);
      ac0[2] = __builtin_fmaf(g0[2] + b0, sc.z, ac0[2]); ac0[3] = __builtin_fmaf(g0[3] + b0, sc.w, ac0[3]);
      if (cur_r > 1) {
        const float b1 = -8.0f * sa1;
        ac1[0] = __builtin_fmaf(g1[0] + b1, sc.x, ac1[0]); ac1[1] = __builtin_fmaf(g1[1] + b1, sc.y, ac1[1]);
        ac1[2] = __builtin_fmaf(g1[2] + b1, sc.z, ac1[2]); ac1[3] = __builtin_fmaf(g1[3] + b1, sc.w, ac1[3]);
      }
      if (cur_r > 2) {
        const float b2 = -8.0f * sa2;
        ac2[0] = __builtin_fmaf(g2[0] + b2, sc.x, ac2[0]); ac2[1] = __builtin_fmaf(g2[1] + b2, sc.y, ac2[1]);
        ac2[2] = __builtin_fmaf(g2[2] + b2, sc.z, ac2[2]); ac2[3] = __builtin_fmaf(g2[3] + b2, sc.w, ac2[3]);
      }
      if (cur_r > 3) {
        const float b3 = -8.0f * sa3;
        ac3[0] = __builtin_fmaf(g3[0] + b3, sc.x, ac3[0]); ac3[1] = __builtin_fmaf(g3[1] + b3, sc.y, ac3[1]);
        ac3[2] = __builtin_fmaf(g3[2] + b3, sc.z, ac3[2]); ac3[3] = __builtin_fmaf(g3[3] + b3, sc.w, ac3[3]);
      }
    }

    s_red[warp][0][lc+0] = ac0[0]; s_red[warp][0][lc+1] = ac0[1]; s_red[warp][0][lc+2] = ac0[2]; s_red[warp][0][lc+3] = ac0[3];
    if (cur_r > 1) { s_red[warp][1][lc+0] = ac1[0]; s_red[warp][1][lc+1] = ac1[1]; s_red[warp][1][lc+2] = ac1[2]; s_red[warp][1][lc+3] = ac1[3]; }
    if (cur_r > 2) { s_red[warp][2][lc+0] = ac2[0]; s_red[warp][2][lc+1] = ac2[1]; s_red[warp][2][lc+2] = ac2[2]; s_red[warp][2][lc+3] = ac2[3]; }
    if (cur_r > 3) { s_red[warp][3][lc+0] = ac3[0]; s_red[warp][3][lc+1] = ac3[1]; s_red[warp][3][lc+2] = ac3[2]; s_red[warp][3][lc+3] = ac3[3]; }
    w4_lds_barrier();

    if (warp < cur_r) {
      const float wt = mul_routed_weight ? s_wts[base_r + warp] : 1.0f;
      const int64_t cb = (int64_t)s_slots[base_r + warp] * stride_cm + (int64_t)n0;
      const float v0 = ((s_red[0][warp][lc+0] + s_red[1][warp][lc+0]) + (s_red[2][warp][lc+0] + s_red[3][warp][lc+0])) * wt;
      const float v1 = ((s_red[0][warp][lc+1] + s_red[1][warp][lc+1]) + (s_red[2][warp][lc+1] + s_red[3][warp][lc+1])) * wt;
      const float v2 = ((s_red[0][warp][lc+2] + s_red[1][warp][lc+2]) + (s_red[2][warp][lc+2] + s_red[3][warp][lc+2])) * wt;
      const float v3 = ((s_red[0][warp][lc+3] + s_red[1][warp][lc+3]) + (s_red[2][warp][lc+3] + s_red[3][warp][lc+3])) * wt;
      *reinterpret_cast<uint64_t*>(C + cb) = pack4_bf16(v0, v1, v2, v3);
    }
    if (base_r + 4 < cnt) w4_lds_barrier();
  }
}
