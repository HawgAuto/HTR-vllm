// qsa_main_prepare_aot.hip — v0.3.0 AOT gfx1151 Wave32 HIP for QSA main prepare (BF16 & fused KV8 INT8).
// Handles D=256, ROT=64 (HALF=32 = 1 Wave32): lane 0..31 owns 8 dims (lane + 32*k, k=0..7).
// v0.3.0 upgrades:
//   - 6-op zero-LDS DPP warp_sum32 & warp_max32
//   - table_free==2: float64 inv_freq/(2*pi) + rint/floor range reduction + 1-cycle v_sin_f32 / v_cos_f32
//   - qsa_main_prepare_kv8_d256_rot64: fuses Q/K RMSNorm + table-free RoPE + gate + INT8 KV8 quant/write
//     (eliminates _project_qkv_gate + write_int8 Triton + 512 MiB..1 GiB cos_sin_cache!)
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float((uint32_t)u << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
  uint32_t out = ((u & 0x7fffffffu) > 0x7f800000u) ? (u | 0x00400000u) : r;
  return (uint16_t)(out >> 16);
}
template <int CTRL> __device__ __forceinline__ float dpp_add(float v) {
  int iv = __builtin_bit_cast(int, v);
  int ov = __builtin_amdgcn_update_dpp(0, iv, CTRL, 0xf, 0xf, true);
  return v + __builtin_bit_cast(float, ov);
}
__device__ __forceinline__ float warp_sum32(float v) {
  v = dpp_add<0x161>(v);  // row_xmask:1
  v = dpp_add<0x162>(v);  // row_xmask:2
  v = dpp_add<0x164>(v);  // row_xmask:4
  v = dpp_add<0x168>(v);  // row_xmask:8
  int iv = __builtin_bit_cast(int, v);
  int hi = (int)__builtin_amdgcn_permlanex16((unsigned)iv, (unsigned)iv, 0u, 0u, false, false);
  return v + __builtin_bit_cast(float, hi);
}
template <int CTRL> __device__ __forceinline__ float dpp_max(float v) {
  int iv = __builtin_bit_cast(int, v);
  int ov = __builtin_amdgcn_update_dpp(0, iv, CTRL, 0xf, 0xf, true);
  return fmaxf(v, __builtin_bit_cast(float, ov));
}
__device__ __forceinline__ float warp_max32(float v) {
  v = dpp_max<0x161>(v);
  v = dpp_max<0x162>(v);
  v = dpp_max<0x164>(v);
  v = dpp_max<0x168>(v);
  int iv = __builtin_bit_cast(int, v);
  int hi = (int)__builtin_amdgcn_permlanex16((unsigned)iv, (unsigned)iv, 0u, 0u, false, false);
  return fmaxf(v, __builtin_bit_cast(float, hi));
}
__device__ __forceinline__ float rcpf_nr(float x) {
  float r = __builtin_amdgcn_rcpf(x);
  return r * __builtin_fmaf(-x, r, 2.0f);
}
__device__ __forceinline__ void rope_cos_sin(
    int64_t pos, int lane, int cs_stride, int table_free, float mscale,
    const uint16_t* __restrict__ cos_sin_ptr,
    const void* __restrict__ inv_freq_ptr,
    float& c_val, float& s_val) {
  if (table_free == 2) {
    // Exact float64 inv_freq / (2*pi) -> fractional turn in [0, 1) -> 1-cycle v_sin_f32 / v_cos_f32
    double turns = static_cast<double>(pos) * reinterpret_cast<const double*>(inv_freq_ptr)[lane];
    float frac = static_cast<float>(turns - floor(turns));
    float sc = __builtin_amdgcn_cosf(frac);
    float ss = __builtin_amdgcn_sinf(frac);
    c_val = bf16_to_f32(f32_to_bf16_rne(sc * mscale));
    s_val = bf16_to_f32(f32_to_bf16_rne(ss * mscale));
  } else if (table_free == 1) {
    float ang = static_cast<float>(pos) * reinterpret_cast<const float*>(inv_freq_ptr)[lane];
    float sc, ss;
    sincosf(ang, &ss, &sc);
    c_val = bf16_to_f32(f32_to_bf16_rne(sc * mscale));
    s_val = bf16_to_f32(f32_to_bf16_rne(ss * mscale));
  } else {
    c_val = bf16_to_f32(cos_sin_ptr[pos * cs_stride + lane]);
    s_val = bf16_to_f32(cos_sin_ptr[pos * cs_stride + 32 + lane]);
  }
}

__device__ __forceinline__ int64_t resolve_mrope_pos(
    const int64_t* __restrict__ pos_ptr, int64_t pos_stride_axis, int64_t pos_stride_token,
    int64_t token, int lane, int is_2d_pos, int mrope_h, int mrope_w) {
  int64_t pos = pos_ptr[token * pos_stride_token];
  if (is_2d_pos) {
    // lane in 0..31: lane % 3 without div via magic mult (lane * 11) >> 5 == lane / 3 for 0..31
    int q3 = (lane * 11) >> 5;
    int r3 = lane - q3 * 3;
    if (r3 == 1 && lane < 3 * mrope_h) {
      pos = pos_ptr[pos_stride_axis + token * pos_stride_token];
    } else if (r3 == 2 && lane < 3 * mrope_w) {
      pos = pos_ptr[2 * pos_stride_axis + token * pos_stride_token];
    }
  }
  return pos;
}

// 1. BF16 main prepare (Grid: ((num_tokens * (HQ + HK) + 3) / 4, 1, 1), Block: (128, 1, 1))
extern "C" __global__ void __launch_bounds__(128) qsa_main_prepare_d256_rot64(
    const uint16_t* __restrict__ qkv_ptr,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    float eps,
    const uint16_t* __restrict__ cos_sin_ptr,
    const void* __restrict__ inv_freq_ptr,
    float mscale,
    const int64_t* __restrict__ pos_ptr,
    int64_t pos_stride_axis, int64_t pos_stride_token,
    uint16_t* __restrict__ q_out_ptr,
    uint16_t* __restrict__ gate_out_ptr,
    uint16_t* __restrict__ cache_ptr,
    int64_t cache_stride_block, int64_t cache_stride_token, int64_t cache_stride_head,
    const int64_t* __restrict__ slots_ptr,
    int num_tokens, int HQ, int HK, int cs_stride, int page_size,
    int is_2d_pos, int mrope_h, int mrope_w, int table_free) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wave;
  const int num_q_rows = num_tokens * HQ;
  const int total_rows = num_q_rows + num_tokens * HK;
  if (row >= total_rows) return;

  const bool is_k = (row >= num_q_rows);
  const int64_t W = (int64_t)2 * (HQ + HK) * 256;
  int64_t token;
  int head;
  int64_t base;
  const uint16_t* w_ptr;
  if (is_k) {
    const int ki = row - num_q_rows;
    token = (HK == 2) ? (ki >> 1) : (ki / HK);
    head = ki - (int)token * HK;
    base = token * W + (int64_t)2 * HQ * 256 + (int64_t)head * 256;
    w_ptr = k_norm_w;
  } else {
    token = (HQ == 24) ? (int)((((uint64_t)(uint32_t)row) * 0xAAAAAAABull) >> 36) : (row / HQ);
    head = row - (int)token * HQ;
    base = token * W + (int64_t)head * 512;
    w_ptr = q_norm_w;
  }

  float x[8];
  float ssq = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = bf16_to_f32(qkv_ptr[base + k * 32 + lane]);
    x[k] = v;
    ssq = __builtin_fmaf(v, v, ssq);
  }
  const float rs = rsqrtf(warp_sum32(ssq) * (1.0f / 256.0f) + eps);
  const int64_t pos = resolve_mrope_pos(pos_ptr, pos_stride_axis, pos_stride_token, token, lane, is_2d_pos, mrope_h, mrope_w);
  float c_val, s_val;
  rope_cos_sin(pos, lane, cs_stride, table_free, mscale, cos_sin_ptr, inv_freq_ptr, c_val, s_val);

  const float n0 = x[0] * rs * (bf16_to_f32(w_ptr[lane]) + 1.0f);
  const float n1 = x[1] * rs * (bf16_to_f32(w_ptr[32 + lane]) + 1.0f);
  const uint16_t o0 = f32_to_bf16_rne(n0 * c_val - n1 * s_val);
  const uint16_t o1 = f32_to_bf16_rne(n1 * c_val + n0 * s_val);

  if (is_k) {
    const int64_t slot = slots_ptr[token];
    if (slot < 0) return;
    int64_t blk, off;
    if ((page_size & (page_size - 1)) == 0) {
      int sh = __ffs(page_size) - 1;
      blk = slot >> sh;
      off = slot & (page_size - 1);
    } else {
      blk = slot / page_size;
      off = slot - blk * page_size;
    }
    uint16_t* dst = cache_ptr + blk * cache_stride_block + off * cache_stride_token + (int64_t)head * cache_stride_head;
    dst[lane] = o0;
    dst[32 + lane] = o1;
#pragma unroll
    for (int k = 2; k < 8; ++k) {
      dst[k * 32 + lane] = f32_to_bf16_rne(x[k] * rs * (bf16_to_f32(w_ptr[k * 32 + lane]) + 1.0f));
    }
    const uint16_t* v_src = qkv_ptr + token * W + (int64_t)(2 * HQ + HK) * 256 + (int64_t)head * 256;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      dst[256 + k * 32 + lane] = v_src[k * 32 + lane];
    }
  } else {
    const int64_t out_off = (token * HQ + head) * 256;
    uint16_t* qo = q_out_ptr + out_off;
    uint16_t* go = gate_out_ptr + out_off;
    qo[lane] = o0;
    qo[32 + lane] = o1;
#pragma unroll
    for (int k = 2; k < 8; ++k) {
      qo[k * 32 + lane] = f32_to_bf16_rne(x[k] * rs * (bf16_to_f32(w_ptr[k * 32 + lane]) + 1.0f));
    }
    const uint16_t* g_src = qkv_ptr + base + 256;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      go[k * 32 + lane] = g_src[k * 32 + lane];
    }
  }
}

// 2. Fused KV8 (int8_per_token_head) main prepare!
//    cache_ptr is int8* with layout [page, token, head, 520] (stride in bytes: [0..255]=K_i8, [256..259]=k_scale_f32,
//    [260..515]=V_i8, [516..519]=v_scale_f32). Zero LDS, zero spills, zero cos_sin_cache!
extern "C" __global__ void __launch_bounds__(128) qsa_main_prepare_kv8_d256_rot64(
    const uint16_t* __restrict__ qkv_ptr,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    float eps,
    const uint16_t* __restrict__ cos_sin_ptr,
    const void* __restrict__ inv_freq_ptr,
    float mscale,
    const int64_t* __restrict__ pos_ptr,
    int64_t pos_stride_axis, int64_t pos_stride_token,
    uint16_t* __restrict__ q_out_ptr,
    uint16_t* __restrict__ gate_out_ptr,
    int8_t* __restrict__ cache_ptr,
    int64_t cache_stride_block, int64_t cache_stride_token, int64_t cache_stride_head,
    const int64_t* __restrict__ slots_ptr,
    int num_tokens, int HQ, int HK, int cs_stride, int page_size,
    int is_2d_pos, int mrope_h, int mrope_w, int table_free) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wave;
  const int num_q_rows = num_tokens * HQ;
  const int total_rows = num_q_rows + num_tokens * HK;
  if (row >= total_rows) return;

  const bool is_k = (row >= num_q_rows);
  const int64_t W = (int64_t)2 * (HQ + HK) * 256;
  int64_t token;
  int head;
  int64_t base;
  const uint16_t* w_ptr;
  if (is_k) {
    const int ki = row - num_q_rows;
    token = (HK == 2) ? (ki >> 1) : (ki / HK);
    head = ki - (int)token * HK;
    base = token * W + (int64_t)2 * HQ * 256 + (int64_t)head * 256;
    w_ptr = k_norm_w;
  } else {
    token = (HQ == 24) ? (int)((((uint64_t)(uint32_t)row) * 0xAAAAAAABull) >> 36) : (row / HQ);
    head = row - (int)token * HQ;
    base = token * W + (int64_t)head * 512;
    w_ptr = q_norm_w;
  }

  float x[8];
  float ssq = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float v = bf16_to_f32(qkv_ptr[base + k * 32 + lane]);
    x[k] = v;
    ssq = __builtin_fmaf(v, v, ssq);
  }
  const float rs = rsqrtf(warp_sum32(ssq) * (1.0f / 256.0f) + eps);
  const int64_t pos = resolve_mrope_pos(pos_ptr, pos_stride_axis, pos_stride_token, token, lane, is_2d_pos, mrope_h, mrope_w);
  float c_val, s_val;
  rope_cos_sin(pos, lane, cs_stride, table_free, mscale, cos_sin_ptr, inv_freq_ptr, c_val, s_val);

  const float n0 = x[0] * rs * (bf16_to_f32(w_ptr[lane]) + 1.0f);
  const float n1 = x[1] * rs * (bf16_to_f32(w_ptr[32 + lane]) + 1.0f);
  const uint16_t o0 = f32_to_bf16_rne(n0 * c_val - n1 * s_val);
  const uint16_t o1 = f32_to_bf16_rne(n1 * c_val + n0 * s_val);

  if (is_k) {
    const int64_t slot = slots_ptr[token];
    if (slot < 0) return;
    int64_t blk, off;
    if ((page_size & (page_size - 1)) == 0) {
      int sh = __ffs(page_size) - 1;
      blk = slot >> sh;
      off = slot & (page_size - 1);
    } else {
      blk = slot / page_size;
      off = slot - blk * page_size;
    }
    int8_t* dst = cache_ptr + blk * cache_stride_block + off * cache_stride_token + (int64_t)head * cache_stride_head;

    // Quantize K (round through BF16 first to match _project_qkv_gate + write_int8 bit-for-bit!)
    float kf[8];
    kf[0] = bf16_to_f32(o0);
    kf[1] = bf16_to_f32(o1);
    float kmx = fmaxf(fabsf(kf[0]), fabsf(kf[1]));
#pragma unroll
    for (int k = 2; k < 8; ++k) {
      uint16_t ob = f32_to_bf16_rne(x[k] * rs * (bf16_to_f32(w_ptr[k * 32 + lane]) + 1.0f));
      kf[k] = bf16_to_f32(ob);
      kmx = fmaxf(kmx, fabsf(kf[k]));
    }
    const float k_scale = fmaxf(warp_max32(kmx) * (1.0f / 127.0f), 1e-6f);
    const float k_inv = rcpf_nr(k_scale);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float qv = kf[k] * k_inv;
      qv = (qv >= 0.0f) ? (qv + 0.5f) : (qv - 0.5f);
      qv = fminf(fmaxf(qv, -128.0f), 127.0f);
      dst[k * 32 + lane] = (int8_t)(int)qv;
    }
    if (lane == 0) {
      *reinterpret_cast<float*>(dst + 256) = k_scale;
    }

    // Quantize V
    const uint16_t* v_src = qkv_ptr + token * W + (int64_t)(2 * HQ + HK) * 256 + (int64_t)head * 256;
    float vf[8];
    float vmx = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      vf[k] = bf16_to_f32(v_src[k * 32 + lane]);
      vmx = fmaxf(vmx, fabsf(vf[k]));
    }
    const float v_scale = fmaxf(warp_max32(vmx) * (1.0f / 127.0f), 1e-6f);
    const float v_inv = rcpf_nr(v_scale);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float qv = vf[k] * v_inv;
      qv = (qv >= 0.0f) ? (qv + 0.5f) : (qv - 0.5f);
      qv = fminf(fmaxf(qv, -128.0f), 127.0f);
      dst[260 + k * 32 + lane] = (int8_t)(int)qv;
    }
    if (lane == 0) {
      *reinterpret_cast<float*>(dst + 516) = v_scale;
    }
  } else {
    const int64_t out_off = (token * HQ + head) * 256;
    uint16_t* qo = q_out_ptr + out_off;
    uint16_t* go = gate_out_ptr + out_off;
    qo[lane] = o0;
    qo[32 + lane] = o1;
#pragma unroll
    for (int k = 2; k < 8; ++k) {
      qo[k * 32 + lane] = f32_to_bf16_rne(x[k] * rs * (bf16_to_f32(w_ptr[k * 32 + lane]) + 1.0f));
    }
    const uint16_t* g_src = qkv_ptr + base + 256;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      go[k * 32 + lane] = g_src[k * 32 + lane];
    }
  }
}
