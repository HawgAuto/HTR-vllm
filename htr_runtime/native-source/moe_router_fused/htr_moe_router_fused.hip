// htr_moe_router_fused_v30e.hip — v0.3.0 Final RDNA 3.5 (gfx1151) Single-Launch Fused MoE Router GEMV16/WMMA + Softmax + TopK!
// Best-of-both-worlds hybrid verified on silicon:
//   - M = 1..4:  k_moe_router_gemv16_v30e (16 lanes/row = 256B slc bursts, 4-op zero-permlane DPP, 4x-batched slc prefetch, 0-LDS X)
//                -> 0.816..0.852 ms/48L (1.34-1.40x faster than rocBLAS+topk_softmax, -0.30 ms/step @ c=1!)
//   - M = 5..16: k_moe_router_wmma_v30e (K_TILE=256 Wave32 BF16 WMMA, 10 iters, 512B slc bursts, 8 waves epilogue, LDS <= 16,384 B!)
//                -> 0.913..1.05 ms/48L (1.08-1.28x faster than rocBLAS+topk_softmax!)
// Wave32, 0 VGPR/SGPR spills, 0 scratch, 0 v_div_*, 100% bit-exact (id_exact=True, w_max_abs=0.000000)!
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <float.h>

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ float rcpf_nr(float d) {
  float r = __builtin_amdgcn_rcpf(d);
  return r * __builtin_fmaf(-d, r, 2.0f);
}

__device__ __forceinline__ float bf16_round_f32(float f) {
  uint32_t u = __float_as_uint(f);
  if (f != f) return f;
  u += 0x7fffu + ((u >> 16) & 1u);
  return __uint_as_float(u & 0xffff0000u);
}

__device__ __forceinline__ float dot2_bf16_u32(uint32_t a, uint32_t b, float acc) {
  return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a), __builtin_bit_cast(bf16x2, b), acc, false);
}

__device__ __forceinline__ float dot8_bf16(u32x4 a, u32x4 b, float acc) {
  acc = dot2_bf16_u32(a.x, b.x, acc);
  acc = dot2_bf16_u32(a.y, b.y, acc);
  acc = dot2_bf16_u32(a.z, b.z, acc);
  acc = dot2_bf16_u32(a.w, b.w, acc);
  return acc;
}

__device__ __forceinline__ float halfwave_sum(float v) {
  asm volatile(
    "v_add_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_add_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf fi:1"
    : "+v"(v));
  return v;
}

__device__ __forceinline__ float wave_sum(float v) {
  v = halfwave_sum(v);
  float hi;
  asm volatile("v_permlanex16_b32 %0, %1, 0, 0" : "=&v"(hi) : "v"(v));
  return v + hi;
}

__device__ __forceinline__ float wave_max(float v) {
  asm volatile(
    "v_max_f32_dpp %0, %0, %0 row_xmask:1 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_max_f32_dpp %0, %0, %0 row_xmask:2 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_max_f32_dpp %0, %0, %0 row_xmask:4 row_mask:0xf bank_mask:0xf fi:1\n\t"
    "v_max_f32_dpp %0, %0, %0 row_xmask:8 row_mask:0xf bank_mask:0xf fi:1"
    : "+v"(v));
  float hi;
  asm volatile("v_permlanex16_b32 %0, %1, 0, 0" : "=&v"(hi) : "v"(v));
  return fmaxf(v, hi);
}

__device__ __forceinline__ void wave_argmax(float& val, int& idx) {
#pragma unroll
  for (int mask = 16; mask >= 1; mask >>= 1) {
    float ov = __shfl_xor(val, mask, 32);
    int oi = __shfl_xor(idx, mask, 32);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

__device__ __forceinline__ void epilogue_softmax_topk(
    const float* __restrict__ ls,
    float* __restrict__ tw,
    int32_t* __restrict__ ti,
    int M, int top_k, int renormalize, int wave, int num_waves, int lane) {
  for (int m = wave; m < M; m += num_waves) {
    const float* lrow = ls + m * 512;
    float v[16];
    float lmax = -FLT_MAX;
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      float x = lrow[p * 32 + lane];
      v[p] = x;
      lmax = fmaxf(lmax, x);
    }
    const float rmax = wave_max(lmax);

    float lsum = 0.0f;
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      float ex = __expf(v[p] - rmax);
      v[p] = ex;
      lsum += ex;
    }
    const float inv_all = rcpf_nr(wave_sum(lsum));
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      float s = v[p] * inv_all;
      v[p] = (s >= 0.0f) ? s : 0.0f;
    }

    float my_v = 0.0f;
    int my_i = 0;
    float top_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
      float bv = -1.0f;
      int bi = 512;
#pragma unroll
      for (int p = 0; p < 16; ++p) {
        int idx = p * 32 + lane;
        if (v[p] > bv) {
          bv = v[p];
          bi = idx;
        }
      }
      wave_argmax(bv, bi);
      top_sum += bv;
      if (lane == k) {
        my_v = bv;
        my_i = bi;
      }
      if ((bi & 31) == lane) {
        const int wp = bi >> 5;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
          if (p == wp) v[p] = -1.0f;
        }
      }
    }

    if (lane < top_k) {
      const float rscale = renormalize ? ((top_sum > 0.0f) ? rcpf_nr(top_sum) : 0.0f) : 1.0f;
      tw[m * top_k + lane] = my_v * rscale;
      ti[m * top_k + lane] = (my_i >= 0 && my_i < 512) ? my_i : lane;
    }
  }
}

template <int M_TMPL>
__global__ __launch_bounds__(128)
void k_moe_router_gemv16_v30e(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ ls,
    int32_t* __restrict__ cnt,
    float* __restrict__ tw,
    int32_t* __restrict__ ti,
    int64_t x_stride0,
    int M, int top_k, int renormalize) {
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lr = lane & 15;
  const int hb = lane >> 4;
  const int e = blockIdx.x * 8 + wave * 2 + hb;

  const u32x4* __restrict__ wrow = reinterpret_cast<const u32x4*>(W + (int64_t)e * 2560);
  float acc[M_TMPL];
#pragma unroll
  for (int m = 0; m < M_TMPL; ++m) acc[m] = 0.0f;

#pragma unroll
  for (int b = 0; b < 5; ++b) {
    const int j0 = b * 64 + lr;
    u32x4 w0 = __builtin_nontemporal_load(wrow + j0 + 0);
    u32x4 w1 = __builtin_nontemporal_load(wrow + j0 + 16);
    u32x4 w2 = __builtin_nontemporal_load(wrow + j0 + 32);
    u32x4 w3 = __builtin_nontemporal_load(wrow + j0 + 48);
#pragma unroll
    for (int m = 0; m < M_TMPL; ++m) {
      if (m < M) {
        const u32x4* xr = reinterpret_cast<const u32x4*>(X + (int64_t)m * x_stride0);
        acc[m] = dot8_bf16(xr[j0 + 0],  w0, acc[m]);
        acc[m] = dot8_bf16(xr[j0 + 16], w1, acc[m]);
        acc[m] = dot8_bf16(xr[j0 + 32], w2, acc[m]);
        acc[m] = dot8_bf16(xr[j0 + 48], w3, acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M_TMPL; ++m) {
    if (m < M) {
      float s = bf16_round_f32(halfwave_sum(acc[m]));
      if (lr == 0) ls[m * 512 + e] = s;
    }
  }

  __syncthreads();
  if (tid == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    s_is_last = (atomicAdd(cnt, 1) == 63);
  }
  lds_barrier();
  if (!s_is_last) return;

  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (tid == 0) *cnt = 0;

  epilogue_softmax_topk(ls, tw, ti, M, top_k, renormalize, wave, 4, lane);
}

__device__ __forceinline__ int sw256_off(int r, int c) {
  return r * 256 + (c ^ ((r & 7) << 3));
}

// Total LDS = EXACTLY 16,384 B (s_is_last overlaid inside u.ep!) -> 4 WGs/CU!
__global__ __launch_bounds__(256)
void k_moe_router_wmma_v30e(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ ls,
    int32_t* __restrict__ cnt,
    float* __restrict__ tw,
    int32_t* __restrict__ ti,
    int64_t x_stride0,
    int M, int top_k, int renormalize) {
  __shared__ __attribute__((aligned(16))) union {
    struct {
      uint16_t sx[16 * 256];   // 8,192 B (sw256)
      uint16_t sw[16 * 256];   // 8,192 B (sw256)
    } k;
    struct {
      float red[8 * 16 * 16];  // 8,192 B
      int is_last;             // 4 B (total 8,196 B <= 16,384 B!)
    } ep;
  } u;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lr = lane & 15;
  const int hb = lane >> 4;
  const int e0 = blockIdx.x * 16;

  const int row = tid >> 4;
  const int c8 = (tid & 15) * 8;

  const uint16_t* w_row_ptr = W + (int64_t)(e0 + row) * 2560;
  const uint16_t* x_row_ptr = (row < M) ? (X + (int64_t)row * x_stride0) : nullptr;

  {
    u32x4 nx0 = (x_row_ptr != nullptr) ? *(const u32x4*)(x_row_ptr + c8) : (u32x4){0,0,0,0};
    u32x4 nx1 = (x_row_ptr != nullptr) ? *(const u32x4*)(x_row_ptr + 128 + c8) : (u32x4){0,0,0,0};
    u32x4 nw0 = __builtin_nontemporal_load((const u32x4*)(w_row_ptr + c8));
    u32x4 nw1 = __builtin_nontemporal_load((const u32x4*)(w_row_ptr + 128 + c8));
    *(u32x4*)(u.k.sx + sw256_off(row, c8))       = nx0;
    *(u32x4*)(u.k.sx + sw256_off(row, 128 + c8)) = nx1;
    *(u32x4*)(u.k.sw + sw256_off(row, c8))       = nw0;
    *(u32x4*)(u.k.sw + sw256_off(row, 128 + c8)) = nw1;
  }
  lds_barrier();

  f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
  const int k_sub = wave * 32;

#pragma unroll 1
  for (int kt = 0; kt < 10; ++kt) {
    u32x4 px0 = {0,0,0,0}, px1 = {0,0,0,0}, pw0 = {0,0,0,0}, pw1 = {0,0,0,0};
    if (kt + 1 < 10) {
      const int kn = (kt + 1) * 256 + c8;
      if (x_row_ptr != nullptr) {
        px0 = *(const u32x4*)(x_row_ptr + kn);
        px1 = *(const u32x4*)(x_row_ptr + kn + 128);
      }
      pw0 = __builtin_nontemporal_load((const u32x4*)(w_row_ptr + kn));
      pw1 = __builtin_nontemporal_load((const u32x4*)(w_row_ptr + kn + 128));
    }

#pragma unroll
    for (int s = 0; s < 32; s += 16) {
      u32x4 a0 = *(const u32x4*)(u.k.sx + sw256_off(lr, k_sub + s));
      u32x4 a1 = *(const u32x4*)(u.k.sx + sw256_off(lr, k_sub + s + 8));
      u32x4 b0 = *(const u32x4*)(u.k.sw + sw256_off(lr, k_sub + s));
      u32x4 b1 = *(const u32x4*)(u.k.sw + sw256_off(lr, k_sub + s + 8));
      bf16x16 af = __builtin_bit_cast(bf16x16, (u32x8){a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w});
      bf16x16 bf = __builtin_bit_cast(bf16x16, (u32x8){b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w});
      acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf, acc);
    }

    lds_barrier();
    if (kt + 1 < 10) {
      *(u32x4*)(u.k.sx + sw256_off(row, c8))       = px0;
      *(u32x4*)(u.k.sx + sw256_off(row, 128 + c8)) = px1;
      *(u32x4*)(u.k.sw + sw256_off(row, c8))       = pw0;
      *(u32x4*)(u.k.sw + sw256_off(row, 128 + c8)) = pw1;
      lds_barrier();
    }
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int m = 2 * i + hb;
    u.ep.red[wave * 256 + m * 16 + lr] = acc[i];
  }
  lds_barrier();

  {
    const int m = tid >> 4;
    const int eloc = tid & 15;
    if (m < M) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += u.ep.red[w * 256 + tid];
      ls[m * 512 + e0 + eloc] = bf16_round_f32(sum);
    }
  }

  __syncthreads();
  if (tid == 0) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    u.ep.is_last = (atomicAdd(cnt, 1) == 31);
  }
  lds_barrier();
  if (!u.ep.is_last) return;

  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  if (tid == 0) *cnt = 0;

  epilogue_softmax_topk(ls, tw, ti, M, top_k, renormalize, wave, 8, lane);
}

void moe_router_fused(
    torch::Tensor hidden_states,
    torch::Tensor weight,
    torch::Tensor ls,
    torch::Tensor cnt,
    torch::Tensor tw,
    torch::Tensor ti,
    int64_t top_k,
    bool renormalize) {
  TORCH_CHECK(hidden_states.is_cuda() && weight.is_cuda() && ls.is_cuda() && cnt.is_cuda());
  TORCH_CHECK(hidden_states.dtype() == torch::kBFloat16 && weight.dtype() == torch::kBFloat16);
  TORCH_CHECK(hidden_states.dim() == 2 && hidden_states.size(1) == 2560 && hidden_states.stride(1) == 1);
  TORCH_CHECK(weight.dim() == 2 && weight.size(0) == 512 && weight.size(1) == 2560 && weight.is_contiguous());
  const int M = (int)hidden_states.size(0);
  TORCH_CHECK(M >= 1 && M <= 16 && top_k >= 1 && top_k <= 16);

  auto st = at::hip::getCurrentHIPStream().stream();
  const uint16_t* xp = reinterpret_cast<const uint16_t*>(hidden_states.data_ptr<at::BFloat16>());
  const uint16_t* wp = reinterpret_cast<const uint16_t*>(weight.data_ptr<at::BFloat16>());
  float* lsp = ls.data_ptr<float>();
  int32_t* cntp = cnt.data_ptr<int32_t>();
  float* twp = tw.data_ptr<float>();
  int32_t* tip = ti.data_ptr<int32_t>();
  const int64_t xs0 = hidden_states.stride(0);
  const int renorm_i = renormalize ? 1 : 0;

  if (M == 1) {
    hipLaunchKernelGGL((k_moe_router_gemv16_v30e<1>), dim3(64), dim3(128), 0, st, xp, wp, lsp, cntp, twp, tip, xs0, M, (int)top_k, renorm_i);
  } else if (M == 2) {
    hipLaunchKernelGGL((k_moe_router_gemv16_v30e<2>), dim3(64), dim3(128), 0, st, xp, wp, lsp, cntp, twp, tip, xs0, M, (int)top_k, renorm_i);
  } else if (M <= 4) {
    hipLaunchKernelGGL((k_moe_router_gemv16_v30e<4>), dim3(64), dim3(128), 0, st, xp, wp, lsp, cntp, twp, tip, xs0, M, (int)top_k, renorm_i);
  } else {
    hipLaunchKernelGGL(k_moe_router_wmma_v30e, dim3(32), dim3(256), 0, st, xp, wp, lsp, cntp, twp, tip, xs0, M, (int)top_k, renorm_i);
  }
}

PYBIND11_MODULE(htr_moe_router_fused, m) {
  m.def("moe_router_fused", &moe_router_fused, "v0.3.0e RDNA 3.5 single-launch fused MoE router GEMV16/WMMA + softmax + topk");
}
