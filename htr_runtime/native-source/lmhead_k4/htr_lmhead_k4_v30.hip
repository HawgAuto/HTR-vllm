// htr_lmhead_k4_v30.hip — RDNA 3.5 (gfx1151) Single-Pass Zero-SplitK Wave32 WMMA + SAD_HI K=4 LM_HEAD (M=1..16)
// Replaces slow htr_dense_wmma.so on LM_HEAD (248320x2560, K=4) at M=9..16 (was 3.27 ms @ 97 GB/s -> targets ~1.55 ms @ 205+ GB/s!):
//   - Grid: (mt/8 = 1940 WGs), Block: 256 (8 waves = 128 output rows = 1 exact FWHT-128 block!).
//   - ZERO split-K partials, ZERO atomics, ZERO GL2 fences, ZERO LDS in K-loop, ONLY 1 lds_barrier()!
//   - 100% 64B-coalesced nontemporal u32x2 weight loads + v_permlanex16 half-wave sharing + v_sad_u8/v_sad_hi_u8 + WMMA!
//   - 8 KB LDS epilogue + in-register Wave32 DPP FWHT-128 + v_perm_b32 BF16x2 store, 0 v_div_*, 0 scratch, 0 spills!
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef float f4v __attribute__((ext_vector_type(4)));
typedef _Float16 h4v __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

#define GEN_A 0xDF6ADFu
#define GEN_B 0x34983u
#define VBIAS 1534.0f
#define INV128 (1.0f / 11.313708498984761f)

__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ uint32_t swap_half16(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}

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

__device__ __forceinline__ uint32_t f32_to_bf16x2_rne(float a, float b) {
  uint32_t ua = __float_as_uint(a);
  uint32_t ub = __float_as_uint(b);
  ua = ((ua & 0x7fffffffu) > 0x7f800000u) ? (ua | 0x00400000u) : (ua + 0x7fffu + ((ua >> 16) & 1u));
  ub = ((ub & 0x7fffffffu) > 0x7f800000u) ? (ub | 0x00400000u) : (ub + 0x7fffu + ((ub >> 16) & 1u));
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

// K=4 trellis decode (bit-exact with hpf5_v2 & htr_kernels!)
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
__device__ __forceinline__ f16x16 decode_k4_row(uint32_t hi, uint32_t mid, uint32_t lo) {
  const uint32_t lo4 = __builtin_amdgcn_alignbit(mid, lo, 4);
  const uint32_t mid4 = __builtin_amdgcn_alignbit(hi, mid, 4);
  const uint32_t hi4 = hi >> 4;
  u32x8 o;
#define K4_PAIR(JJ) \
  o[JJ] = tv16x2(sym<15 - 2 * (JJ)>(hi, mid, lo, hi4, mid4, lo4), sym<14 - 2 * (JJ)>(hi, mid, lo, hi4, mid4, lo4));
  K4_PAIR(0) K4_PAIR(1) K4_PAIR(2) K4_PAIR(3) K4_PAIR(4) K4_PAIR(5) K4_PAIR(6) K4_PAIR(7)
#undef K4_PAIR
  return __builtin_bit_cast(f16x16, o);
}

__device__ __forceinline__ f16x16 load_f16x16(const _Float16* p) {
  const u32x4 a = *reinterpret_cast<const u32x4*>(p);
  const u32x4 b = *reinterpret_cast<const u32x4*>(p + 8);
  return __builtin_bit_cast(f16x16, (u32x8){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]});
}

// Single-pass zero-splitK Wave32 WMMA K=4 kernel for tall matrices (mt % 8 == 0, nt % 2 == 0, 1 <= M <= 16)
__global__ __launch_bounds__(256)
void k_lmhead_k4_wmma_ns1(
    const uint32_t* __restrict__ qw,      // [mt, nt, 32] uint32
    const _Float16* __restrict__ xt,      // [M, nt*16] fp16
    const float* __restrict__ xs,         // [M] fp32
    const float* __restrict__ tok,        // [M] fp32
    const __half* __restrict__ scales,    // [mt*16] fp16
    float cb,
    const uint8_t* __restrict__ sv,       // [mt*2] uint8
    const uint16_t* __restrict__ bias,    // [mt*16] bf16 or nullptr
    uint16_t* __restrict__ y,             // [M, mt*16] bf16
    int M, int mt, int nt) {
  // 16 x 128 floats = 8,192 bytes (8 KB LDS -> high occupancy!)
  __shared__ __attribute__((aligned(16))) float s_ep[16][128];

  const int b = blockIdx.x;               // 128-row FWHT block
  const int tid = threadIdx.x;
  const int w = tid >> 5;                 // wave 0..7 -> 16 output rows each
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int hb = lane >> 4;               // 0 -> k_tile j, 1 -> k_tile j+1

  const int i = b * 8 + w;                // tile-row index (0..mt-1)
  const int n = nt * 16;
  const int m = mt * 16;

  const uint32_t* row_qw = qw + (size_t)i * nt * 32 + (size_t)hb * 32 + 2 * l16;
  const bool m_valid = (l16 < M);
  const _Float16* x_row = m_valid ? (xt + (size_t)l16 * n) : xt;

  f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};

  // Software-pipelined 2-K-tile (32-K) loop: 100% 64B-coalesced ldnt, ZERO LDS in K-loop!
  u32x2 pr_next = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(row_qw));
  for (int j = 0; j < nt; j += 2) {
    const u32x2 pr_cur = pr_next;
    if (j + 2 < nt) {
      pr_next = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(row_qw + (size_t)(j + 2) * 32));
    }
    // Share the 2 packed uint32s across half-waves (only 2 v_permlanex16 ops for 2 full 16x16 tiles!)
    const uint32_t lo_o = swap_half16(pr_cur[0]);
    const uint32_t hi_o = swap_half16(pr_cur[1]);

    const uint32_t lo0 = (hb == 0) ? pr_cur[0] : lo_o;
    const uint32_t hi0 = (hb == 0) ? pr_cur[1] : hi_o;
    const uint32_t prev0 = __builtin_amdgcn_permlane16(hi0, hi0, 0x6543210Fu, 0xEDCBA987u, false, false);

    const uint32_t lo1 = (hb == 0) ? lo_o : pr_cur[0];
    const uint32_t hi1 = (hb == 0) ? hi_o : pr_cur[1];
    const uint32_t prev1 = __builtin_amdgcn_permlane16(hi1, hi1, 0x6543210Fu, 0xEDCBA987u, false, false);

    f16x16 b0 = {0}, b1 = {0};
    if (m_valid) {
      b0 = load_f16x16(x_row + j * 16);
      b1 = load_f16x16(x_row + (j + 1) * 16);
    }
    // Wait: check hpf5_v2 decode_row(prev, lo, hi): prev=hi_arg, lo=mid_arg, hi=lo_arg!
    // Check: in hpf5_v2 line 275: decode_row(prev, lo, hi, o) where lo=tile[2r], hi=tile[2r+1], prev=tile[2r-1]!
    const f16x16 a0 = decode_k4_row(prev0, lo0, hi0);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc);
    const f16x16 a1 = decode_k4_row(prev1, lo1, hi1);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc);
  }

  // Stage 16x16 tile into s_ep[m][128]: WMMA C layout has col=l16 (=m), row=2*e+hb (=output row in tile i)
  if (m_valid) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      s_ep[l16][w * 16 + 2 * e + hb] = acc[e];
    }
  }
  lds_barrier();

  // In-register FWHT-128 epilogue across 8 waves (each wave handles rows r = w, w+8)
  const int base = b * 128 + lane * 4;
  if (w < M) {
    const h4v hs = *reinterpret_cast<const h4v*>(scales + base);
    const float sc[4] = {(float)hs[0] * cb, (float)hs[1] * cb, (float)hs[2] * cb, (float)hs[3] * cb};
    const unsigned sg4 = (unsigned)sv[b * 16 + (lane >> 1)] >> ((lane & 1) * 4);
    float bv[4] = {0.f, 0.f, 0.f, 0.f};
    if (bias != nullptr) {
      const uint2 br = *reinterpret_cast<const uint2*>(bias + base);
      bv[0] = __uint_as_float((br.x & 0xFFFFu) << 16);
      bv[1] = __uint_as_float(br.x & 0xFFFF0000u);
      bv[2] = __uint_as_float((br.y & 0xFFFFu) << 16);
      bv[3] = __uint_as_float(br.y & 0xFFFF0000u);
    }
    for (int r = w; r < M; r += 8) {
      const f4v s4 = *reinterpret_cast<const f4v*>(&s_ep[r][lane * 4]);
      const float c = VBIAS * xs[r];
      const float t = tok[r];
      float v[4] = {
        (s4[0] - c) * sc[0] * t,
        (s4[1] - c) * sc[1] * t,
        (s4[2] - c) * sc[2] * t,
        (s4[3] - c) * sc[3] * t,
      };
      fwht128_wave(v, lane);
      float o[4] = {v[0] * INV128, v[1] * INV128, v[2] * INV128, v[3] * INV128};
      if (sg4 & 1u) o[0] = -o[0];
      if (sg4 & 2u) o[1] = -o[1];
      if (sg4 & 4u) o[2] = -o[2];
      if (sg4 & 8u) o[3] = -o[3];
      if (bias != nullptr) { o[0] += bv[0]; o[1] += bv[1]; o[2] += bv[2]; o[3] += bv[3]; }
      uint2 out_p = {f32_to_bf16x2_rne(o[0], o[1]), f32_to_bf16x2_rne(o[2], o[3])};
      *reinterpret_cast<uint2*>(y + (size_t)r * m + base) = out_p;
    }
  }
}

torch::Tensor lmhead_k4_wmma_ns1(
    torch::Tensor qw, torch::Tensor xt, torch::Tensor xs, torch::Tensor tok,
    torch::Tensor scales, double cb, torch::Tensor sv, c10::optional<torch::Tensor> bias) {
  TORCH_CHECK(qw.is_cuda() && qw.is_contiguous() && qw.dim() == 3 && qw.size(2) == 32);
  TORCH_CHECK(xt.is_cuda() && xt.is_contiguous() && xt.dim() == 2 && xt.scalar_type() == torch::kHalf);
  const int mt = (int)qw.size(0), nt = (int)qw.size(1), M = (int)xt.size(0);
  TORCH_CHECK(M >= 1 && M <= 16 && (mt % 8) == 0 && (nt % 2) == 0 && xt.size(1) == nt * 16);
  auto y = torch::empty({M, mt * 16}, qw.options().dtype(torch::kBFloat16));
  auto st = at::hip::getCurrentHIPStream().stream();
  const uint16_t* bp = (bias.has_value() && bias->defined())
      ? reinterpret_cast<const uint16_t*>(bias->data_ptr<at::BFloat16>()) : nullptr;
  hipLaunchKernelGGL(
      k_lmhead_k4_wmma_ns1, dim3(mt / 8), dim3(256), 0, st,
      reinterpret_cast<const uint32_t*>(qw.data_ptr<int32_t>()),
      reinterpret_cast<const _Float16*>(xt.data_ptr<at::Half>()),
      xs.data_ptr<float>(), tok.data_ptr<float>(),
      reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
      (float)cb, sv.data_ptr<uint8_t>(), bp,
      reinterpret_cast<uint16_t*>(y.data_ptr<at::BFloat16>()),
      M, mt, nt);
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("lmhead_k4_wmma_ns1", &lmhead_k4_wmma_ns1);
}
