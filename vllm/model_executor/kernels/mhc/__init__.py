# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os as _mhc_os
if _mhc_os.environ.get("VLLM_ROCM_USE_AITER") != "0":
    from .aiter import *
else:
    mhc_pre_aiter = mhc_pre_delayed_aiter = mhc_post_aiter = mhc_fused_post_pre_aiter = hc_head_fused_aiter = None
from .cpu import *
from .tilelang import *
from .torch import *
from .triton import *

__all__ = [
    "mhc_pre_cuda",
    "mhc_post_cuda",
    "mhc_fused_post_pre_cuda",
    "hc_head_fused_kernel_cuda",
    "mhc_pre_aiter",
    "mhc_pre_delayed_aiter",
    "mhc_post_aiter",
    "mhc_fused_post_pre_aiter",
    "hc_head_fused_aiter",
    "mhc_pre_cpu",
    "mhc_post_cpu",
    "hc_head_fused_cpu",
    "mhc_pre_tilelang",
    "mhc_post_tilelang",
    "mhc_fused_post_pre_tilelang",
    "hc_head_fused_tilelang",
    "mhc_pre_torch",
    "mhc_post_torch",
    "mhc_fused_post_pre_torch",
    "hc_head_fused_torch",
    "mhc_pre_mix_triton",
    "mhc_pre_triton",
    "mhc_post_triton",
    "mhc_fused_post_pre_triton",
    "hc_head_fused_triton",
]
