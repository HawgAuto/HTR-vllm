#!/usr/bin/env bash
set -euo pipefail
export TMPDIR=/tmp
PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_paths()[\"include\"])")
TORCH_INCS=$(python3 -c "import torch.utils.cpp_extension as e; print(\" \".join(\"-I\"+p for p in e.include_paths()))")
TORCH_LIBS=$(python3 -c "import torch.utils.cpp_extension as e; print(\" \".join(\"-L\"+p + \" -Wl,-rpath,\"+p for p in e.library_paths()))")

for name in ernie_hca_attn ernie_fast_ops; do
  echo "  Compiling ${name}.so ..."
  hipcc --offload-arch=gfx1151 -O3 -shared -fPIC -std=c++20 \
    -DUSE_ROCM -D__HIP_PLATFORM_AMD__ -DTORCH_EXTENSION_NAME=${name} \
    -I"$PY_INC" $TORCH_INCS \
    "/work/src/${name}.hip" \
    $TORCH_LIBS -ltorch -ltorch_cpu -ltorch_python -lc10 -lc10_hip -ltorch_hip \
    -o "/work/bin/${name}.so"
  ls -lh "/work/bin/${name}.so"
done
