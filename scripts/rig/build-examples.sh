#!/usr/bin/env bash
# Build the HIP timing programs the rig wraps, into build/rig-bin/.
# Compiling only: never runs the programs (no GPU access).
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# The brief names /usr/bin/hipcc, but on this machine that is Fedora's hipcc, which cannot find
# hipblas.h: the unmodified fp8_gemm fails there too, while the ROCm hipcc on PATH builds all
# three. Default to the PATH hipcc; override with HIPCC=/path/to/hipcc.
HIPCC="${HIPCC:-hipcc}"

mkdir -p build/rig-bin

"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 examples/bandwidth/bandwidth.hip -o build/rig-bin/bandwidth -L/usr/lib64 -lamdhip64
"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 examples/bandwidth/alloc_split.hip -o build/rig-bin/alloc_split -L/usr/lib64 -lamdhip64
"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 examples/decode-gemv/fp8_gemv.hip -o build/rig-bin/fp8_gemv -L/usr/lib64 -lamdhip64
"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 examples/prompt-gemm/fp8_gemm.hip -o build/rig-bin/fp8_gemm -L/usr/lib64 -lhipblas -lamdhip64

{
    "$HIPCC" --version
    echo "git HEAD: $(git rev-parse HEAD)"
    sha256sum build/rig-bin/bandwidth build/rig-bin/alloc_split build/rig-bin/fp8_gemv build/rig-bin/fp8_gemm
} > build/rig-bin/BUILD-INFO.txt
