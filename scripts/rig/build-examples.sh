#!/usr/bin/env bash
# Build the HIP timing programs the rig wraps, into build/rig-bin/.
# Compiling only: never runs the programs (no GPU access).
# Usage: build-examples.sh [--rehearsal]
#   --rehearsal   also build link_probe.gfx1201 and launch_gap.gfx1201, for a rehearsal on an RX 9070 XT
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

rehearsal=0
case "${1:-}" in
    "") ;;
    --rehearsal) rehearsal=1 ;;
    *) echo "usage: scripts/rig/build-examples.sh [--rehearsal]" >&2; exit 1 ;;
esac

# The brief names /usr/bin/hipcc, but on this machine that is Fedora's hipcc, which cannot find
# hipblas.h: the unmodified fp8_gemm fails there too, while the ROCm hipcc on PATH builds all
# three. Default to the PATH hipcc; override with HIPCC=/path/to/hipcc.
HIPCC="${HIPCC:-hipcc}"

mkdir -p build/rig-bin
# A build that stops halfway must not leave an older link program, or an older list of hashes, that looks new.
rm -f build/rig-bin/BUILD-INFO.txt build/rig-bin/{link_probe,launch_gap}{,.gfx1201}

"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 examples/bandwidth/bandwidth.hip -o build/rig-bin/bandwidth -L/usr/lib64 -lamdhip64
"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 examples/bandwidth/alloc_split.hip -o build/rig-bin/alloc_split -L/usr/lib64 -lamdhip64
"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 examples/decode-gemv/fp8_gemv.hip -o build/rig-bin/fp8_gemv -L/usr/lib64 -lamdhip64
"$HIPCC" -O3 -std=c++17 --offload-arch=gfx1100 examples/prompt-gemm/fp8_gemm.hip -o build/rig-bin/fp8_gemm -L/usr/lib64 -lhipblas -lamdhip64

# The two link programs time single reads, so they print wrong times when a compiler moves a clock stamp across a
# wait. They are built aside and reach build/rig-bin/ only when their machine code passes the order check.
build_checked() {
    local name=$1 arch=$2 out=build/rig-bin/$3 kernels=$4
    local src=examples/bandwidth/$name.hip tmp=build/rig-bin/.check llvm code
    rm -rf "$tmp"
    mkdir -p "$tmp"
    "$HIPCC" -O3 -std=c++17 --offload-arch="$arch" "$src" -o "$tmp/$name" -L/usr/lib64 -lamdhip64
    "$HIPCC" -O3 -std=c++17 --offload-arch="$arch" --offload-device-only -S "$src" -o "$tmp/source.s"
    # The finished file as well: it is what runs. llvm-objdump --offloading writes next to its input.
    llvm=$("$HIPCC" --version | sed -n 's/^InstalledDir: //p')
    "$llvm/llvm-objdump" --offloading "$tmp/$name" > /dev/null
    code=$(find "$tmp" -name "$name.*amdgcn*$arch")
    "$llvm/llvm-objdump" -d "$code" > "$tmp/finished.s"
    if ! python3 -I examples/tools/check_stamp_order.py --need "$kernels" "$tmp/source.s" "$tmp/finished.s"; then
        echo "$name ($arch): a clock stamp, wait or read is out of order; not keeping the program" >&2
        exit 1
    fi
    mv "$tmp/$name" "$out"
    rm -rf "$tmp"
}

probe_kernels=where_args,wait_then_read
gap_kernels=where_args,read_kernel,spin_kernel,next_read,next_nobuf,next_noarg,long_spin
programs=(bandwidth alloc_split fp8_gemv fp8_gemm link_probe launch_gap)
build_checked link_probe gfx1100 link_probe "$probe_kernels"
build_checked launch_gap gfx1100 launch_gap "$gap_kernels"
if [ "$rehearsal" = 1 ]; then
    build_checked link_probe gfx1201 link_probe.gfx1201 "$probe_kernels"
    build_checked launch_gap gfx1201 launch_gap.gfx1201 "$gap_kernels"
    programs+=(link_probe.gfx1201 launch_gap.gfx1201)
fi

{
    "$HIPCC" --version
    echo "git HEAD: $(git rev-parse HEAD)"
    [ -z "$(git status --porcelain -- examples)" ] || echo "examples/ has changes that are not in that commit"
    sha256sum "${programs[@]/#/build/rig-bin/}"
} > build/rig-bin/BUILD-INFO.txt
