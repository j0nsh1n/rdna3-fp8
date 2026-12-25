#!/usr/bin/env bash
# Build the Windows .exe files of the HIP timing programs on this Linux PC, into build/rig-bin-win/. Compiling only:
# never runs them. The Windows PC then needs no compiler, and the GPU code comes from the same compiler as the Linux
# programs.
#
#   build/rig-bin-win/*.exe        for amdhip64_7.dll: ROCm 7 to 10, and current AMD drivers
#   build/rig-bin-win/hip6/*.exe   the same code for amdhip64_6.dll: the HIP SDK 6.4
#   SHA256SUMS                     hashes of both sets; written only when every program was built
#
# Needs ROCm 10.2 (ROCM=/path to override) and mingw-w64 g++. The files in win-import/ name the functions the programs
# take from AMD's DLLs; a program that calls a new one fails to link until its name is added there.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

rocm=$(readlink -f "${ROCM:-$HOME/.local/opt/rocm-10.2.0}")
sysroot=/usr/x86_64-w64-mingw32/sys-root/mingw
llvm=$rocm/lib/llvm/bin
gxx=x86_64-w64-mingw32-g++
out=build/rig-bin-win
work=build/rig-bin-win.work

# A failed build must not leave older files that look new.
rm -rf "$out" "$work"
for need in "$llvm/clang++" "$llvm/llvm-objdump" "$rocm/include/hip/hip_runtime.h" "$sysroot/include/windows.h"; do
    [ -e "$need" ] || { echo "missing: $need" >&2; exit 1; }
done
for need in "$gxx" x86_64-w64-mingw32-dlltool x86_64-w64-mingw32-objdump; do
    command -v "$need" > /dev/null || { echo "missing: $need" >&2; exit 1; }
done
mkdir -p "$out/hip6" "$work/include" "$work/hip7" "$work/hip6"

# HIP checks that long has 8 bytes unless the compiler is Microsoft's. mingw's long has 4 as well.
cp -r "$rocm/include/hip" "$work/include/"
sed -i 's/#ifndef _MSC_VER/#if !defined(_MSC_VER) \&\& !defined(_WIN32)/' "$work/include/hip/amd_detail/amd_warp_functions.h"

for v in 6 7; do
    x86_64-w64-mingw32-dlltool -d "scripts/rig/win-import/amdhip64_$v.def" -l "$work/hip$v/libamdhip64.a"
    x86_64-w64-mingw32-dlltool -d "scripts/rig/win-import/hipblas-hip$v.def" -l "$work/hip$v/libhipblas.a"
done

compile() {
    nice -n 10 "$llvm/clang++" --no-default-config -x hip --target=x86_64-w64-windows-gnu --sysroot="$sysroot" \
        -I"$work/include" -I"$rocm/include" --offload-arch=gfx1100 --rocm-path="$rocm" -O3 -std=c++17 \
        -c "examples/$1.hip" -o "$work/$(basename "$1").o"
}

# $1 object, $2 HIP major version, $3 target, then libraries. Without --no-insert-timestamp no two builds are equal.
link_exe() {
    "$gxx" -static -Wl,--no-insert-timestamp -o "$3" "$1" -L"$work/hip$2" "${@:4}" -lamdhip64
}

# Every DLL must be AMD's or part of Windows: the target PC has no mingw.
dlls_ok() {
    local extra
    extra=$(x86_64-w64-mingw32-objdump -p "$1" | sed -n 's/.*DLL Name: //p' |
        grep -viE '^(amdhip64_[67]|hipblas|kernel32|msvcrt|ucrtbase|api-ms-win-crt-[a-z0-9-]+)\.dll$' || true)
    [ -z "$extra" ] || { echo "$1 needs DLLs the Windows PC will not have: $extra" >&2; return 1; }
}

# The clock stamps in the finished file must sit where the source puts them. See build-examples.sh.
order_ok() {
    local exe=$1 kernels=$2 dir=$work/check code
    rm -rf "$dir" && mkdir -p "$dir" && cp "$exe" "$dir/" || return 1
    "$llvm/llvm-objdump" --offloading "$dir/$(basename "$exe")" > /dev/null || return 1
    code=$(find "$dir" -name '*amdgcn*gfx1100') && [ -n "$code" ] || return 1
    "$llvm/llvm-objdump" -d "$code" > "$dir/finished.s" || return 1
    python3 -I examples/tools/check_stamp_order.py --need "$kernels" "$dir/finished.s"
}

build() {
    local src=$1 kernels=$2 name lib=()
    name=$(basename "$src")
    [ "$name" != fp8_gemm ] || lib=(-lhipblas)
    compile "$src" || return 1
    link_exe "$work/$name.o" 7 "$out/$name.exe" "${lib[@]}" && dlls_ok "$out/$name.exe" || return 1
    link_exe "$work/$name.o" 6 "$out/hip6/$name.exe" "${lib[@]}" && dlls_ok "$out/hip6/$name.exe" || return 1
    [ -z "$kernels" ] || { order_ok "$out/$name.exe" "$kernels" && order_ok "$out/hip6/$name.exe" "$kernels"; }
}

failed=()
try() {
    if build "$1" "${2:-}"; then
        echo "built $(basename "$1").exe"
    else
        failed+=("$1")
        rm -f "$out/$(basename "$1").exe" "$out/hip6/$(basename "$1").exe"
    fi
}
try bandwidth/bandwidth
try bandwidth/alloc_split
try bandwidth/link_probe where_args,wait_then_read
try bandwidth/launch_gap where_args,read_kernel,spin_kernel,next_read,next_nobuf,next_noarg,long_spin
try decode-gemv/fp8_gemv
try prompt-gemm/fp8_gemm

if [ ${#failed[@]} != 0 ]; then
    echo "FAILED: ${failed[*]}. No SHA256SUMS written; what was built so far is in $out/" >&2
    exit 1
fi
{
    "$llvm/clang++" --version | head -1
    "$gxx" --version | head -1
    echo "git HEAD: $(git rev-parse HEAD)"
    [ -z "$(git status --porcelain -- examples)" ] || echo "examples/ has changes that are not in that commit"
} > "$out/BUILD-INFO.txt"
(cd "$out" && sha256sum -- *.exe hip6/*.exe > SHA256SUMS)
rm -rf "$work"
cat "$out/SHA256SUMS"
