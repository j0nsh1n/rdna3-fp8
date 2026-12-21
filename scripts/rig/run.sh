#!/usr/bin/env bash
# Runs one rig test spec. On a machine with pilot, the whole job runs under `pilot run --gpu`, which holds the
# machine's GPU lock for its full length; the rig itself takes no lock.
# Usage: scripts/rig/run.sh <rig/tests/spec.json> [rig run options other than --out]
set -euo pipefail
cd "$(dirname "$0")/../.."
spec=${1:?usage: scripts/rig/run.sh <spec.json> [rig run options]}
shift
cargo build -q --release --manifest-path rig/Cargo.toml
bin=rig/target/release/rig
name=$(basename "$spec" .json)
out=build/rig-runs/$(date -u +%Y%m%dT%H%M%SZ)-$name
# Other jobs on the host can share the CPU with a GPU run; record the load when the run starts, inside the lock.
job="mkdir -p '$out' && { date -u; cat /proc/loadavg; } > '$out/host-at-start.txt' && exec '$bin' run '$spec' --out '$out'"
for a in "$@"; do job+=" '$a'"; done
if command -v pilot >/dev/null; then
    exec pilot run --gpu --name "rig.${name//[^a-zA-Z0-9.]/.}" --mem 6 --cores 4 -- sh -c "$job"
fi
echo "pilot not found: running without a GPU lock; keep the card otherwise idle" >&2
exec sh -c "$job"
