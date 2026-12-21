#!/usr/bin/env bash
# Runs one rig test spec. On a machine with pilot, the whole job runs under `pilot run --gpu`, which holds the
# machine's GPU lock for its full length; the rig itself takes no lock.
# Usage: scripts/rig/run.sh <rig/tests/spec.json> [rig run options]
set -euo pipefail
cd "$(dirname "$0")/../.."
spec=${1:?usage: scripts/rig/run.sh <spec.json> [rig run options]}
shift
cargo build -q --release --manifest-path rig/Cargo.toml
bin=rig/target/release/rig
name=$(basename "$spec" .json)
if command -v pilot >/dev/null; then
    exec pilot run --gpu --name "rig.${name//[^a-zA-Z0-9.]/.}" --mem 6 --cores 4 -- "$bin" run "$spec" "$@"
fi
echo "pilot not found: running without a GPU lock; keep the card otherwise idle" >&2
exec "$bin" run "$spec" "$@"
