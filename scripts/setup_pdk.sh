#!/usr/bin/env bash
# Install the SKY130 continuous ngspice models into ./pdk (no root needed).
# Pinned to the commit the dataset was generated and validated with.
set -euo pipefail
REPO_URL="https://github.com/fossi-foundation/skywater-pdk-libs-sky130_fd_pr.git"
PIN="${SKY130_FD_PR_COMMIT:-29b55153fd9f4badef05a02667184b81789d1f61}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/pdk/skywater-pdk-libs-sky130_fd_pr"
LIB="$DEST/combined_models/continuous/sky130.lib.spice"

if [[ -f "$LIB" ]]; then
  echo "models already present: $LIB"
  exit 0
fi
mkdir -p "$DEST"
cd "$DEST"
git init -q
git remote add origin "$REPO_URL" 2>/dev/null || true
git sparse-checkout set combined_models            # ~3 MB instead of the whole repo
git fetch -q --depth 1 --filter=blob:none origin "$PIN"
git checkout -q FETCH_HEAD
test -f "$LIB"
echo "installed SKY130 continuous models at commit $PIN"
echo "model library: $LIB"
