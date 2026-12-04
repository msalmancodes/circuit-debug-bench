#!/usr/bin/env bash
# Install the pinned SKY130 PDK models with volare (no root needed).
#
#   ./scripts/setup_pdk.sh            # into ${PDK_ROOT:-$HOME/.volare}
#   PDK_ROOT=/some/dir ./scripts/setup_pdk.sh
#
# The dataset is built with the *continuous* models of open_pdks version PDK_VERSION
# (config/dataset.yaml: toolchain.volare_version). cdb/toolchain.py finds them at
#   $PDK_ROOT/sky130A/libs.tech/combined/sky130.lib.spice     (continuous, every circuit)
#   $PDK_ROOT/sky130A/libs.tech/ngspice/sky130.lib.spice      (standard, osc_2m only)
# Override with SKY130_MODEL_LIB / SKY130_STD_LIB if the models live elsewhere.
set -euo pipefail

PDK_VERSION="${PDK_VERSION:-c6d73a35f524070e85faff4a6a9eef49553ebc2b}"
PDK_ROOT="${PDK_ROOT:-$HOME/.volare}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
LIB="$PDK_ROOT/sky130A/libs.tech/combined/sky130.lib.spice"

if [[ -f "$LIB" ]]; then
  echo "SKY130 continuous models already present."
  real="$(cd "$(dirname "$LIB")" && pwd -P)"
  if [[ "$real" != *"$PDK_VERSION"* ]]; then
    echo "warning: the enabled PDK is not version $PDK_VERSION ($real)." >&2
    echo "         run: $PY -m volare enable --pdk sky130 --pdk-root \"$PDK_ROOT\" $PDK_VERSION" >&2
  fi
else
  if ! "$PY" -c "import volare" 2>/dev/null; then
    spec="$(grep -E '^volare' "$ROOT/requirements.txt" | head -1 | sed 's/[[:space:]]*#.*//')"
    spec="${spec:-volare}"
    echo "installing $spec ..."
    if "$PY" -c 'import os, sys; sys.exit(0 if os.access(sys.prefix, os.W_OK) else 1)'; then
      "$PY" -m pip install --quiet "$spec"            # virtualenv / conda env / user-owned Python
    else
      "$PY" -m pip install --quiet --user "$spec"     # system Python: no root
    fi
  fi
  echo "enabling sky130 $PDK_VERSION in $PDK_ROOT (downloaded once) ..."
  "$PY" -m volare enable --pdk sky130 --pdk-root "$PDK_ROOT" "$PDK_VERSION"
  test -f "$LIB" || { echo "error: $LIB not found after volare enable" >&2; exit 1; }
fi

case "$LIB" in
  *" "*) echo "note: the model path contains spaces; cdb runs ngspice through a space-free symlink." ;;
esac
if command -v "${NGSPICE:-ngspice}" >/dev/null 2>&1; then
  echo "ngspice: $("${NGSPICE:-ngspice}" -v 2>&1 | grep -Eo 'ngspice-[0-9]+' | head -1)"
else
  echo "warning: ngspice not found on PATH (install it or export NGSPICE=/path/to/ngspice)" >&2
fi
echo "model library: $LIB"
