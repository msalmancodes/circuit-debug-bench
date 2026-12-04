"""Simulator and model-library locations, the per-run .spiceinit, and the toolchain fingerprint.

Everything is overridable with environment variables (no root needed):

    NGSPICE           ngspice executable (default: ``ngspice`` on PATH)
    SKY130_MODEL_LIB  SKY130 *continuous* model library (``.../combined/sky130.lib.spice``)
    SKY130_STD_LIB    SKY130 *standard* model library (``.../libs.tech/ngspice/sky130.lib.spice``)
    PDK_ROOT          volare PDK root (default ``~/.volare``; ``make setup`` installs there)
    FI_WORKERS        ngspice threads inside one ADB evaluation (default 2)

Search order for the model library of a variant: the environment variable, then ``$PDK_ROOT``,
then the Analog Design Bench Docker paths (``/opt/sky130/...``).

The fingerprint (``fingerprint()``) is what every cache key and every ``fault.json`` records: the
ngspice version, a hash of the whole model tree and a hash of the ``.spiceinit`` text. A change in
any of them invalidates cached simulations.
"""

from __future__ import annotations

import functools
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml

from cdb.paths import CONFIG_PATH

VARIANTS = ("continuous", "standard")
_LIB_ENV = {"continuous": "SKY130_MODEL_LIB", "standard": "SKY130_STD_LIB"}
_LIB_UNDER_PDK = {"continuous": "sky130A/libs.tech/combined/sky130.lib.spice",
                  "standard": "sky130A/libs.tech/ngspice/sky130.lib.spice"}
_LIB_DOCKER = {"continuous": "/opt/sky130/continuous/sky130.lib.spice",
               "standard": "/opt/sky130/pdk/sky130A/libs.tech/ngspice/sky130.lib.spice"}
DEFAULT_SPICEINIT = "set num_threads=1"


class ToolchainError(RuntimeError):
    """ngspice or the SKY130 models are missing or misconfigured (not a netlist problem)."""


def _sha16(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def config() -> dict:
    """config/dataset.yaml, or $CDB_CONFIG (set by `cdb.build --config`; cached; {} when absent)."""
    try:
        return yaml.safe_load(Path(os.environ.get("CDB_CONFIG", CONFIG_PATH)).read_text()) or {}
    except FileNotFoundError:
        return {}


# --------------------------------------------------------------------------- ngspice
def ngspice() -> str:
    """Absolute path of the ngspice executable (``$NGSPICE`` or ``ngspice`` on PATH)."""
    exe = os.environ.get("NGSPICE", "ngspice")
    found = shutil.which(exe)
    if found is None:
        raise ToolchainError(
            f"ngspice not found ({exe!r}). Install ngspice >= 42 (brew install ngspice / "
            f"apt install ngspice / conda env create -f environment.yml) or export NGSPICE=/path/to/ngspice")
    return found


@functools.lru_cache(maxsize=None)
def _ngspice_version(exe: str) -> str:
    try:
        out = subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=60,
                             stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolchainError(f"cannot run {exe} -v: {exc}") from exc
    m = re.search(r"ngspice-(\d+(?:\.\d+)*)", out.stdout + out.stderr)
    if not m:
        raise ToolchainError(f"cannot parse the ngspice version from `{exe} -v`")
    return m.group(1)


def ngspice_version() -> str:
    """Major ngspice version string, e.g. ``"47"``."""
    return _ngspice_version(ngspice())


# --------------------------------------------------------------------------- model library
def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ToolchainError(f"unknown model-library variant {variant!r} (expected one of {VARIANTS})")


def model_lib(variant: str = "continuous") -> Path:
    """Path of the SKY130 ``sky130.lib.spice`` for ``variant`` (``continuous`` | ``standard``)."""
    _check_variant(variant)
    env = os.environ.get(_LIB_ENV[variant])
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise ToolchainError(f"{_LIB_ENV[variant]}={env} does not exist")
        return p.absolute()
    pdk_root = Path(os.environ.get("PDK_ROOT") or Path.home() / ".volare").expanduser()
    for cand in (pdk_root / _LIB_UNDER_PDK[variant], Path(_LIB_DOCKER[variant])):
        if cand.is_file():
            return cand.absolute()
    raise ToolchainError(
        f"SKY130 {variant} model library not found (looked at ${_LIB_ENV[variant]}, "
        f"{pdk_root / _LIB_UNDER_PDK[variant]}, {_LIB_DOCKER[variant]}). "
        f"Run `make setup` (scripts/setup_pdk.sh) or export {_LIB_ENV[variant]}=/path/to/sky130.lib.spice")


def pdk_version(variant: str = "continuous") -> str | None:
    """open_pdks version of the model library when it lives in a volare tree, else ``None``."""
    real = model_lib(variant).resolve()
    parts = real.parts
    if "versions" in parts:
        i = parts.index("versions")
        if i + 1 < len(parts):
            return parts[i + 1]
    return None


# --------------------------------------------------------------------------- .spiceinit
def spiceinit(variant: str = "continuous") -> str:
    """Text of the ``.spiceinit`` written into every run directory.

    ``config/dataset.yaml: toolchain.spiceinit`` (default ``set num_threads=1``); the standard
    library additionally needs ``set ngbehavior=hsa`` (it does not simulate without it)."""
    _check_variant(variant)
    base = str((config().get("toolchain") or {}).get("spiceinit") or DEFAULT_SPICEINIT)
    lines = [l.strip() for l in base.splitlines() if l.strip()]
    if variant == "standard" and "set ngbehavior=hsa" not in lines:
        lines.append("set ngbehavior=hsa")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- fingerprint
@functools.lru_cache(maxsize=None)
def _tree_sha16(root: str) -> str:
    """Hash of every file under ``root`` (recursive, sorted relative paths, path + content)."""
    h = hashlib.sha256()
    base = Path(root)
    files = sorted(p for p in base.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(base).as_posix()
        h.update(rel.encode() + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


@functools.lru_cache(maxsize=None)
def _fingerprint(variant: str, exe: str, lib: str, init: str) -> tuple:
    version = _ngspice_version(exe)
    tree = _tree_sha16(str(Path(lib).resolve().parent))
    init_h = _sha16(init)
    overall = _sha16(f"ngspice={version}\nmodels={tree}\nspiceinit={init_h}\nvariant={variant}\n")
    return version, tree, init_h, overall


def fingerprint(variant: str = "continuous") -> dict:
    """Toolchain identity: ngspice version, model-tree hash, .spiceinit hash and an overall hash.

    The model-tree hash covers every file under the directory that holds ``sky130.lib.spice``; it
    is computed once per process."""
    exe, lib, init = ngspice(), model_lib(variant), spiceinit(variant)
    version, tree, init_h, overall = _fingerprint(variant, exe, str(lib), init)
    return {"ngspice": version, "pdk_variant": variant, "pdk_version": pdk_version(variant),
            "model_tree_sha16": tree, "spiceinit_sha16": init_h, "sha16": overall}


# --------------------------------------------------------------------------- parallelism
def workers() -> int:
    """Concurrent ngspice runs inside one ADB evaluation (``$FI_WORKERS``, default 2)."""
    try:
        return max(1, int(os.environ.get("FI_WORKERS", "2")))
    except ValueError:
        raise ToolchainError(f"FI_WORKERS={os.environ['FI_WORKERS']!r} is not an integer") from None
