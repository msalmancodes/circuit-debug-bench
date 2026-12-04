"""Run one ngspice batch simulation in a clean, space-free directory.

``run_ngspice(deck_text, files, variant=..., timeout=...)``:

* creates a fresh temporary run directory whose path contains no whitespace;
* writes ``.spiceinit`` from ``toolchain.spiceinit(variant)`` (and points ``$HOME`` at the run
  directory), so a personal ``~/.spiceinit`` cannot change results;
* exposes the model library through a symlink ``<run>/pdk -> <dir of sky130.lib.spice>``: ngspice
  fails when the *model library* path contains spaces, and no path it sees here does;
* writes every ``files`` entry (``{relative name: text}``) into the run directory;
* replaces the placeholders in ``deck_text`` with *quoted* absolute paths inside the run directory:
  ``__PDK_LIB__`` -> ``"<run>/pdk/sky130.lib.spice"`` and ``__CIRCUIT__`` -> ``"<run>/circuit.spi"``;
* returns ``SimRun(returncode, log, raw_text, timed_out)``. The log is stdout followed by stderr
  (if any), with the run-directory path replaced by ``<run>`` so it contains no temp path.
  On timeout the process is killed, ``timed_out`` is True and ``returncode`` is -9.
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from cdb import toolchain

PDK_TOKEN = "__PDK_LIB__"
CIRCUIT_TOKEN = "__CIRCUIT__"
CIRCUIT_FILE = "circuit.spi"
DECK_FILE = "deck.spi"
RUN_PLACEHOLDER = "<run>"
DEFAULT_TIMEOUT_S = 1200


@dataclass
class SimRun:
    returncode: int
    log: str
    raw_text: str | None = None
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    @property
    def stdout(self) -> str:
        """The stdout part of the log (measurement/METRIC lines are printed there)."""
        return self.log.split(_STDERR_SEP, 1)[0]


_STDERR_SEP = "\n--- stderr ---\n"


def space_free_tmp() -> Path:
    """A temporary-directory base whose path has no whitespace (``$TMPDIR`` if usable, else /tmp)."""
    for base in (tempfile.gettempdir(), "/tmp", "/var/tmp"):
        if base and not any(ch.isspace() for ch in base) and os.path.isdir(base) \
                and os.access(base, os.W_OK):
            return Path(base)
    raise toolchain.ToolchainError("no writable temporary directory without spaces "
                                   "(set TMPDIR to such a directory)")


def _decode(x) -> str:
    if x is None:
        return ""
    if isinstance(x, bytes):
        return x.decode(errors="replace")
    return x


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def scrub(text: str, run: Path) -> str:
    """Replace every spelling of the run-directory path with ``<run>`` (longest first)."""
    spellings = {str(run), os.path.realpath(run)}
    for s in sorted(spellings, key=len, reverse=True):
        text = text.replace(s, RUN_PLACEHOLDER)
    return text


def run_ngspice(deck_text: str, files: dict[str, str] | None = None, *,
                variant: str = "continuous", timeout: float = DEFAULT_TIMEOUT_S,
                want_raw: bool = False, deck_name: str = DECK_FILE) -> SimRun:
    exe = toolchain.ngspice()
    lib = toolchain.model_lib(variant)
    init = toolchain.spiceinit(variant)
    with tempfile.TemporaryDirectory(prefix="cdb-run-", dir=space_free_tmp()) as tmp:
        run = Path(tmp)
        (run / ".spiceinit").write_text(init)
        (run / "pdk").symlink_to(lib.resolve().parent, target_is_directory=True)
        for name, text in (files or {}).items():
            p = run / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        deck = (deck_text.replace(PDK_TOKEN, f'"{run / "pdk" / lib.name}"')
                .replace(CIRCUIT_TOKEN, f'"{run / CIRCUIT_FILE}"'))
        deck_path = run / deck_name
        deck_path.write_text(deck)
        raw_path = run / (Path(deck_name).stem + ".raw")
        cmd = [exe, "-b"] + (["-r", str(raw_path)] if want_raw else []) + [str(deck_path)]
        env = dict(os.environ, HOME=str(run), OMP_NUM_THREADS="1")
        env.pop("NGSPICE_INPUT_DIR", None)
        timed_out = False
        # Own process group, so a timeout (or Ctrl-C) kills ngspice and anything it spawned.
        proc = subprocess.Popen(cmd, cwd=run, env=env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                errors="replace", start_new_session=True)
        try:
            out, err = proc.communicate(timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            out, err = proc.communicate()
            timed_out, rc = True, -9
            out = _decode(out) + "\n*** TIMEOUT ***\n"
        except BaseException:
            _kill_group(proc)
            proc.wait()
            raise
        out, err = _decode(out), _decode(err)
        log = out + (_STDERR_SEP + err if err.strip() else "")
        raw_text = None
        if want_raw and rc == 0 and raw_path.is_file():
            raw_text = raw_path.read_text(errors="replace")
        return SimRun(rc, scrub(log, run), raw_text, timed_out)
