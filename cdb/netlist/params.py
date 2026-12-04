"""Device/parameter view of a netlist, used by the parameter fault category.

Ported from the legacy ``pipeline/netlist.py`` (main branch). It works on *normalised* text
(``cdb.netlist.common.normalize``: one space between tokens, no comments, no blank lines), so a
device is one line and editing a parameter rewrites exactly that line.

Handles the flat subcircuit netlists of this repo: one device per line, ``key=value`` parameters
on X-instances, and a plain value as the 4th token of ideal R/C/L lines. Differences from the
legacy helpers:

* every device records its enclosing ``.subckt`` (``Device.subckt``) and ``parse_devices`` can
  restrict itself to one subcircuit (the DUT);
* parameter names are matched case-insensitively (``Device.params`` keys are lower-case,
  ``set_param`` keeps the key's spelling on the line);
* a device whose definition continues on ``+`` lines is flagged (``Device.continued``); the
  parameter category does not edit those (none of the current goldens has one).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SUFFIX = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "m": 1e-3, "u": 1e-6,
           "n": 1e-9, "p": 1e-12, "f": 1e-15}
_NUM_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)(meg|[tgkmunpf])?([a-z]*)$", re.I)


# --------------------------------------------------------------------------- values
def parse_value(text: str) -> float | None:
    """SPICE number -> float: ``'2.2k'`` -> 2200.0, ``'3p'`` -> 3e-12, ``'72'`` -> 72.0,
    ``'10meg'`` -> 1e7. Trailing unit letters are ignored (``'3pF'``). None if not numeric."""
    m = _NUM_RE.match(text.strip())
    if not m:
        return None
    base = float(m.group(1))
    suf = (m.group(2) or "").lower()
    return base * _SUFFIX.get(suf, 1.0)


def format_value(x: float, like: str) -> str:
    """Format ``x`` in the style of the original token ``like``: same SI suffix (same spelling),
    or a plain number when ``like`` has none. Four significant figures (``%.4g``)."""
    m = _NUM_RE.match(like.strip())
    suf = (m.group(2) or "") if m else ""
    if suf:
        return f"{x / _SUFFIX[suf.lower()]:.4g}{suf}"
    return f"{x:.4g}"


# --------------------------------------------------------------------------- devices
@dataclass
class Device:
    line_no: int              # 0-based index into the (normalised) netlist lines
    name: str                 # instance name, e.g. XM1, R1
    kind: str                 # first letter, upper-case: 'X', 'R', 'C', 'L', 'M', ...
    model: str | None         # subckt/model name for X instances (last positional token)
    nodes: list[str]
    params: dict[str, str]    # lower-case key -> raw token (X), or {'value': tok} for R/C/L
    line: str
    subckt: str | None = None           # innermost enclosing .subckt (None at top level)
    continued: bool = False             # definition continues on '+' lines
    param_keys: dict[str, str] = field(default_factory=dict)   # lower-case key -> spelling


def parse_devices(text: str, subckt: str | None = None) -> list[Device]:
    """Every element line of ``text`` in file order.

    With ``subckt`` set, only elements whose innermost enclosing ``.subckt`` has that name
    (case-insensitive) are returned; nested subcircuit definitions are excluded."""
    devices: list[Device] = []
    lines = text.splitlines()
    scope: list[str] = []
    want = subckt.lower() if subckt else None
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith("*") or s.startswith("+"):
            continue
        toks = s.split()
        head = toks[0].lower()
        if head == ".subckt":
            scope.append(toks[1] if len(toks) > 1 else "")
            continue
        if head.startswith(".ends"):
            if scope:
                scope.pop()
            continue
        if s.startswith("."):
            continue
        cur = scope[-1] if scope else None
        if want is not None and (cur is None or cur.lower() != want):
            continue
        continued = i + 1 < len(lines) and lines[i + 1].lstrip().startswith("+")
        name, kind = toks[0], toks[0][0].upper()
        if kind == "X":
            pos = [t for t in toks[1:] if "=" not in t]
            kv = [t.split("=", 1) for t in toks[1:] if "=" in t]
            params = {k.lower(): v for k, v in kv}
            keys = {k.lower(): k for k, _ in kv}
            dev = Device(i, name, kind, pos[-1] if pos else None, pos[:-1], params, line,
                         cur, continued, keys)
        elif kind in "RCL" and len(toks) >= 4:
            dev = Device(i, name, kind, None, toks[1:3], {"value": toks[3]}, line, cur, continued)
        else:
            dev = Device(i, name, kind, None, toks[1:], {}, line, cur, continued)
        devices.append(dev)
    return devices


def set_param(line: str, param: str, new_token: str, *, insert: bool = False) -> str:
    """Return ``line`` (normalised: tokens joined by one space) with one parameter replaced.

    ``param == "value"`` replaces the 4th token of an R/C/L line. Otherwise the first
    ``param=...`` token (key matched case-insensitively, spelling kept) gets ``new_token``.
    With ``insert=True`` a missing ``param=`` is appended (e.g. adding ``m=2``)."""
    toks = line.split()
    if param == "value":
        toks[3] = new_token
    else:
        for j, t in enumerate(toks):
            key = t.split("=", 1)[0]
            if "=" in t and key.lower() == param.lower():
                toks[j] = f"{key}={new_token}"
                break
        else:
            if not insert:
                raise KeyError(f"{param} not on line: {line}")
            toks.append(f"{param}={new_token}")
    return " ".join(toks)


def replace_line(text: str, line_no: int, new_line: str) -> str:
    """``text`` with line ``line_no`` (0-based) replaced; keeps the trailing newline."""
    lines = text.splitlines()
    lines[line_no] = new_line
    return "\n".join(lines) + "\n"
