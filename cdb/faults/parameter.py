"""Parameter faults: one device value scaled by a factor (ported from legacy ``faults/parameter.py``).

Every editable value of a device inside the DUT subcircuit (``circuit.top``) is scaled by each of
``DEFAULT_FACTORS``:

* MOSFET (``*fet*``):          ``w``, ``l`` and ``m`` (``m`` only when present on the line)
* poly resistor (``*res_*``):  ``l``
* MIM cap (``*cap_*``):        ``w``
* BJT (``*npn*``/``*pnp*``):   ``m``; inserted as ``m=<n>`` when absent (implicit ``m=1``)
* ideal R / C / L:             the value

Values below the SKY130 minimum sizes are not realistic devices and are skipped
(``MIN_FET_L``, ``MIN_FET_W_PER_FINGER``, ``MIN_MIM_W``). Integer parameters are rounded and
must stay >= 1. Identical parallel devices (same nodes, model and parameters, e.g. the unit
BJTs of a bandgap) form one site: editing any one of them is the same fault.

New values are written in the old token's style (``format_value``: same SI suffix, no exponent
notation unless the old token used it, a decimal point if it had one, at most 4 significant
figures), so the edited token does not stand out. Legacy wrote ``%.4g`` (``l=4e+04``, ``w=2``
for ``w=1.0`` x 2); only the spelling of those values changed, not the values or the order.

The category only proposes candidates (``strategy = "exhaustive"``: the set is small, every
candidate is simulated). Order is the legacy one: device order in the golden, then parameter
(``w``, ``l``, ``m`` / ``value``), then factor. Selection, acceptance, de-duplication by
symptom and difficulty labelling are done by the shared driver.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

from cdb.faults.base import Candidate, FaultCategory
from cdb.netlist.common import normalize
from cdb.netlist.params import Device, format_value, parse_devices, parse_value, replace_line, set_param

if TYPE_CHECKING:  # pragma: no cover
    from cdb.circuit import Circuit

DEFAULT_FACTORS = [0.1, 0.25, 0.5, 0.8, 1.25, 2.0, 4.0, 10.0]

# SKY130 layout limits; candidates below these are not realistic devices.
MIN_FET_L = 0.15
MIN_FET_W_PER_FINGER = 0.42
MIN_MIM_W = 2.0

INTEGER_PARAMS = ("m", "mult", "nf")


@dataclass
class Site:
    device: Device
    param: str
    old_token: str
    old_value: float
    integer: bool
    implicit: bool = False   # param absent from the line (e.g. m=1 by default); edit inserts it


@dataclass
class Edit:
    site: Site
    factor: float            # realised factor new/old (integer rounding can move it)
    new_token: str
    faulted_text: str


def editable_sites(devices: list[Device]) -> list[Site]:
    """Every value a parameter fault may change, in device order.

    Identical parallel devices (same nodes, model and parameters, e.g. the eight
    unit BJTs of a bandgap) are one site: changing any one of them is the same fault.
    Note: on SKY130 subcircuits ``mult=`` only scales Monte Carlo mismatch; the device
    count is ``m=``, so BJT faults edit (or insert) ``m``. Devices whose definition
    continues on ``+`` lines are not edited (a one-line edit could not reach them safely).
    """
    sites, seen_shapes = [], set()
    for d in devices:
        if d.continued:
            continue
        shape = tuple(d.line.split()[1:])
        if shape in seen_shapes:
            continue
        seen_shapes.add(shape)
        implicit = set()
        if d.kind == "X" and d.model:
            m = d.model.lower()
            if "fet" in m:
                names = ["w", "l"] + (["m"] if "m" in d.params else [])
            elif "res_" in m:
                names = ["l"]
            elif "cap_" in m:
                names = ["w"]
            elif "npn" in m or "pnp" in m:
                names = ["m"]
                if "m" not in d.params:
                    implicit.add("m")
            else:
                names = []
        elif d.kind in "RCL":
            names = ["value"]
        else:
            names = []
        for p in names:
            tok = "1" if p in implicit else d.params.get(p)
            val = parse_value(tok) if tok is not None else None
            if val is None or val <= 0:
                continue
            sites.append(Site(d, p, tok, val, integer=p in INTEGER_PARAMS, implicit=p in implicit))
    return sites


def candidate_values(site: Site, factors: list[float]) -> list[tuple[float, str]]:
    """``(realised factor, new token)`` for every factor that gives a new, realistic value."""
    out, seen = [], {site.old_value}
    tokens = {site.old_token}
    d, model = site.device, (site.device.model or "").lower()
    for f in factors:
        new = site.old_value * f
        if site.integer:
            new = float(round(new))
            if new < 1:
                continue
        if new in seen:
            continue
        if "fet" in model:
            nf = parse_value(d.params.get("nf", "1")) or 1
            if site.param == "l" and new < MIN_FET_L:
                continue
            if site.param == "w" and new / nf < MIN_FET_W_PER_FINGER:
                continue
        if "cap_" in model and site.param == "w" and new < MIN_MIM_W:
            continue
        token = str(int(new)) if site.integer else format_value(new, site.old_token)
        if token in tokens:          # 4-significant-figure formatting collapsed two values
            continue
        seen.add(new)
        tokens.add(token)
        out.append((new / site.old_value, token))
    return out


def enumerate_edits(text: str, top: str, factors: list[float] = DEFAULT_FACTORS) -> Iterator[Edit]:
    """Every single-value edit of the devices inside subckt ``top`` of normalised ``text``."""
    for site in editable_sites(parse_devices(text, subckt=top)):
        for f, token in candidate_values(site, factors):
            new_line = set_param(site.device.line, site.param, token, insert=site.implicit)
            yield Edit(site, f, token, replace_line(text, site.device.line_no, new_line))


def describe(e: Edit) -> str:
    s = e.site
    old = f"implicit {s.old_token}" if s.implicit else s.old_token
    return f"{s.device.name} {s.param} scaled {round(e.factor, 4):g}x ({old} -> {e.new_token})"


class ParameterFaults(FaultCategory):
    name = "parameter"
    token = "param"
    strategy = "exhaustive"

    def __init__(self, factors: list[float] | None = None):
        self.factors = list(factors) if factors else list(DEFAULT_FACTORS)

    def candidates(self, circuit: "Circuit", rng: random.Random) -> Iterator[Candidate]:
        """Every legacy candidate, in the legacy deterministic order (``rng`` is unused)."""
        golden = circuit.golden
        for e in enumerate_edits(golden, circuit.top, self.factors):
            text = e.faulted_text
            assert normalize(text) == text, f"{circuit.name}: edit not normalised"
            assert text != golden, f"{circuit.name}: edit is a no-op"
            s = e.site
            yield Candidate(
                operator="scale",
                sites=[f"{circuit.top}/{s.device.name}"],
                faulted_text=text,
                description=describe(e),
                args={"param": s.param, "old": s.old_token, "new": e.new_token,
                      "factor": round(e.factor, 4), "implicit": s.implicit},
                blocks=[],
                bias_net=False,
                diversity_key=f"scale:{s.param}",
            )
