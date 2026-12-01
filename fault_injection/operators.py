"""Component / structural fault operators.

Category boundary (agreed with the other three categories in the proposal):
  * Connectivity  - one terminal is floated or moved to a different node.
  * Parameter     - a numeric size/bias/value is scaled; the device stays the same.
  * Component / structural (this file) - the *device itself* is wrong:
      delete        a device or subcircuit instance is missing
      polarity      NMOS <-> PMOS of the same geometry (bulk retied to the matching rail)
      model         a different PDK flavour of the same device class (e.g. xhigh -> high poly)
      pair_swap     two devices of the same model have their bodies (geometry) exchanged
      pin_order     a device is instantiated with two of its *own* terminals permuted
      duplicate     a copy-paste duplicate of a device is placed in parallel
      substitute    a subcircuit instance uses the wrong master with the same pin count
No operator introduces a new net or touches a device other than the one(s) named.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from netlist import Edit, Element, Netlist

MOS_POLARITY = {
    "sky130_fd_pr__nfet_01v8": "sky130_fd_pr__pfet_01v8",
    "sky130_fd_pr__pfet_01v8": "sky130_fd_pr__nfet_01v8",
}
MOS_TERMS = ("d", "g", "s", "b")
RES_TERMS = ("r0", "r1", "sub")



@dataclass
class Fault:
    op: str
    sites: list[str]                 # element keys "scope/name"
    args: dict = field(default_factory=dict)
    edits: list[Edit] = field(default_factory=list)
    before: list[str] = field(default_factory=list)
    after: list[str] = field(default_factory=list)
    description: str = ""

    @property
    def fid(self) -> str:
        arg = ",".join(f"{k}={v}" for k, v in sorted(self.args.items()))
        return f"{self.op}:{'+'.join(self.sites)}" + (f":{arg}" if arg else "")


def _replace(el: Element, new: Element) -> Edit:
    return Edit("replace", el.line_no, new.render())


def _rail(net: Netlist, scope: str, want: str) -> str:
    pins = net.subckts[scope].pins
    for cand in ((want,) + (("vdd", "vdrv") if want == "vdd" else ("vss", "gnd", "0"))):
        if cand in pins:
            return cand
    raise ValueError(f"no {want} rail in {scope}")


def delete(net: Netlist, key: str) -> Fault:
    el = net.find(key)
    return Fault("delete", [key], {}, [Edit("delete", el.line_no)], [el.render()], [],
                 f"{el.name} ({el.master or el.kind}) is missing from {el.scope}")


def polarity(net: Netlist, key: str) -> Fault:
    el = net.find(key)
    new = copy.deepcopy(el)
    new.master = MOS_POLARITY[el.master.lower()]
    new.nodes[3] = _rail(net, el.scope, "vdd" if "pfet" in new.master else "vss")
    return Fault("polarity", [key], {"to": new.master.split("__")[1]}, [_replace(el, new)],
                 [el.render()], [new.render()],
                 f"{el.name} uses {new.master} instead of {el.master} (wrong device polarity)")


def model(net: Netlist, key: str, to_model: str) -> Fault:
    el = net.find(key)
    new = copy.deepcopy(el)
    new.master = to_model
    return Fault("model", [key], {"to": to_model.split("__")[1]}, [_replace(el, new)],
                 [el.render()], [new.render()],
                 f"{el.name} uses {to_model} instead of {el.master} (wrong device flavour)")


def pair_swap(net: Netlist, key_a: str, key_b: str) -> Fault:
    a, b = net.find(key_a), net.find(key_b)
    if a.kind != b.kind or (a.master or "").lower() != (b.master or "").lower():
        raise ValueError("pair_swap needs two devices of the same model")
    if a.body() == b.body():
        raise ValueError("identical bodies: swap would be a no-op")
    na, nb = copy.deepcopy(a), copy.deepcopy(b)
    na.value, nb.value = b.value, a.value
    na.params, nb.params = list(b.params), list(a.params)
    return Fault("pair_swap", [key_a, key_b], {}, [_replace(a, na), _replace(b, nb)],
                 [a.render(), b.render()], [na.render(), nb.render()],
                 f"{a.name} and {b.name} have their device geometry/values exchanged")


def pin_order(net: Netlist, key: str, i: int, j: int, labels: tuple[str, ...]) -> Fault:
    el = net.find(key)
    if el.nodes[i] == el.nodes[j]:
        raise ValueError("permuting two terminals on the same net is a no-op")
    new = copy.deepcopy(el)
    new.nodes[i], new.nodes[j] = el.nodes[j], el.nodes[i]
    tag = f"{labels[i]}<->{labels[j]}"
    return Fault("pin_order", [key], {"swap": tag}, [_replace(el, new)],
                 [el.render()], [new.render()],
                 f"{el.name} is instantiated with terminals {tag} in the wrong order")


def duplicate(net: Netlist, key: str) -> Fault:
    el = net.find(key)
    new = copy.deepcopy(el)
    new.name = el.name + "_dup"
    return Fault("duplicate", [key], {}, [Edit("insert_after", el.line_no, new.render())],
                 [el.render()], [el.render(), new.render()],
                 f"{el.name} is duplicated in parallel (copy-paste error)")


def substitute(net: Netlist, key: str, to_master: str) -> Fault:
    el = net.find(key)
    if len(net.subckts[to_master].pins) != len(el.nodes):
        raise ValueError("pin count mismatch")
    new = copy.deepcopy(el)
    new.master = to_master
    return Fault("substitute", [key], {"to": to_master}, [_replace(el, new)],
                 [el.render()], [new.render()],
                 f"{el.name} instantiates {to_master} instead of {el.master}")


def compose(faults: list[Fault]) -> Fault:
    keys = [k for f in faults for k in f.sites]
    if len(keys) != len(set(keys)):
        raise ValueError("faults overlap on a device")
    lines = [e.line_no for f in faults for e in f.edits]
    if len(lines) != len(set(lines)):
        raise ValueError("faults overlap on a line")
    return Fault("multi", keys, {"n": len(faults)},
                 [e for f in faults for e in f.edits],
                 [x for f in faults for x in f.before], [x for f in faults for x in f.after],
                 " AND ".join(f.description for f in faults))
