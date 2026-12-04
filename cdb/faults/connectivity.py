"""Connectivity faults: one pin (or a few pins) of a device wired to the wrong net.

Ported from legacy ``connectivity/faults/connectivity.py`` (operators ``Ops``, the DUT view
``CircuitView``, the ``EASY_OPS`` / ``MEDIUM_OPS`` specs and ``bias_fault``). Every fault is a list
of atomic ``set_node`` edits on elements of the DUT subcircuit (``circuit.top``)::

    {"op": "set_node", "elem", "term", "role", "old", "new"}

No element is ever added or removed, so the faulted netlist has the golden's line count and
only the rewired lines differ. Operators (``Candidate.operator``):

    float_terminal   one terminal moved onto a new, otherwise unconnected net
    misroute         one terminal moved to another existing net (a rail, or a net 1-2 hops away)
    bridge           every pin of an internal net moved onto another net (rail or internal)
    swap_pins        two pins of one device exchanged (D/S swap excluded: symmetric)
    cross_wire       two devices of the same type exchange one connection
    bulk_misconnect  bulk tied to the source or to the opposite rail
    open_net         2..n-1 terminals of a net split off onto a new net

Changes from legacy:

* Singles only. Legacy "combined" (2-3 faults) instances are built by the shared composer from
  accepted singles. Legacy bias-network faults stay singles with ``bias_net=True``.
* New nets get neutral names (``n1``; ``N4`` in an upper-case netlist) via
  ``cdb.netlist.common.fresh_name`` instead of ``net1``, which gave the fault away.
* Faults are applied to the normalised golden (``circuit.golden``).
* The "[bias network]" description prefix is gone; ``Candidate.bias_net`` carries it.
* Only the "pure" legacy variant (rewire pins, add nothing) is kept; it is the one the legacy
  dataset used.

Draw order (``candidates``): a fixed interleaving of three pools, ``SCHEDULE``. Each pool keeps a
round-robin counter ``rr`` over its specs (easy -> ``EASY_OPS``, medium -> ``MEDIUM_OPS``,
hard -> ``bias_fault``), and every attempt gets its own seed ``rng.randrange(2**31)``, as in
legacy, so ``sample_single(view, pool, rr, attempt_seed)`` reproduces a legacy draw exactly
(up to the fresh-net name). The pool is only a prior: the driver labels singles by simulated
severity.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator

from cdb.faults.base import Candidate, FaultCategory
from cdb.netlist.common import fresh_name, identifiers, normalize
from cdb.netlist.lossless import SOURCE_KINDS, Netlist, net_distances

if TYPE_CHECKING:  # pragma: no cover
    from cdb.circuit import Circuit

GROUND_RE = re.compile(r"^(0|gnd!?|vss!?|avss|vssa|vgnd|dvss|agnd)$", re.I)
SUPPLY_RE = re.compile(r"^(vdd!?|vcc|avdd|vdda|vpwr|dvdd|vdd\w*)$", re.I)
BIAS_PORT_RE = re.compile(r"(ibias|iref|vbias|ib\d*|bias)", re.I)

ROLE_NAMES = {"d": "drain", "g": "gate", "s": "source", "b": "bulk", "c": "collector",
              "e": "emitter", "a": "anode", "k": "cathode", "p": "pin 1", "n": "pin 2"}


@dataclass
class Fault:
    op: str
    edits: list               # set_node edits
    description: str
    sites: list               # element names touched (may repeat, legacy order)
    nets: list                # nets involved
    prior: str                # easy / medium / hard (legacy structural prior)
    tags: dict = field(default_factory=dict)


# ---------------------------------------------------------------- edits
def apply_edits(nl: Netlist, scope: str | None, edits: list) -> Netlist:
    for e in edits:
        if e["op"] != "set_node":
            raise ValueError(f"connectivity faults only rewire pins, got {e['op']!r}")
        el = nl.find(scope, e["elem"])
        cur = el.nodes[e["term"]]
        if cur.lower() != e["old"].lower():
            raise ValueError(f"{e['elem']} terminal {e['term']} is {cur}, expected {e['old']}")
        el.nodes[e["term"]] = e["new"]
    return nl


def invert_edits(edits: list) -> list:
    return [{**e, "old": e["new"], "new": e["old"]} for e in reversed(edits)]


def apply_fault(text: str, scope: str, edits: list) -> str:
    return apply_edits(Netlist(text), scope, edits).render()


# ---------------------------------------------------------------- view
class CircuitView:
    """Structural view of the DUT scope used to pick fault sites.

    ``bias_nets``: configured bias nets (``circuit.yaml``); when empty or None the legacy
    heuristic (``detected_bias_nets``) is used.
    """

    def __init__(self, nl: Netlist, scope: str | None, rails: dict | None = None,
                 include=None, exclude=None, fault_sources: bool = False,
                 bias_nets=None):
        self.nl, self.scope = nl, scope
        els = nl.elements(scope)
        if include:
            els = [e for e in els if any(re.search(p, e.name, re.I) for p in include)]
        if exclude:
            els = [e for e in els if not any(re.search(p, e.name, re.I) for p in exclude)]
        self.all_elements = els
        self.elements = [e for e in els if fault_sources or e.kind not in SOURCE_KINDS]
        self.nets = nl.nets(elements=els)
        self.ports = [p.lower() for p in nl.ports(scope)]
        rails = rails or {}
        g = [x.lower() for x in rails.get("ground", [])]
        s = [x.lower() for x in rails.get("supply", [])]
        candidates = set(self.nets) | set(self.ports)
        self.ground = {n for n in candidates if n in g or GROUND_RE.match(n)}
        self.supply = {n for n in candidates if n in s or (not s and SUPPLY_RE.match(n))}
        self.rails = self.ground | self.supply
        self.display: dict[str, str] = {}
        for e in els:
            for n in e.nodes:
                self.display.setdefault(n.lower(), n)
        for p in nl.ports(scope):
            self.display.setdefault(p.lower(), p)
        self.ground_name = next(iter(sorted(self.ground)), "0")
        self.ground_name = self.display.get(self.ground_name, self.ground_name)
        self._configured_bias = [n.lower() for n in (bias_nets or [])]
        # names a new net must avoid: every identifier in the netlist (nets, devices, models...)
        self._taken = identifiers(nl.text) | nl.all_node_names()
        named = [self.display[n] for n in self.nets if any(ch.isalpha() for ch in n)]
        upper = sum(n.isupper() for n in named)
        self._net_prefix = "N" if upper > len(named) - upper else "n"

    # terminals ---------------------------------------------------------
    def terminals(self, role_classes=None, exclude_elems=()):
        out = []
        excl = {x.lower() for x in exclude_elems}
        for e in self.elements:
            if e.key in excl:
                continue
            for i, n in enumerate(e.nodes):
                rc = e.role_class(i)
                if role_classes and rc not in role_classes:
                    continue
                out.append((e, i, rc, n))
        return out

    def internal_nets(self) -> list[str]:
        return [n for n in self.nets if n not in self.rails]

    def detected_bias_nets(self) -> list[str]:
        """Legacy heuristic: a net driving >= 3 gates with a diode-connected device on it, or a
        bias-like port driving >= 2 gates."""
        out = []
        for net, conns in self.nets.items():
            if net in self.rails:
                continue
            gates = [(e, i) for e, i in conns if e.kind == "mos" and e.roles[i] == "g"]
            diode = any(e.nodes[0].lower() == net for e, i in gates)
            if (diode and len(gates) >= 3) or (BIAS_PORT_RE.search(net) and net in self.ports
                                               and len(gates) >= 2):
                out.append(net)
        return out

    def bias_nets(self) -> list[str]:
        if self._configured_bias:
            return [n for n in self._configured_bias if n in self.nets and n not in self.rails]
        return self.detected_bias_nets()

    def diode_ref_devices(self, net: str):
        return [e for e, i in self.nets.get(net, [])
                if e.kind == "mos" and e.roles[i] == "g" and e.nodes[0].lower() == net]

    def role_name(self, e, i) -> str:
        return ROLE_NAMES.get(e.roles[i], f"terminal {i + 1}")

    # fresh names -------------------------------------------------------
    def fresh_node(self, taken=()) -> str:
        """A neutral, deterministic name for a new net (``n1``, or ``N4`` in an upper-case
        netlist that already has N1..N3)."""
        return fresh_name(self._net_prefix, self._taken | {t.lower() for t in taken})


# ---------------------------------------------------------------- operators
class Ops:
    """Legacy operators (the "pure" variant: pins are only rewired, nothing is added).

    Random draws are made exactly as in legacy, so the same ``rng`` state picks the same site.
    """

    def __init__(self, view: CircuitView, rng: random.Random):
        self.v, self.rng = view, rng

    def _pick(self, seq):
        return self.rng.choice(seq) if seq else None

    def _name(self, n: str) -> str:
        return self.v.display.get(n.lower(), n)

    # float one terminal: the wire is cut, the pin sits on a new, unconnected net
    def float_terminal(self, role_classes=("g",), exclude=(), sites=None):
        terms = [t for t in self.v.terminals(role_classes, exclude)
                 if sites is None or t[0].key in sites]
        t = self._pick(terms)
        if not t:
            return None
        e, i, rc, net = t
        nn = self.v.fresh_node()
        edits = [{"op": "set_node", "elem": e.name, "term": i, "role": e.roles[i],
                  "old": net, "new": nn}]
        prior = "easy" if rc in ("g", "ds") else "medium"
        return Fault("float_terminal", edits,
                     f"{self.v.role_name(e, i).capitalize()} of {e.name} disconnected from net "
                     f"'{net}' and left floating (unconnected net {nn}).",
                     [e.name], [net], prior, {"role": e.roles[i]})

    # misroute: terminal connected to the wrong existing net
    def misroute(self, target="rail", role_classes=("g", "ds"), exclude=(), sites=None):
        terms = [t for t in self.v.terminals(role_classes, exclude)
                 if sites is None or t[0].key in sites]
        self.rng.shuffle(terms)
        for e, i, rc, net in terms:
            cur = net.lower()
            own = {n.lower() for n in e.nodes}
            if target == "rail":
                cands = [n for n in self.v.rails if n != cur]
            else:
                dist = net_distances(self.v.nets, cur, 2)
                cands = [n for n, d in dist.items() if 1 <= d <= 2 and n not in self.v.rails
                         and n != cur]
                cands = [n for n in cands if n not in own] or cands
            if not cands:
                continue
            new = self._name(self._pick(sorted(cands)))
            prior = "easy" if target == "rail" else "medium"
            return Fault("misroute", [{"op": "set_node", "elem": e.name, "term": i,
                                       "role": e.roles[i], "old": net, "new": new}],
                         f"{self.v.role_name(e, i).capitalize()} of {e.name} moved from net "
                         f"'{net}' to the wrong net '{new}'.",
                         [e.name], [net, new], prior, {"target": target, "role": e.roles[i]})
        return None

    # bridge: unintended short between two nets (every pin on net A is moved onto net B)
    def bridge(self, kind="rail"):
        internal = self.v.internal_nets()
        if kind == "rail":
            pairs = [(a, b) for a in internal for b in self.v.rails]
        else:
            pairs = [(a, b) for i, a in enumerate(internal) for b in internal[i + 1:]
                     if not (a in self.v.ports and b in self.v.ports)]
        # skip pairs already joined directly by a 2-terminal element
        joined = {frozenset(n.lower() for n in e.nodes) for e in self.v.elements
                  if len(e.nodes) == 2}
        pairs = [p for p in pairs if frozenset(p) not in joined]
        pairs = [(a, b) for a, b in pairs if a not in self.v.ports]   # A is merged away: internal
        p = self._pick(sorted(pairs))
        if not p:
            return None
        a, b = self._name(p[0]), self._name(p[1])
        prior = "easy" if kind == "rail" else "medium"
        conns = [(e, i) for e, i in self.v.nets[p[0]] if e in self.v.elements]
        edits = [{"op": "set_node", "elem": e.name, "term": i, "role": e.roles[i],
                  "old": e.nodes[i], "new": b} for e, i in conns]
        pins = ", ".join(f"{e.name}.{e.roles[i]}" for e, i in conns)
        return Fault("bridge", edits,
                     f"Nets '{a}' and '{b}' shorted together: every pin on '{a}' ({pins}) "
                     f"is wired to '{b}'.",
                     sorted({e.name for e, _ in conns}), [a, b], prior, {"kind": kind})

    # swap two pins of one device (D/S swap excluded: electrically symmetric)
    def swap_pins(self, exclude=()):
        opts = []
        excl = {x.lower() for x in exclude}
        for e in self.v.elements:
            if e.key in excl:
                continue
            if e.kind == "mos":
                pairs = [(0, 1), (1, 2)]
            elif e.kind in ("q", "j"):
                pairs = [(0, 1), (1, 2), (0, 2)]
            elif e.kind == "d":
                pairs = [(0, 1)]
            else:
                continue
            opts += [(e, i, j) for i, j in pairs if e.nodes[i].lower() != e.nodes[j].lower()]
        t = self._pick(opts)
        if not t:
            return None
        e, i, j = t
        a, b = e.nodes[i], e.nodes[j]
        return Fault("swap_pins",
                     [{"op": "set_node", "elem": e.name, "term": i, "role": e.roles[i], "old": a, "new": b},
                      {"op": "set_node", "elem": e.name, "term": j, "role": e.roles[j], "old": b, "new": a}],
                     f"{self.v.role_name(e, i).capitalize()} and {self.v.role_name(e, j)} of "
                     f"{e.name} swapped ('{a}' <-> '{b}').",
                     [e.name], [a, b], "easy", {"pins": [e.roles[i], e.roles[j]]})

    # cross-wire: two devices of the same type exchange one connection
    def cross_wire(self, exclude=()):
        terms = self.v.terminals(("g", "ds"), exclude)
        opts = []
        for x in range(len(terms)):
            for y in range(x + 1, len(terms)):
                e1, i1, rc1, n1 = terms[x]
                e2, i2, rc2, n2 = terms[y]
                if e1.key == e2.key or rc1 != rc2 or n1.lower() == n2.lower():
                    continue
                if e1.kind != e2.kind or e1.polarity != e2.polarity:
                    continue
                if e1.roles[i1] != e2.roles[i2]:
                    continue
                opts.append((e1, i1, n1, e2, i2, n2))
        t = self._pick(opts)
        if not t:
            return None
        e1, i1, n1, e2, i2, n2 = t
        return Fault("cross_wire",
                     [{"op": "set_node", "elem": e1.name, "term": i1, "role": e1.roles[i1], "old": n1, "new": n2},
                      {"op": "set_node", "elem": e2.name, "term": i2, "role": e2.roles[i2], "old": n2, "new": n1}],
                     f"{self.v.role_name(e1, i1).capitalize()} connections of {e1.name} and {e2.name} "
                     f"cross-wired ('{n1}' <-> '{n2}').",
                     [e1.name, e2.name], [n1, n2], "medium", {"role": e1.roles[i1]})

    # bulk tied to the wrong net
    def bulk(self, exclude=()):
        terms = list(self.v.terminals(("b",), exclude))
        self.rng.shuffle(terms)
        for e, i, rc, net in terms:
            src = e.nodes[2]
            other = (self.v.ground if e.polarity == "p" else self.v.supply)
            cands = [n for n in [src.lower()] + sorted(other) if n != net.lower()]
            if not cands:
                continue
            new = self._name(self._pick(cands))
            return Fault("bulk_misconnect", [{"op": "set_node", "elem": e.name, "term": i,
                                              "role": "b", "old": net, "new": new}],
                         f"Bulk of {e.name} moved from '{net}' to '{new}'.",
                         [e.name], [net, new], "medium", {"role": "b"})
        return None

    # open a net: some of its terminals split off onto a new, otherwise unconnected net
    def open_net(self, internal=True, nets=None):
        cands = nets if nets is not None else [
            n for n, c in self.v.nets.items()
            if len(c) >= 3 and (not internal or n not in self.v.rails)]
        cands = [n for n in cands if len([c for c in self.v.nets[n]
                                          if c[0] in self.v.elements]) >= 3]
        net = self._pick(sorted(cands))
        if not net:
            return None
        conns = [c for c in self.v.nets[net] if c[0] in self.v.elements]
        k = self.rng.randint(2, len(conns) - 1)
        moved = self.rng.sample(conns, k)
        nn = self.v.fresh_node()
        edits = [{"op": "set_node", "elem": e.name, "term": i, "role": e.roles[i],
                  "old": e.nodes[i], "new": nn} for e, i in moved]
        names = ", ".join(f"{e.name}.{e.roles[i]}" for e, i in moved)
        return Fault("open_net", edits,
                     f"Net '{self._name(net)}' broken: {names} split onto new net {nn}.",
                     [e.name for e, _ in moved], [self._name(net)], "medium")

    # non-local: a fault in the bias network that shifts every stage it feeds
    def bias_fault(self):
        nets = self.v.bias_nets()
        if not nets:
            return None
        net = self._pick(sorted(nets))
        refs = {e.key for e in self.v.diode_ref_devices(net)}
        choice = self.rng.random()
        if choice < 0.4 and refs:
            f = self.misroute("near", ("g", "ds"), sites=refs) or \
                self.float_terminal(("g", "ds"), sites=refs)
        elif choice < 0.7:
            f = self.open_net(nets=[net])
        else:
            gates = {e.key for e, i in self.v.nets[net] if e.kind == "mos" and e.roles[i] == "g"}
            f = self.float_terminal(("g",), sites=gates - refs or gates)
        if f:
            f.prior, f.tags = "hard", {**f.tags, "nonlocal": True, "bias_net": self._name(net)}
        return f


EASY_OPS = [("float_terminal", {"role_classes": ("g",)}),
            ("float_terminal", {"role_classes": ("ds",)}),
            ("misroute", {"target": "rail"}),
            ("bridge", {"kind": "rail"}),
            ("swap_pins", {})]

MEDIUM_OPS = [("misroute", {"target": "near"}),
              ("bulk", {}),
              ("cross_wire", {}),
              ("open_net", {"internal": True}),
              ("bridge", {"kind": "internal"})]

POOLS = {"easy": EASY_OPS, "medium": MEDIUM_OPS}

# Fixed interleaving of the pools. Legacy drew easy, medium, hard in turn and 30 % of its hard
# draws were bias-network faults (the rest were combined faults, now built by the composer), so
# its singles came as easy : medium : bias = 1 : 1 : 0.3. Three easy, three medium and one bias
# draw per cycle keeps that mix.
SCHEDULE = ("easy", "medium", "hard", "easy", "medium", "easy", "medium")

OPERATORS = ("float_terminal", "misroute", "bridge", "swap_pins", "cross_wire",
             "bulk_misconnect", "open_net")


def run_op(ops: Ops, name: str, kwargs: dict):
    return getattr(ops, name)(**kwargs)


def make_view(text: str, scope: str, bias_nets=None) -> CircuitView:
    nl = Netlist(text)
    if scope.lower() not in nl.subckts:
        raise ValueError(f"subcircuit {scope!r} not found in the netlist")
    return CircuitView(nl, scope, bias_nets=bias_nets)


def sample_single(view: CircuitView, pool: str, rr: int, attempt_seed: int) -> Fault | None:
    """One legacy draw: pool ``easy``/``medium`` uses spec ``rr % 5`` of EASY_OPS/MEDIUM_OPS;
    pool ``hard`` is a bias-network fault."""
    rng = random.Random(attempt_seed)
    ops = Ops(view, rng)
    if pool == "hard":
        rng.random()          # legacy bias-vs-combined coin; drawn so legacy attempt seeds replay
        return ops.bias_fault()
    name, kw = POOLS[pool][rr % len(POOLS[pool])]
    return run_op(ops, name, kw)


def _unique(seq) -> list:
    seen, out = set(), []
    for x in seq:
        if x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return out


def to_candidate(f: Fault, top: str, faulted: str, pool: str, attempt_seed: int,
                 bias_nets: frozenset = frozenset(), bias_refs: frozenset = frozenset()) -> Candidate:
    tags = {k: v for k, v in f.tags.items() if k not in ("nonlocal", "bias_net")}
    edits = [dict(e) for e in f.edits]
    args = {**tags}
    if len(edits) == 1:
        args.update(old=edits[0]["old"], new=edits[0]["new"])
    args["edits"] = edits
    # A bias fault is a property of the edit, not of the draw that produced it: a pin moved onto
    # or off a bias net, or any terminal of a bias reference (diode-connected) device. Legacy
    # flagged only bias_fault draws, so the same edit could be labelled either way.
    touched = sorted({str(e.get(k, "")).lower() for e in edits if e.get("op") == "set_node"
                      for k in ("old", "new")} & bias_nets)
    on_ref = any(str(e.get("elem", "")).lower() in bias_refs for e in edits)
    bias = bool(touched) or on_ref
    if bias:
        args["bias_net_name"] = f.tags.get("bias_net") or (touched[0] if touched else "reference device")
    args["attempt_seed"] = attempt_seed
    return Candidate(
        operator=f.op,
        sites=[f"{top}/{s}" for s in _unique(f.sites)],
        faulted_text=faulted,
        description=f.description,
        nets=list(f.nets),
        args=args,
        blocks=[],
        pool=pool,
        bias_net=bias,
        diversity_key=f.op,
    )


class ConnectivityFaults(FaultCategory):
    name = "connectivity"
    token = "conn"
    strategy = "sequential"

    def __init__(self, max_misses: int = 200):
        # stop after this many consecutive attempts that yield nothing (no applicable site)
        self.max_misses = max_misses

    def candidates(self, circuit: "Circuit", rng: random.Random) -> Iterator[Candidate]:
        """Infinite stream of single faults in the legacy draw order (see module docstring).
        Duplicates are left to the driver; a draw identical to the golden is skipped."""
        golden, top = circuit.golden, circuit.top
        view = make_view(golden, top, circuit.bias_nets)
        bias_set = frozenset(n.lower() for n in view.bias_nets())
        bias_refs = frozenset(e.name.lower() for n in view.bias_nets() for e in view.diode_ref_devices(n))
        rr = {p: 0 for p in SCHEDULE}
        k = misses = 0
        while misses < self.max_misses:
            pool = SCHEDULE[k % len(SCHEDULE)]
            k += 1
            rr[pool] += 1
            aseed = rng.randrange(2 ** 31)
            f = sample_single(view, pool, rr[pool], aseed)
            if f is None:
                misses += 1
                continue
            faulted = apply_fault(golden, top, f.edits)
            if faulted == golden:
                misses += 1
                continue
            assert normalize(faulted) == faulted, f"{circuit.name}: fault output not normalised"
            misses = 0
            yield to_candidate(f, top, faulted, pool, aseed, bias_set, bias_refs)
