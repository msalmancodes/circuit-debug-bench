"""Lossless SPICE netlist model (parse, rewire, render), used by the connectivity category.

Ported from legacy ``connectivity/pipeline/netlist.py``. A netlist is parsed into records;
terminals can be re-wired and elements added or removed, and the result is rendered back.
Untouched lines are reproduced byte for byte, and a re-wired line keeps its own spacing
(only the node tokens are substituted), so a fault applied to the normalised golden
(``cdb.netlist.common.normalize``) yields normalised text, and applying the inverse edit
gives back the golden exactly.

Comment stripping is not done here: callers parse ``Circuit.golden``, which is already
normalised.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

FET_HINT = re.compile(r"(nfet|pfet|nmos|pmos|nch|pch)", re.I)
PFET_HINT = re.compile(r"(pfet|pmos|pch)", re.I)
XPASSIVE_HINT = re.compile(r"(cap|res|ind)", re.I)

# number of nodes of primitive elements (by first letter)
NODE_COUNT = {"r": 2, "c": 2, "l": 2, "v": 2, "i": 2, "d": 2, "m": 4, "q": 3,
              "j": 3, "e": 4, "g": 4, "f": 2, "h": 2, "b": 2}

ROLES = {"mos": ["d", "g", "s", "b"], "q": ["c", "b", "e"], "j": ["d", "g", "s"],
         "d": ["a", "k"]}

# role class: g = control terminal, ds = current-carrying, b = bulk
ROLE_CLASS = {("mos", "d"): "ds", ("mos", "s"): "ds", ("mos", "g"): "g", ("mos", "b"): "b",
              ("q", "c"): "ds", ("q", "e"): "ds", ("q", "b"): "g",
              ("j", "d"): "ds", ("j", "s"): "ds", ("j", "g"): "g"}

SOURCE_KINDS = {"v", "i", "e", "f", "g", "h", "b"}
PASSIVE_KINDS = {"r", "c", "l"}


def _strip_inline_comment(s: str) -> str:
    return re.split(r"\s\$|;", s, maxsplit=1)[0]


@dataclass
class Element:
    name: str
    nodes: list
    rest: list
    scope: str | None
    kind: str            # mos, r, c, l, d, q, j, x, v, i, ...
    model: str = ""
    orig_nodes: list = field(default_factory=list)
    orig_rest: list = field(default_factory=list)
    added: bool = False

    @property
    def key(self) -> str:
        return self.name.lower()

    @property
    def is_x_passive(self) -> bool:
        return self.kind == "x" and bool(XPASSIVE_HINT.search(self.model or ""))

    @property
    def roles(self) -> list[str]:
        if self.is_x_passive:
            return ["p", "n"] + ["b"] * (len(self.nodes) - 2)
        r = ROLES.get(self.kind)
        if r and len(r) == len(self.nodes):
            return r
        return [f"t{i}" for i in range(len(self.nodes))] if self.kind not in PASSIVE_KINDS \
            else ["p", "n"]

    def role_class(self, idx: int) -> str:
        role = self.roles[idx]
        if self.kind in PASSIVE_KINDS or self.kind == "d":
            return "ds"
        if self.is_x_passive:
            return "ds" if idx < 2 else "b"
        if self.kind == "x":
            return "ds"          # pin of a hierarchical sub-block
        return ROLE_CLASS.get((self.kind, role), "other")

    @property
    def polarity(self) -> str | None:
        if self.kind != "mos":
            return None
        return "p" if PFET_HINT.search(self.model or "") else "n"

    @property
    def dirty(self) -> bool:
        return self.added or self.nodes != self.orig_nodes or self.rest != self.orig_rest

    def line(self) -> str:
        return " ".join([self.name] + self.nodes + self.rest)


def parse_element(text: str, scope: str | None) -> Element | None:
    s = re.sub(r"\s*=\s*", "=", _strip_inline_comment(text).strip())
    toks = s.split()
    if not toks:
        return None
    name, letter = toks[0], toks[0][0].lower()
    if letter == "x":
        k = len(toks)
        for i, t in enumerate(toks[1:], 1):
            if "=" in t or t.lower() == "params:":
                k = i
                break
        if k < 2:
            return None
        model = toks[k - 1]
        nodes, rest = toks[1:k - 1], toks[k - 1:]
        kind = "mos" if (FET_HINT.search(model) and len(nodes) == 4) else "x"
    elif letter in NODE_COUNT:
        n = NODE_COUNT[letter]
        if len(toks) < 1 + n:
            return None
        nodes, rest = toks[1:1 + n], toks[1 + n:]
        model = rest[0] if rest else ""
        kind = "mos" if letter == "m" else letter
    else:
        return None
    return Element(name, list(nodes), list(rest), scope, kind, model,
                   orig_nodes=list(nodes), orig_rest=list(rest))


@dataclass
class Record:
    raw: list            # physical lines
    kind: str            # title, comment, blank, dot, control, elem, other
    scope: str | None = None
    elem: Element | None = None
    removed: bool = False


class Netlist:
    def __init__(self, text: str, is_top: bool = False):
        self.text = text
        self.trailing_newline = text.endswith("\n")
        self.records: list[Record] = []
        self.subckts: dict[str, dict] = {}
        self._parse(text, is_top)

    # ------------------------------------------------------------------ parse
    def _parse(self, text: str, is_top: bool) -> None:
        groups: list[list[str]] = []
        for line in text.splitlines():
            if line.lstrip().startswith("+") and groups and \
                    not groups[-1][0].lstrip().startswith("*"):
                groups[-1].append(line)
            else:
                groups.append([line])
        scope, in_control = None, False
        for gi, g in enumerate(groups):
            logical = " ".join([g[0]] + [l.lstrip()[1:] for l in g[1:]])
            s = logical.strip()
            low = s.lower()
            if gi == 0 and is_top:
                self.records.append(Record(g, "title"))
                continue
            if in_control:
                self.records.append(Record(g, "control", scope))
                if low.startswith(".endc"):
                    in_control = False
                continue
            if low.startswith(".control"):
                in_control = True
                self.records.append(Record(g, "control", scope))
            elif not s:
                self.records.append(Record(g, "blank", scope))
            elif s.startswith("*"):
                self.records.append(Record(g, "comment", scope))
            elif s.startswith("."):
                toks = _strip_inline_comment(s).split()
                head = toks[0].lower()
                if head == ".subckt" and len(toks) > 1:
                    ports = []
                    for t in toks[2:]:
                        if "=" in t or t.lower() == "params:":
                            break
                        ports.append(t)
                    scope = toks[1]
                    self.subckts[scope.lower()] = {"name": toks[1], "ports": ports}
                    self.records.append(Record(g, "dot", scope))
                elif head == ".ends":
                    self.records.append(Record(g, "dot", scope))
                    scope = None
                else:
                    self.records.append(Record(g, "dot", scope))
            else:
                el = parse_element(logical, scope)
                if el is None:
                    self.records.append(Record(g, "other", scope))
                else:
                    self.records.append(Record(g, "elem", scope, el))

    # ------------------------------------------------------------------ query
    @staticmethod
    def _same(a, b) -> bool:
        return (a or "").lower() == (b or "").lower() if (a or b) else True

    def elements(self, scope: str | None = None) -> list[Element]:
        return [r.elem for r in self.records
                if r.kind == "elem" and not r.removed and self._same(r.scope, scope)]

    def find(self, scope: str | None, name: str) -> Element:
        for e in self.elements(scope):
            if e.key == name.lower():
                return e
        raise KeyError(f"element {name} not found in scope {scope}")

    def ports(self, scope: str | None) -> list[str]:
        if scope is None:
            return []
        return list(self.subckts.get(scope.lower(), {}).get("ports", []))

    def nets(self, scope: str | None = None, elements=None) -> dict:
        """net (lower-case) -> list of (element, terminal index)."""
        out: dict = {}
        for e in elements if elements is not None else self.elements(scope):
            for i, n in enumerate(e.nodes):
                out.setdefault(n.lower(), []).append((e, i))
        return out

    def all_node_names(self) -> set[str]:
        names = set()
        for r in self.records:
            if r.kind == "elem" and not r.removed:
                names.update(n.lower() for n in r.elem.nodes)
        for sc in self.subckts.values():
            names.update(p.lower() for p in sc["ports"])
        return names

    # ------------------------------------------------------------------ edit
    def add_element(self, scope: str | None, el: Element) -> None:
        el.added = True
        rec = Record([el.line()], "elem", scope, el)
        idx = None
        if scope is not None:
            inside = False
            for i, r in enumerate(self.records):
                if r.kind == "dot":
                    head = r.raw[0].strip().split()[0].lower()
                    if head == ".subckt" and self._same(r.scope, scope):
                        inside = True
                    elif head == ".ends" and inside:
                        idx = i
                        break
        else:
            for i, r in enumerate(self.records):
                if r.kind == "dot" and r.raw[0].strip().lower() == ".end":
                    idx = i
                    break
        if idx is None:
            self.records.append(rec)
        else:
            self.records.insert(idx, rec)

    def remove_element(self, scope: str | None, name: str) -> None:
        for i, r in enumerate(self.records):
            if r.kind == "elem" and not r.removed and self._same(r.scope, scope) \
                    and r.elem.key == name.lower():
                if r.elem.added:
                    del self.records[i]
                else:
                    r.removed = True
                return
        raise KeyError(name)

    # ------------------------------------------------------------------ render
    @staticmethod
    def _render_dirty(r: Record) -> list[str]:
        """Substitute node tokens in place so spacing, comments and continuations survive."""
        el = r.elem
        if el.added or el.rest != el.orig_rest:
            return [el.line()]
        first = r.raw[0]
        code = re.split(r"\s\$|;", first, maxsplit=1)[0]
        spans = [m.span() for m in re.finditer(r"\S+", code)]
        n = len(el.nodes)
        if len(spans) < 1 + n:
            return [el.line()]
        out, last = [], 0
        for k in range(n):
            a, b = spans[1 + k]
            if first[a:b].lower() != el.orig_nodes[k].lower():
                return [el.line()]
            out.append(first[last:a])
            out.append(el.nodes[k])
            last = b
        out.append(first[last:])
        return ["".join(out)] + r.raw[1:]

    def render(self) -> str:
        lines = []
        for r in self.records:
            if r.removed:
                continue
            if r.kind == "elem" and r.elem.dirty:
                lines.extend(self._render_dirty(r))
            else:
                lines.extend(r.raw)
        out = "\n".join(lines)
        return out + "\n" if self.trailing_newline else out


# ---------------------------------------------------------------------- graph
def net_distances(nets: dict, start: str, max_depth: int = 3) -> dict:
    """BFS over net -> element -> net. Returns {net: distance}."""
    start = start.lower()
    dist = {start: 0}
    frontier = [start]
    elem_nets: dict = {}
    for net, conns in nets.items():
        for e, _ in conns:
            elem_nets.setdefault(e.key, set()).add(net)
    for d in range(1, max_depth + 1):
        nxt = []
        for net in frontier:
            for e, _ in nets.get(net, []):
                for n2 in elem_nets[e.key]:
                    if n2 not in dist:
                        dist[n2] = d
                        nxt.append(n2)
        frontier = nxt
    return dist
