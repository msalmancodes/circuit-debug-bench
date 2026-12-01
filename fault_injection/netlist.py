"""Minimal SPICE netlist model for structural fault injection.

Only what the injector needs: every element line is parsed into (subckt scope,
name, nodes, master/value, params) while the original text of every line is
kept, so untouched lines are reproduced byte-for-byte and every edit is a
clean, reversible line-level patch.
"""

from __future__ import annotations

import difflib
import hashlib
from dataclasses import dataclass, field


@dataclass
class Element:
    line_no: int              # index into Netlist.lines
    scope: str                # enclosing .subckt name (lower case)
    name: str                 # instance name as written, e.g. XR4
    kind: str                 # first letter, upper case: X, R, C, ...
    nodes: list[str]
    master: str | None        # subckt/model for X elements
    value: str | None         # value token for R/C
    params: list[tuple[str, str]] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.scope}/{self.name}"

    def render(self) -> str:
        tokens = [self.name, *self.nodes]
        if self.kind == "X":
            tokens.append(self.master)
        elif self.value is not None:
            tokens.append(self.value)
        tokens += [f"{k}={v}" for k, v in self.params]
        return " ".join(tokens)

    def body(self) -> tuple:
        """Everything that defines *what* the device is, but not where it connects."""
        return (self.kind, self.master, self.value, tuple(self.params))

    def param(self, key: str) -> str | None:
        for k, v in self.params:
            if k.lower() == key.lower():
                return v
        return None


@dataclass
class Subckt:
    name: str
    pins: list[str]
    start: int
    end: int


class Netlist:
    def __init__(self, text: str):
        self.text = text
        self.lines = text.splitlines()
        self.elements: list[Element] = []
        self.subckts: dict[str, Subckt] = {}
        scope = None
        start = 0
        pins: list[str] = []
        for i, raw in enumerate(self.lines):
            line = raw.split("$", 1)[0].strip()
            if not line or line.startswith("*"):
                continue
            if line.startswith("+"):
                raise ValueError(f"line {i + 1}: continuation lines are not supported")
            tokens = line.split()
            head = tokens[0].lower()
            if head == ".subckt":
                scope, start, pins = tokens[1].lower(), i, [t.lower() for t in tokens[2:]]
                continue
            if head == ".ends":
                self.subckts[scope] = Subckt(scope, pins, start, i)
                scope = None
                continue
            if head.startswith("."):
                continue
            kind = tokens[0][0].upper()
            plain = [t for t in tokens[1:] if "=" not in t]
            params = [tuple(t.split("=", 1)) for t in tokens[1:] if "=" in t]
            if kind == "X":
                el = Element(i, scope, tokens[0], kind, plain[:-1], plain[-1], None, params)
            else:
                el = Element(i, scope, tokens[0], kind, plain[:2], None,
                             plain[2] if len(plain) > 2 else None, params)
            self.elements.append(el)

    def find(self, key: str) -> Element:
        scope, name = key.split("/")
        for el in self.elements:
            if el.scope == scope and el.name == name:
                return el
        raise KeyError(key)

    def in_scope(self, scope: str) -> list[Element]:
        return [el for el in self.elements if el.scope == scope]

    def instances_of(self, master: str) -> list[Element]:
        return [el for el in self.elements if el.kind == "X" and el.master.lower() == master.lower()]


@dataclass
class Edit:
    """One line-level change. Several edits compose if they touch different lines."""
    action: str          # "replace" | "delete" | "insert_after"
    line_no: int
    new_text: str | None = None


def apply_edits(lines: list[str], edits: list[Edit]) -> list[str]:
    touched = [e.line_no for e in edits]
    if len(touched) != len(set(touched)):
        raise ValueError("edits touch the same line")
    out = list(lines)
    for e in sorted(edits, key=lambda e: e.line_no, reverse=True):
        if e.action == "replace":
            out[e.line_no] = e.new_text
        elif e.action == "delete":
            del out[e.line_no]
        elif e.action == "insert_after":
            out.insert(e.line_no + 1, e.new_text)
        else:
            raise ValueError(e.action)
    return out


def unified_patch(before: str, after: str, path: str = "circuit.spi") -> str:
    return "".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}", n=3))


def apply_unified_patch(text: str, patch: str) -> str:
    """Apply a single-file unified diff produced by unified_patch (strict, context-checked)."""
    src = text.splitlines(keepends=True)
    out: list[str] = []
    pos = 0
    lines = patch.splitlines(keepends=True)
    i = 0
    while i < len(lines) and not lines[i].startswith("@@"):
        i += 1
    while i < len(lines):
        header = lines[i]
        old = header.split()[1]          # -start,count
        start = int(old[1:].split(",")[0])
        start_idx = start - 1 if "," not in old or not old.endswith(",0") else start
        out.extend(src[pos:start_idx])
        pos = start_idx
        i += 1
        while i < len(lines) and not lines[i].startswith("@@"):
            tag, body = lines[i][0], lines[i][1:]
            if tag == " ":
                if src[pos] != body:
                    raise ValueError(f"context mismatch at source line {pos + 1}")
                out.append(src[pos]); pos += 1
            elif tag == "-":
                if src[pos] != body:
                    raise ValueError(f"removal mismatch at source line {pos + 1}")
                pos += 1
            elif tag == "+":
                out.append(body)
            elif tag == "\\":
                pass
            i += 1
    out.extend(src[pos:])
    return "".join(out)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]
