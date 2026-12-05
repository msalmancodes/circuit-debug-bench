"""Hard instances from accepted single faults (shared by every category).

Composition works on *line operations* relative to the normalised golden
(``cdb.netlist.common.line_ops``), never by merging whole texts:

  * every constituent's edit set is computed against ``circuit.golden``;
  * constituents whose touched golden lines overlap are rejected (``ComposeError``);
  * two constituents may introduce the same fresh identifier (both add a net ``n9``, or both
    duplicate a device as ``XM12``); the later one is renamed with ``fresh_name`` -- only names in
    instance-name or node positions are renamed, a shared new model or parameter name is left as is;
  * the merged edit set is applied with ``apply_line_ops``; the result must be normalised.

``hard_combos`` proposes constituent tuples for one hard instance (seeded, deterministic): disjoint
sites, different functional blocks when both are known, one medium-tier constituent first when
one exists, sites of earlier hard instances excluded, spares (singles that are not easy/medium
instances) preferred.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass
from typing import Iterator, Sequence

from cdb.netlist.common import (apply_line_ops, fresh_name, identifiers, is_normalized, line_ops,
                                new_identifiers, rename_identifiers, rename_text, token_pattern,
                                touched_lines)


class ComposeError(ValueError):
    pass


@dataclass
class Composite:
    text: str
    fault_ops: list[list[dict]]        # per constituent, golden coordinates, after renaming
    renames: list[dict[str, str]]      # per constituent: original spelling -> fresh name


# --------------------------------------------------------------------------- token roles
_NODE_COUNT = {"m": 4, "q": 3, "d": 2, "r": 2, "c": 2, "l": 2, "v": 2, "i": 2, "b": 2,
               "e": 4, "g": 4, "s": 4, "j": 3, "z": 3}
_REF_AFTER_NODES = {"f": 2, "h": 2, "w": 2}     # current-controlled sources: nodes + V-source name


def token_roles(lines: Sequence[str]) -> tuple[set[str], set[str]]:
    """(renameable, fixed) lower-case identifier sets for netlist ``lines``.

    Renameable: element instance names, node names and instance references. Fixed: every other
    identifier (subckt/model masters, parameter names, dot-card keywords)."""
    ren: set[str] = set()
    fixed: set[str] = set()
    for line in lines:
        tok = line.split()
        if not tok:
            continue
        head = tok[0]
        low = head.lower()
        if low == ".subckt" and len(tok) > 1:
            fixed.add(tok[1].lower())
            for t in tok[2:]:
                if "=" in t:
                    fixed.update(identifiers(t))
                else:
                    ren.add(t.lower())
            continue
        if head.startswith((".", "+", "*")):
            fixed.update(identifiers(line))
            continue
        ren.add(low)
        positional = [t for t in tok[1:] if "=" not in t]
        for t in tok[1:]:
            if "=" in t:
                fixed.update(identifiers(t.split("=", 1)[0]))
                fixed.update(identifiers(t.split("=", 1)[1]))
        letter = low[0]
        if letter == "x":
            nodes, refs, rest = positional[:-1], [], positional[-1:]
        elif letter == "k":
            nodes, refs, rest = [], positional[:2], positional[2:]
        elif letter in _REF_AFTER_NODES:
            k = _REF_AFTER_NODES[letter]
            nodes, refs, rest = positional[:k], positional[k:k + 1], positional[k + 1:]
        else:
            k = _NODE_COUNT.get(letter, 2)
            nodes, refs, rest = positional[:k], [], positional[k:]
        for t in nodes + refs:
            ren.add(t.lower())
        for t in rest:
            fixed.update(identifiers(t))
    return ren, fixed


def _spelling(lines: Sequence[str], name: str) -> str:
    pat = token_pattern([name])
    for line in lines:
        m = pat.search(line)
        if m:
            return m.group(1)
    return name


# --------------------------------------------------------------------------- compose
def compose(golden: str, texts: Sequence[str]) -> Composite:
    """Merge the faults ``texts`` (each a full faulted netlist of ``golden``) into one netlist."""
    if len(texts) < 2:
        raise ComposeError("a composite needs at least two constituents")
    taken = set(identifiers(golden))
    news = [new_identifiers(golden, t) for t in texts]
    for n in news:
        taken |= n
    claimed: set[int] = set()
    introduced: set[str] = set()
    all_ops: list[list[dict]] = []
    renames: list[dict[str, str]] = []
    for text, new in zip(texts, news):
        ops = line_ops(golden, text)
        if not ops:
            raise ComposeError("a constituent equals the golden")
        tl = touched_lines(ops)
        if tl & claimed:
            raise ComposeError("constituents touch overlapping golden lines")
        claimed |= tl
        lines = [l for op in ops for l in op["lines"]]
        mapping: dict[str, str] = {}
        collide = new & introduced
        if collide:
            ren, fixed = token_roles(lines)
            for name in sorted(collide):
                if name in ren and name in fixed:
                    raise ComposeError(f"identifier {name!r} collides in an ambiguous position")
                if name in ren:
                    orig = _spelling(lines, name)
                    prefix = re.sub(r"\d+$", "", orig) or orig
                    fresh = fresh_name(prefix, taken)
                    taken.add(fresh.lower())
                    mapping[orig] = fresh
                # else: the same new model / parameter name in both faults is harmless
            if mapping:
                ops = [{**op, "lines": rename_identifiers(op["lines"], mapping)} for op in ops]
        renamed_from = {k.lower() for k in mapping}
        introduced |= {n for n in new if n not in renamed_from} | {v.lower() for v in mapping.values()}
        all_ops.append(ops)
        renames.append(mapping)
    try:
        text = apply_line_ops(golden, [op for ops in all_ops for op in ops])
    except ValueError as exc:
        raise ComposeError(str(exc)) from None
    if not is_normalized(text):
        raise ComposeError("composite netlist is not normalised")
    return Composite(text=text, fault_ops=all_ops, renames=renames)


def rename_value(obj, mapping: dict[str, str]):
    """Apply ``mapping`` (whole identifier tokens, case-insensitive) to every string inside
    ``obj``, recursing through dicts (values only, keys are field names), lists and tuples."""
    if not mapping:
        return obj
    if isinstance(obj, str):
        return rename_text(obj, mapping)
    if isinstance(obj, dict):
        return {k: rename_value(v, mapping) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(rename_value(v, mapping) for v in obj)
    return obj


def rename_site(site: str, mapping: dict[str, str]) -> str:
    """``"<scope>/<instance>"``: only the instance part can be a renamed (new) identifier."""
    scope, sep, inst = site.rpartition("/")
    return f"{scope}{sep}{rename_text(inst, mapping)}"


def rename_in_record(record: dict, mapping: dict[str, str]) -> dict:
    """Apply a constituent's renaming to its fault record: sites (instance part), nets, the
    description and ``args`` recursively (e.g. connectivity ``args["edits"][i]["new"]``,
    structural ``args["copy"]``). Category, operator, blocks, pool and keys are left alone."""
    if not mapping:
        return record
    out = dict(record)
    out["sites"] = [rename_site(s, mapping) for s in record.get("sites", [])]
    out["nets"] = rename_value(list(record.get("nets", [])), mapping)
    out["description"] = rename_text(record.get("description", ""), mapping)
    out["args"] = rename_value(dict(record.get("args") or {}), mapping)
    out["renamed"] = dict(mapping)
    return out


# --------------------------------------------------------------------------- constituent choice
def top_blocks(single) -> set[str]:
    return {b.split(".")[0] for b in (single.cand.blocks or []) if b}


def devices(single) -> set[str]:
    """Golden devices a single touches (``Candidate.golden_sites``: its sites minus devices the
    fault inserts itself, e.g. a duplicate's copy, whose fresh name another fault may reuse)."""
    cand = single.cand
    return set(getattr(cand, "golden_sites", cand.sites))


def compatible(a, b, strict: bool = True) -> bool:
    """Different devices, and (``strict``) different functional blocks when both are known."""
    if devices(a) & devices(b):
        return False
    if not strict:
        return True
    ba, bb = top_blocks(a), top_blocks(b)
    return not (ba and bb and (ba & bb))


def is_medium(s) -> bool:
    return s.tier == "medium" or (s.tier is None and s.rule_tier == "medium")


def reserve_mediums(spares: Sequence, rng: random.Random) -> list:
    """Greedy site-disjoint medium spares (one per future hard instance), seeded order."""
    taken: set[str] = set()
    out = []
    for s in spares:
        if is_medium(s) and not (devices(s) & taken):
            taken.update(devices(s))
            out.append(s)
    rng.shuffle(out)
    return out


def hard_combos(singles: Sequence, shape: int, rng: random.Random, *, first=None,
                exclude: set | None = None, hard_sites: set[str] | None = None,
                max_tries: int = 300) -> Iterator[tuple[tuple, bool]]:
    """Yield ``(constituents, strict)`` for one hard instance: distinct tuples of ``shape`` singles
    (first element: a medium single when one is available). ``exclude`` holds singles reserved for
    later hard instances. Combos whose constituents sit in different blocks (``strict``) come
    first; only when those run out are same-block combos (still on different devices) proposed."""
    exclude = exclude or set()
    hard_sites = hard_sites or set()
    pool = [s for s in singles if s not in exclude and not (devices(s) & hard_sites)]
    if len(pool) < shape:
        return
    tried: set[frozenset] = set()
    for strict in (True, False):
        for combo in _combos(pool, shape, rng, first, strict, tried, max_tries):
            yield combo, strict


def _combos(pool, shape, rng, first, strict, tried, max_tries):
    """Stages: the reserved medium first -> any medium first -> any single first."""
    spares = [s for s in pool if s.tier is None]
    fixed_first = first if first is not None and first in pool else None
    widen = False
    misses = 0
    for _ in range(max_tries):
        if misses > 25:
            if fixed_first is not None:
                fixed_first = None
            elif not widen:
                widen = True
            else:
                return
            misses = 0
        if fixed_first is not None:
            f = fixed_first
        elif widen:
            f = rng.choice(pool)
        else:
            meds = [s for s in spares if is_medium(s)] or [s for s in pool if is_medium(s)]
            f = rng.choice(meds or spares or pool)
        others = [s for s in spares if s is not f and compatible(s, f, strict)]
        if len(others) < shape - 1:
            others = [s for s in pool if s is not f and compatible(s, f, strict)]
        if len(others) < shape - 1:
            if not any(sum(compatible(s, g, strict) for s in pool if s is not g) >= shape - 1
                       for g in pool):
                return                      # no single has enough partners in this mode
            misses += 1
            continue
        rest = rng.sample(others, shape - 1)
        if any(not compatible(a, b, strict) for a, b in itertools.combinations(rest, 2)):
            misses += 1
            continue
        combo = (f, *rest)
        key = frozenset(id(s) for s in combo)
        if key in tried:
            misses += 1
            continue
        misses = 0
        tried.add(key)
        yield combo
