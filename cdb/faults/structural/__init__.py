"""Component / structural fault category (port of legacy fault_injection/inject_structural.py).

``StructuralFaults.candidates`` yields *single* faults only; hard (2-3 fault) instances are built
by the shared composer from accepted singles.

Draw order (mirrors the legacy single-fault draw):
  * every edit of the per-circuit config belongs to a legacy pool: "easy", "medium" or "low";
  * ``draw_order`` shuffles each pool with the seeded RNG and rotates across operators, so no
    operator dominates a stream (legacy ``draw_order``, unchanged);
  * legacy consumed two streams: ``easy`` = draw_order(easy pool) and
    ``medium`` = draw_order(medium pool) followed by draw_order(low pool) (the low-yield pool is
    only reached once the medium pool is spent);
  * legacy drew one candidate from each stream per round (easy first, then medium). Once its
    easy tier was full it drew the easy stream only every other round, and after both tiers were
    full it topped up spares from the medium stream. Those switches depend on simulation
    outcomes, which a category cannot see, so ``candidates`` uses the outcome-independent part
    of that schedule: strict alternation easy, medium, easy, medium, ... and, once one stream is
    exhausted, the rest of the other. This is exactly the legacy order up to the moment the easy
    tier fills. ``streams`` exposes the two legacy streams separately (same RNG consumption) for
    a driver that wants to re-apply the outcome-dependent rate rule.

RNG: all shuffles happen when iteration starts, in the legacy order (easy pool, medium pool, low
pool), so with ``rng = random.Random(f"{circuit}:{seed}")`` each stream is identical to the
legacy stream for that seed (legacy shuffled the same lists lazily, in the same order).
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Iterator

from cdb.faults.base import Candidate, FaultCategory
from cdb.faults.structural import operators
from cdb.faults.structural.circuits_config import CONFIGS, CircuitConfig, config_for
from cdb.faults.structural.operators import Fault, legacy_fault_id, original_sites

if TYPE_CHECKING:  # pragma: no cover
    from cdb.circuit import Circuit

__all__ = ["StructuralFaults", "draw_order", "legacy_fid", "POOLS", "CONFIGS", "config_for",
           "operators"]

POOLS = ("easy", "medium", "low")
STREAMS = {"easy": ("easy",), "medium": ("medium", "low")}


def draw_order(pool: list[tuple[str, object]], rng: random.Random) -> list[tuple[str, object]]:
    """Seeded order that rotates across operator types so no operator dominates a tier.

    ``pool`` is ``[(operator, item), ...]``. Same RNG calls and result as the legacy generator
    of the same name, computed eagerly."""
    by_op: dict[str, list] = {}
    for op, item in pool:
        by_op.setdefault(op, []).append(item)
    for lst in by_op.values():
        rng.shuffle(lst)
    order = sorted(by_op)
    rng.shuffle(order)
    out = []
    while any(by_op.values()):
        for op in order:
            if by_op[op]:
                out.append((op, by_op[op].pop()))
    return out


def legacy_fid(c: Candidate) -> str:
    """The legacy fault id of a candidate (``generation_log.jsonl`` ``fid``); a duplicate's copy
    site is not part of it."""
    return legacy_fault_id(c.operator, c.sites, c.args)


class StructuralFaults(FaultCategory):
    name = "structural"
    token = "struct"
    strategy = "sequential"

    def __init__(self, **options):
        if options:  # get_category(name, **options): structural has no settings
            raise SystemExit(f"structural: unknown options {sorted(options)}")

    def supports(self, circuit: "Circuit") -> bool:
        return super().supports(circuit) and circuit.name in CONFIGS

    # ------------------------------------------------------------------ pools / streams
    @staticmethod
    def pools(cfg: CircuitConfig) -> dict[str, list[tuple[str, Fault]]]:
        """Legacy pools: ``{pool: [(operator, fault), ...]}`` in config order. Edits whose operator
        refuses them (``ValueError``: no-op swap, pin-count mismatch, ...) are dropped, as legacy
        did when it built the pools."""
        pools: dict[str, list[tuple[str, Fault]]] = {p: [] for p in POOLS}
        for pool, thunk in cfg.candidates():
            try:
                fault = thunk()
            except ValueError:
                continue
            pools[pool].append((fault.op, fault))
        return pools

    def streams(self, circuit: "Circuit", rng: random.Random) -> dict[str, Iterator[Candidate]]:
        """The two legacy draw streams, ``{"easy": ..., "medium": ...}``. Consumes the RNG now
        (easy pool, then medium pool, then low pool); the candidates are built lazily."""
        cfg = config_for(circuit)
        pools = self.pools(cfg)
        ordered = {p: [(p, f) for _, f in draw_order(pools[p], rng)] for p in POOLS}
        return {s: (self._candidate(cfg, p, f) for src in srcs for p, f in ordered[src])
                for s, srcs in STREAMS.items()}

    def candidates(self, circuit: "Circuit", rng: random.Random) -> Iterator[Candidate]:
        streams = self.streams(circuit, rng)
        live = list(STREAMS)                 # legacy per-round order: easy, then medium
        seen: set[str] = set()
        while live:
            for s in list(live):
                c = next(streams[s], None)
                if c is None:
                    live.remove(s)
                    continue
                fid = legacy_fid(c)
                if fid in seen:              # legacy skipped repeated fault ids silently
                    continue
                seen.add(fid)
                yield c

    # ------------------------------------------------------------------ helpers
    def _candidate(self, cfg: CircuitConfig, pool: str, f: Fault) -> Candidate:
        # One block per site; a duplicate's copy (not in the golden) is in its original's block.
        orig = original_sites(f.sites, f.args)
        blocks = [cfg.block(k if k in orig else orig[0]) for k in f.sites]
        return Candidate(
            operator=f.op,
            sites=list(f.sites),
            faulted_text=f.apply(cfg.net),
            description=f.description,
            category=self.name,
            nets=[],
            args=dict(f.args),
            blocks=blocks,
            new_sites=[k for k in f.sites if k not in orig],
            pool=pool,
            bias_net=False,
            shared_subckt=any(cfg.non_local(k) for k in f.sites),
            diversity_key=f.op,
        )
