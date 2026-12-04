"""The dataset recipe: ``config/dataset.yaml`` plus the partial-build filters.

``load_config(path)`` returns a :class:`Config`; ``Config.select(categories, circuits)`` expands the
``jobs`` list into one :class:`Job` per ``(category, circuit)`` pair, keeping config order.

Filters come from the command line or, when it gives none, from the environment
(``CATEGORIES=parameter,structural``, ``CIRCUITS=dac``; comma or space separated), which is how
``make dataset CATEGORIES=... CIRCUITS=...`` reaches the build.

Job keys the engine understands (everything else is passed to the category as an option, see
``cdb.faults.get_category(name, **options)``):

  category        fault category name
  circuits        list of circuit names
  max_attempts    sequential strategy: candidates drawn at most (default 1000)
  hard_spares     sequential strategy: validated spare singles to collect for composition (default 8)
  stall_attempts  sequential strategy: stop early after this many simulated candidates without
                  progress, when the rank fallback can fill the tiers (default 60; 0 disables)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

from cdb.paths import CONFIG_PATH

TIERS = ("easy", "medium", "hard")

DIFFICULTY_DEFAULTS: dict[str, Any] = {
    "easy_severity": 5.0,
    "rank_fallback": True,
    "shared_subckt_is_hard": False,
    "hard_shapes": [2, 2, 2, 2, 3],
    "max_bias_net_hard": 2,
    "max_per_diversity_key": 3,
}
ENGINE_JOB_KEYS = ("category", "circuits", "max_attempts", "hard_spares", "stall_attempts")
DEFAULT_MAX_ATTEMPTS = 1000
DEFAULT_HARD_SPARES = 8
DEFAULT_STALL_ATTEMPTS = 60


@dataclass(frozen=True)
class Job:
    category: str
    circuit: str
    max_attempts: int | None = None
    hard_spares: int | None = None
    stall_attempts: int | None = None
    options: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def key(self) -> tuple[str, str]:
        return (self.circuit, self.category)


@dataclass
class Config:
    path: Path
    raw: dict
    seed: int
    per_tier: dict[str, int]
    difficulty: dict[str, Any]
    acceptance: dict[str, Any]
    toolchain: dict[str, Any]
    splits: dict[str, list[str]]
    job_specs: list[dict]

    # ------------------------------------------------------------------ jobs
    def jobs(self) -> list[Job]:
        out: list[Job] = []
        seen: set[tuple[str, str]] = set()
        for spec in self.job_specs:
            cat = spec["category"]
            options = {k: v for k, v in spec.items() if k not in ENGINE_JOB_KEYS}
            for circ in spec.get("circuits") or []:
                if (circ, cat) in seen:
                    raise SystemExit(f"{self.path}: job ({cat}, {circ}) listed twice")
                seen.add((circ, cat))
                out.append(Job(category=cat, circuit=circ,
                               max_attempts=spec.get("max_attempts"),
                               hard_spares=spec.get("hard_spares"),
                               stall_attempts=spec.get("stall_attempts"),
                               options=dict(options)))
        return out

    def select(self, categories: Iterable[str] | None = None,
               circuits: Iterable[str] | None = None) -> list[Job]:
        cats = set(categories) if categories else None
        circs = set(circuits) if circuits else None
        jobs = self.jobs()
        if cats:
            unknown = cats - {j.category for j in jobs}
            if unknown:
                raise SystemExit(f"no job for categories {sorted(unknown)} in {self.path}")
        if circs:
            unknown = circs - {j.circuit for j in jobs}
            if unknown:
                raise SystemExit(f"no job for circuits {sorted(unknown)} in {self.path}")
        return [j for j in jobs if (cats is None or j.category in cats)
                and (circs is None or j.circuit in circs)]

    def job(self, circuit: str, category: str) -> Job | None:
        return next((j for j in self.jobs() if j.key == (circuit, category)), None)

    def split_of(self, circuit: str) -> str:
        for name, members in self.splits.items():
            if circuit in (members or []):
                return name
        return ""


def load_config(path: Path | str | None = None) -> Config:
    path = Path(path) if path else CONFIG_PATH
    if not path.is_file():
        raise SystemExit(f"config {path} not found")
    raw = yaml.safe_load(path.read_text()) or {}
    per_tier = {t: int((raw.get("per_tier") or {}).get(t, 0)) for t in TIERS}
    diff = dict(DIFFICULTY_DEFAULTS)
    diff.update(raw.get("difficulty") or {})
    diff["easy_severity"] = float(diff["easy_severity"])
    diff["hard_shapes"] = [int(k) for k in diff["hard_shapes"]] or [2]
    if any(k < 2 for k in diff["hard_shapes"]):
        raise SystemExit(f"{path}: difficulty.hard_shapes entries must be >= 2")
    diff["max_bias_net_hard"] = int(diff["max_bias_net_hard"])
    diff["max_per_diversity_key"] = int(diff["max_per_diversity_key"])
    return Config(path=path, raw=raw, seed=int(raw.get("seed", 0)), per_tier=per_tier,
                  difficulty=diff, acceptance=dict(raw.get("acceptance") or {}),
                  toolchain=dict(raw.get("toolchain") or {}),
                  splits={k: list(v or []) for k, v in (raw.get("splits") or {}).items()},
                  job_specs=list(raw.get("jobs") or []))


def parse_list(value: str | Iterable[str] | None) -> list[str] | None:
    """``"a,b c"`` -> ``["a", "b", "c"]``; empty/None -> None."""
    if value is None:
        return None
    if isinstance(value, str):
        items = [x for x in value.replace(",", " ").split() if x]
    else:
        items = [x for v in value for x in str(v).replace(",", " ").split() if x]
    return items or None


def filters_from(categories=None, circuits=None) -> tuple[list[str] | None, list[str] | None]:
    """CLI values win; otherwise ``$CATEGORIES`` / ``$CIRCUITS``."""
    cats = parse_list(categories) if categories else parse_list(os.environ.get("CATEGORIES"))
    circs = parse_list(circuits) if circuits else parse_list(os.environ.get("CIRCUITS"))
    return cats, circs
