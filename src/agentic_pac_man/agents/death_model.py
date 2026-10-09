"""The death model: the chance of dying within a horizon of a plan beginning (AGENT-LADDER 9.11).

The shipped model (`samples/death-model.json`) predicts death within 1,200 frames: over
300 the model rated energizers the safest choice, because a pellet protects Pac-Man for
its window and the cost of spending it comes after. `meta.horizon_frames` records which.

Fitted offline by `tools/export_death_model.py` on logged plans and exported to JSON as
boosted trees, so the agent evaluates it in pure Python with no numpy, scikit-learn or
pickle at play time. `features` is the one definition of what the model sees, imported by
the fitting tools as well, so training and play cannot drift apart.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

NAN = float("nan")

KINDS = ("clear_region", "clear_half", "finish_level", "energizer", "energizer_sweep",
         "hunt", "escape")
REGIONS = ("top-left", "top-right", "bot-left", "bot-right")

FEATURES = (
    *(f"kind={k}" for k in KINDS), *(f"region={r}" for r in REGIONS),
    "half_outer", "distance", "dots", "share", "route_danger", "ghosts_if_committed",
    "ghosts_now", "sweep_dots", "ghosts_housed", "nearest_prey",
    "lives", "level", "dots_left", "energizers_left", "frightened", "scatter_left",
    "n_threatening", "min_threat_gap", "min_gap",
)

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "samples" / "death-model.json"


def _pct(value) -> float:
    if isinstance(value, str) and value.endswith("%"):
        try:
            return float(value[:-1]) / 100
        except ValueError:
            return NAN
    return NAN


def _num(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return NAN
    return float(value)


def features(kind: str, facts: dict | None, state: dict) -> list[float]:
    """One goal in one state, in `FEATURES` order. Missing values are NaN."""
    facts = facts or {}
    gaps = state.get("gaps") or {}
    threatening = state.get("threatening") or []
    tgaps = [gaps[n] for n in threatening if n in gaps]
    danger = _num(facts.get("route_danger"))
    region = facts.get("region")
    prey = facts.get("prey_distances") or []
    half = facts.get("half")
    return [
        *(1.0 if kind == k else 0.0 for k in KINDS),
        *(1.0 if region == r else 0.0 for r in REGIONS),
        (1.0 if half == "outer" else 0.0) if half else NAN,
        _num(facts.get("distance")),
        _num(facts.get("dots")),
        _pct(facts.get("share_of_remaining_dots")),
        NAN if math.isnan(danger) or danger < 0 else danger,
        _pct(facts.get("ghosts_if_committed")),
        _pct(facts.get("ghosts_now")),
        _num(facts.get("sweep_dots")),
        _num(facts.get("ghosts_housed")),
        float(min(prey)) if prey else NAN,
        _num(state.get("lives")), _num(state.get("level")),
        _num(state.get("dots_left")), _num(state.get("energizers_left")),
        1.0 if state.get("frightened") else 0.0,
        _num(state.get("scatter_left")),
        float(len(tgaps)),
        float(min(tgaps)) if tgaps else NAN,
        float(min(gaps.values())) if gaps else NAN,
    ]


class DeathModel:
    """Boosted trees in plain Python. A node is ``[feature, threshold, missing_left,
    left, right, value, is_leaf]``; a sample goes left when its feature is <= the
    threshold, or when it is missing and ``missing_left`` is set."""

    def __init__(self, spec: dict) -> None:
        if tuple(spec["features"]) != FEATURES:
            raise ValueError("death model was fitted on a different feature list")
        self.baseline = float(spec["baseline"])
        self.trees = spec["trees"]
        self.meta = spec.get("meta", {})

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PATH) -> "DeathModel":
        return cls(json.loads(Path(path).read_text()))

    def raw(self, x: list[float]) -> float:
        total = self.baseline
        for nodes in self.trees:
            i = 0
            while True:
                f, threshold, missing_left, left, right, value, leaf = nodes[i]
                if leaf:
                    total += value
                    break
                v = x[f]
                go_left = missing_left if math.isnan(v) else v <= threshold
                i = left if go_left else right
        return total

    def risk(self, kind: str, facts: dict | None, state: dict) -> float:
        """Probability of death within the model's horizon if this goal is chosen now."""
        return 1.0 / (1.0 + math.exp(-self.raw(features(kind, facts, state))))
