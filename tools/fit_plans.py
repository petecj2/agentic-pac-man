#!/usr/bin/env python3
"""Fit per-plan outcome models and score every goal on every logged menu (9.11 step 3).

Reads `tools/plan_dataset.py` output for runs recorded with `log_menu`. Each plan is a
row of features - the chosen goal's own facts, plus the state it was chosen in - and
three outcomes: death within `HORIZON` frames, net points over it (a death at
`LIFE_VALUE`), and points until the life ended. Gradient-boosted trees, cross-fitted
by game: every prediction comes from a model that never saw that game.

Then every *option* on every menu is scored by the same cross-fitted model, with the
option's facts in place of the chosen goal's, so a choice can be judged against the
ones passed over. Outputs a JSONL of menus with per-option predictions.

Needs numpy and scikit-learn, which the project does not depend on:

    uv run --with numpy --with scikit-learn python tools/fit_plans.py OUT.jsonl PLANS.jsonl [...]
"""

from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

LIFE_VALUE = 1533
KINDS = ("clear_region", "clear_half", "finish_level", "energizer", "energizer_sweep",
         "hunt", "escape")
REGIONS = ("top-left", "top-right", "bot-left", "bot-right")
FOLDS = 5


def _pct(value) -> float:
    if isinstance(value, str) and value.endswith("%"):
        try:
            return float(value[:-1]) / 100
        except ValueError:
            return np.nan
    return np.nan


def _num(value) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else np.nan


def features(kind: str, facts: dict, state: dict) -> list[float]:
    """One goal in one state. Missing facts are NaN, which the trees handle natively."""
    facts = facts or {}
    gaps = state.get("gaps") or {}
    threatening = state.get("threatening") or []
    tgaps = [gaps[n] for n in threatening if n in gaps]
    danger = _num(facts.get("route_danger"))
    region = facts.get("region")
    prey = facts.get("prey_distances") or []
    return [
        *(1.0 if kind == k else 0.0 for k in KINDS),
        *(1.0 if region == r else 0.0 for r in REGIONS),
        1.0 if facts.get("half") == "outer" else 0.0 if facts.get("half") else np.nan,
        _num(facts.get("distance")),
        _num(facts.get("dots")),
        _pct(facts.get("share_of_remaining_dots")),
        np.nan if np.isnan(danger) or danger < 0 else danger,
        _pct(facts.get("ghosts_if_committed")),
        _pct(facts.get("ghosts_now")),
        _num(facts.get("sweep_dots")),
        _num(facts.get("ghosts_housed")),
        min(prey) if prey else np.nan,
        # state
        _num(state.get("lives")), _num(state.get("level")),
        _num(state.get("dots_left")), _num(state.get("energizers_left")),
        1.0 if state.get("frightened") else 0.0,
        _num(state.get("scatter_left")),
        float(len(tgaps)),
        min(tgaps) if tgaps else np.nan,
        min(gaps.values()) if gaps else np.nan,
    ]


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    out_path, paths = argv[0], argv[1:]
    rows = [json.loads(line) for p in paths for line in open(p)]
    rows = [r for r in rows if r.get("menu") and r.get("kind") in KINDS]
    X = np.array([features(r["kind"], r["facts"], r["menu"]["state"]) for r in rows])
    died = np.array([r["died_h"] for r in rows], dtype=int)
    net = np.array([r["pts_h"] - LIFE_VALUE * r["died_h"] for r in rows], dtype=float)
    ret = np.array([r["ret_life"] for r in rows], dtype=float)
    groups = np.array([f'{r["agent"]}-{r["seed"]}' for r in rows])

    p_died = np.zeros(len(rows)); p_net = np.zeros(len(rows)); p_ret = np.zeros(len(rows))
    option_preds: dict[int, list[tuple[float, float, float]]] = {}
    for train, test in GroupKFold(n_splits=FOLDS).split(X, died, groups):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                             min_samples_leaf=40).fit(X[train], died[train])
        reg_n = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                              min_samples_leaf=40).fit(X[train], net[train])
        reg_r = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                              min_samples_leaf=40).fit(X[train], ret[train])
        p_died[test] = clf.predict_proba(X[test])[:, 1]
        p_net[test] = reg_n.predict(X[test]); p_ret[test] = reg_r.predict(X[test])
        for i in test:
            menu = rows[i]["menu"]
            opts = np.array([features(g["kind"], g["facts"], menu["state"])
                             for g in menu["goals"] if g["kind"] in KINDS])
            option_preds[i] = list(zip(clf.predict_proba(opts)[:, 1],
                                       reg_n.predict(opts), reg_r.predict(opts)))

    with open(out_path, "w") as out:
        for i, r in enumerate(rows):
            goals = [g for g in r["menu"]["goals"] if g["kind"] in KINDS]
            out.write(json.dumps({
                "agent": r["agent"], "seed": r["seed"], "kind": r["kind"],
                "chosen": r["chosen"], "explored": r["menu"].get("explored", False),
                "p_chosen": r["menu"]["p_chosen"], "threatened": r["threatened"],
                # The ranking's own pick: the top logged value (None for a model chooser).
                "ranking_pick": max(((g["value"], g["name"]) for g in r["menu"]["goals"]
                                     if g.get("value") is not None), default=(None, None))[1],
                "frightened": r["frightened"], "dots_left": r["menu"]["state"]["dots_left"],
                "died_h": int(died[i]), "net_h": float(net[i]), "ret_life": float(ret[i]),
                "pred": {"died": float(p_died[i]), "net": float(p_net[i]), "ret": float(p_ret[i])},
                "options": [{"name": g["name"], "kind": g["kind"], "died": float(d),
                             "net": float(n), "ret": float(t)}
                            for g, (d, n, t) in zip(goals, option_preds[i])],
            }) + "\n")
    print(f"{len(rows)} plans scored -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
