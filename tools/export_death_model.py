#!/usr/bin/env python3
"""Fit the death model on logged plans and export it as JSON (AGENT-LADDER 9.11, step 4).

The target is death within 1,200 frames of a plan beginning (`died_long`; `--short` for
300 frames, which over-rates energizers - a pellet is safe while its window lasts and its
cost comes after); the features are
`agents.death_model.features` - the one definition the agent uses at play time. Several
model sizes are compared on held-out games (cross-fitted by game); the chosen one is
refitted on everything and exported as boosted trees that `DeathModel` evaluates in pure
Python, and the export is checked against scikit-learn's own predictions.

    uv run --with numpy --with scikit-learn python tools/export_death_model.py \\
        samples/death-model.json PLANS.jsonl [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agentic_pac_man.agents.death_model import FEATURES, KINDS, DeathModel, features  # noqa: E402

CANDIDATES = {
    "trees: 300 x unlimited depth (the step-3 model)":
        dict(max_iter=300, learning_rate=0.05, min_samples_leaf=40),
    "trees: 150 x depth 4": dict(max_iter=150, learning_rate=0.08, max_depth=4,
                                 min_samples_leaf=40),
    "trees: 80 x depth 3": dict(max_iter=80, learning_rate=0.12, max_depth=3,
                                min_samples_leaf=60),
}
EXPORT = "trees: 150 x depth 4"


def export(clf) -> dict:
    trees = []
    for (predictor,) in clf._predictors:
        nodes = predictor.nodes
        trees.append([[int(n["feature_idx"]), float(n["num_threshold"]),
                       bool(n["missing_go_to_left"]), int(n["left"]), int(n["right"]),
                       float(n["value"]), bool(n["is_leaf"])] for n in nodes])
    return {"features": list(FEATURES), "baseline": float(np.ravel(clf._baseline_prediction)[0]),
            "trees": trees}


def main(argv: list[str]) -> int:
    target = "died_h" if "--short" in argv else "died_long"
    argv = [a for a in argv if a != "--short"]
    out, paths = Path(argv[0]), argv[1:]
    rows = [json.loads(line) for p in paths for line in open(p)]
    rows = [r for r in rows if r.get("menu") and r.get("kind") in KINDS]
    X = np.array([features(r["kind"], r["facts"], r["menu"]["state"]) for r in rows])
    y = np.array([r[target] for r in rows], dtype=int)
    groups = np.array([f'{r["agent"]}-{r["seed"]}' for r in rows])
    print(f"{len(rows)} plans, target {target}, base rate {y.mean():.1%}")
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))

    def held_out(make):
        p = np.zeros(len(y))
        for train, test in folds:
            p[test] = make().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        return p

    results = {}
    for name, kw in CANDIDATES.items():
        results[name] = held_out(lambda: HistGradientBoostingClassifier(**kw))
    filled = np.where(np.isnan(X), 0.0, X)
    missing = np.isnan(X).astype(float)
    Xl = np.hstack([filled, missing])
    mean, sd = Xl.mean(0), Xl.std(0) + 1e-9
    p = np.zeros(len(y))
    for train, test in folds:
        m = LogisticRegression(max_iter=2000).fit((Xl[train] - mean) / sd, y[train])
        p[test] = m.predict_proba((Xl[test] - mean) / sd)[:, 1]
    results["logistic regression"] = p
    base = brier_score_loss(y, np.full(len(y), y.mean()))
    for name, p in results.items():
        print(f"  {name:48s} AUC {roc_auc_score(y, p):.3f}  Brier {brier_score_loss(y, p):.4f} "
              f"({1 - brier_score_loss(y, p) / base:.1%} better than the base rate)")

    clf = HistGradientBoostingClassifier(**CANDIDATES[EXPORT]).fit(X, y)
    spec = export(clf)
    spec["meta"] = {"model": EXPORT, "target": target, "horizon_frames": 300 if target == "died_h" else 1200,
                    "plans": len(rows), "base_rate": round(float(y.mean()), 4),
                    "held_out_auc": round(float(roc_auc_score(y, results[EXPORT])), 4),
                    "sklearn": sklearn.__version__, "sources": [Path(p).name for p in paths]}
    model = DeathModel(spec)
    ours = np.array([model.risk(r["kind"], r["facts"], r["menu"]["state"]) for r in rows])
    theirs = clf.predict_proba(X)[:, 1]
    print(f"exported {EXPORT}: {len(spec['trees'])} trees; pure-Python vs scikit-learn, "
          f"max |difference| {np.abs(ours - theirs).max():.2e}")
    out.write_text(json.dumps(spec, separators=(",", ":")))
    print(f"-> {out} ({out.stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
