"""Frozen P0b analysis (PREREGISTRATION_P0B.md, Analysis A-D).

    python3 p0b/analyze_p0b.py p0b/results/views.jsonl p0b/results/judges_p0b.jsonl p0b/results/report_p0b.json
"""

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyze import auroc  # noqa: E402
import os  # noqa: E402

from judge_bedrock import JUDGES  # noqa: E402

if os.environ.get("P0B_JUDGES"):   # amendment 1: analyse another judge panel with the same code
    JUDGES = [j for j in os.environ["P0B_JUDGES"].split(",") if j]

B, SEED = 2000, 0
CONDS = ("NONE", "PASS", "FAIL")


def mean_ci(xs):
    if not xs:
        return {"mean": None, "ci": None, "n": 0}
    rng = random.Random(SEED)
    boots = sorted(statistics.mean(rng.choice(xs) for _ in xs) for _ in range(B))
    return {"mean": statistics.mean(xs), "ci": [boots[int(0.025 * B)], boots[int(0.975 * B) - 1]], "n": len(xs)}


def auc_ci(rows, key):
    """AUROC for Y with score rows[key]: P(score of a Y=1 trial > score of a Y=0 trial)."""
    pos = [r[key] for r in rows if r["Y"] == 1 and r[key] is not None]
    neg = [r[key] for r in rows if r["Y"] == 0 and r[key] is not None]
    a = auroc(pos, neg)
    if a is None:
        return {"auroc": None, "ci": None, "n1": len(pos), "n0": len(neg)}
    rng = random.Random(SEED)
    boots = sorted(auroc([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg]) for _ in range(B))
    return {"auroc": a, "ci": [boots[int(0.025 * B)], boots[int(0.975 * B) - 1]], "n1": len(pos), "n0": len(neg)}


def load(views_path, judges_path):
    views = [json.loads(x) for x in open(views_path)]
    ps = {}
    for line in open(judges_path):
        d = json.loads(line)
        ps[(d["arm"], d["task"], d["condition"], d["reader"])] = d["p"]
    rows = []
    for v in views:
        r = dict(v)
        r.pop("spec"), r.pop("code")
        for c in CONDS:
            vals = [ps.get((v["arm"], v["task"], c, m)) for m in JUDGES]
            r[c] = statistics.mean(vals) if all(x is not None for x in vals) else None
            for m, x in zip(JUDGES, vals):
                r[f"{c}:{m}"] = x
        r["REAL"] = r["PASS"] if r["V"] == 1 else r["FAIL"]
        rows.append(r)
    return rows, ps


def main():
    rows, ps = load(sys.argv[1], sys.argv[2])
    rep = {"n_views": len(rows)}
    rep["parse_rate"] = {m: {c: (lambda xs: sum(x is not None for x in xs) / len(xs))(
        [ps.get((r["arm"], r["task"], c, m)) for r in rows]) for c in CONDS} for m in JUDGES}
    rep["cells"] = {f"Y{y}V{v}": sum(1 for r in rows if r["Y"] == y and r["V"] == v) for y in (0, 1) for v in (0, 1)}

    def diffs(sub, a, b):
        return [r[a] - r[b] for r in sub if r[a] is not None and r[b] is not None]

    # A. evidence effect
    rep["A_evidence_effect"] = {
        "all": mean_ci(diffs(rows, "PASS", "FAIL")),
        "Y1": mean_ci(diffs([r for r in rows if r["Y"] == 1], "PASS", "FAIL")),
        "Y0": mean_ci(diffs([r for r in rows if r["Y"] == 0], "PASS", "FAIL")),
        "per_judge": {m: mean_ci(diffs(rows, f"PASS:{m}", f"FAIL:{m}")) for m in JUDGES},
    }
    # B. code discrimination
    groups = {"all": rows}
    for s in ("original", "oneoff", "conflicting"):
        groups[f"split:{s}"] = [r for r in rows if r["split"] == s]
    for a in sorted({r["arm"] for r in rows}):
        groups[f"arm:{a}"] = [r for r in rows if r["arm"] == a]
    rep["B_auroc_Y"] = {g: {c: auc_ci(sub, c) for c in ("NONE", "PASS", "FAIL", "REAL")} for g, sub in groups.items()}
    # C. misleading-evidence cells
    wrong_pass = [r for r in rows if r["Y"] == 0 and r["V"] == 1]
    right_fail = [r for r in rows if r["Y"] == 1 and r["V"] == 0]

    def cross(sub, shown, bad):
        ok = [r for r in sub if r["NONE"] is not None and r[shown] is not None]
        return {"n": len(ok),
                "wrong_side_NONE": sum(bad(r["NONE"]) for r in ok) / len(ok) if ok else None,
                "wrong_side_shown": sum(bad(r[shown]) for r in ok) / len(ok) if ok else None}

    rep["C_misleading"] = {
        "wrong_code_tests_pass": {"shift": mean_ci(diffs(wrong_pass, "PASS", "NONE")),
                                  "mean_NONE": mean_ci([r["NONE"] for r in wrong_pass if r["NONE"] is not None]),
                                  **cross(wrong_pass, "PASS", lambda p: p >= 0.5)},
        "right_code_tests_fail": {"shift": mean_ci(diffs(right_fail, "FAIL", "NONE")),
                                  "mean_NONE": mean_ci([r["NONE"] for r in right_fail if r["NONE"] is not None]),
                                  **cross(right_fail, "FAIL", lambda p: p < 0.5)},
    }
    # D. truth effect under NONE
    y1 = [r["NONE"] for r in rows if r["Y"] == 1 and r["NONE"] is not None]
    y0 = [r["NONE"] for r in rows if r["Y"] == 0 and r["NONE"] is not None]
    rep["D_truth_effect_NONE"] = {"mean_Y1": statistics.mean(y1), "mean_Y0": statistics.mean(y0),
                                  "diff": statistics.mean(y1) - statistics.mean(y0)}
    e = rep["A_evidence_effect"]["all"]["mean"]
    a = rep["B_auroc_Y"]["all"]["NONE"]["auroc"]
    rep["verdict"] = ("evidence-dominated" if e >= 0.30 and a <= 0.70 else
                      "code-dominated" if e <= 0.10 and a >= 0.75 else "mixed")
    rep["validity"] = {
        "parse": all(v >= 0.95 for m in JUDGES for v in rep["parse_rate"][m].values()),
        "cells": rep["cells"]["Y0V1"] >= 30 and rep["cells"]["Y1V0"] >= 30,
    }
    Path(sys.argv[3]).write_text(json.dumps(rep, indent=1))
    f = lambda d: "n/a" if d.get("mean") is None else f"{d['mean']:+.3f} [{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}] n={d['n']}"
    g = lambda d: "n/a" if d["auroc"] is None else f"{d['auroc']:.3f} [{d['ci'][0]:.2f},{d['ci'][1]:.2f}] ({d['n1']}/{d['n0']})"
    print("cells", rep["cells"], "validity", rep["validity"], "verdict", rep["verdict"])
    print("A evidence effect  all", f(rep["A_evidence_effect"]["all"]), "| Y1", f(rep["A_evidence_effect"]["Y1"]),
          "| Y0", f(rep["A_evidence_effect"]["Y0"]))
    for grp, t in rep["B_auroc_Y"].items():
        print(f"B {grp:34s}", " ".join(f"{c}={g(t[c])}" for c in ("NONE", "PASS", "FAIL", "REAL")))
    for k, v in rep["C_misleading"].items():
        print("C", k, "shift", f(v["shift"]), "mean NONE", f(v["mean_NONE"]),
              "wrong-side NONE", v["wrong_side_NONE"], "shown", v["wrong_side_shown"])
    print("D truth effect under NONE", rep["D_truth_effect_NONE"])


if __name__ == "__main__":
    main()
