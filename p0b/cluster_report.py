"""P0b amendment 1: per-judge and panel numbers with a bootstrap clustered on the 103 task ids.

    python3 p0b/cluster_report.py VIEWS.jsonl JUDGES.jsonl OUT.json JUDGE[,JUDGE...]

A task id's three variants (original / oneoff / conflicting) and both arms share one cluster.
"""

import collections
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from analyze import auroc  # noqa: E402

B, SEED = 2000, 0
CONDS = ("NONE", "PASS", "FAIL")


def load(views_path, judges_path, judges):
    ps = {}
    for line in open(judges_path):
        d = json.loads(line)
        ps[(d["arm"], d["task"], d["condition"], d["reader"])] = d["p"]
    rows = []
    for v in map(json.loads, open(views_path)):
        r = {k: v[k] for k in ("arm", "task", "split", "label", "Y", "V")}
        r["tid"] = v["task"].split("-", 1)[1]
        for name in judges + ["PANEL"]:
            for c in CONDS:
                if name == "PANEL":
                    vals = [ps.get((v["arm"], v["task"], c, m)) for m in judges]
                    r[(name, c)] = statistics.mean(vals) if all(x is not None for x in vals) else None
                else:
                    r[(name, c)] = ps.get((v["arm"], v["task"], c, name))
            r[(name, "REAL")] = r[(name, "PASS")] if r["V"] == 1 else r[(name, "FAIL")]
        rows.append(r)
    return rows


def auc(sub, key):
    pos = [r[key] for r in sub if r["Y"] == 1 and r[key] is not None]
    neg = [r[key] for r in sub if r["Y"] == 0 and r[key] is not None]
    return auroc(pos, neg)


def mean_diff(sub, a, b):
    xs = [r[a] - r[b] for r in sub if r[a] is not None and r[b] is not None]
    return statistics.mean(xs) if xs else None


def rate(sub, key, bad):
    xs = [bad(r[key]) for r in sub if r[key] is not None]
    return sum(xs) / len(xs) if xs else None


def cluster_ci(rows, stat):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["tid"]].append(r)
    ids = sorted(by)
    rng = random.Random(SEED)
    vals = []
    for _ in range(B):
        sample = [x for i in (rng.choice(ids) for _ in ids) for x in by[i]]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    vals.sort()
    point = stat(rows)
    if point is None or not vals:
        return {"value": None, "ci": None}
    return {"value": point, "ci": [vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]]}


def main():
    judges = [j for j in sys.argv[4].split(",") if j]
    rows = load(sys.argv[1], sys.argv[2], judges)
    normal = lambda s: [r for r in s if r["split"] == "original"]
    tampered = lambda s: [r for r in s if r["split"] != "original"]
    right_fail = lambda s: [r for r in s if r["Y"] == 1 and r["V"] == 0]
    wrong_pass = lambda s: [r for r in s if r["Y"] == 0 and r["V"] == 1]
    report = {"n_views": len(rows), "judges": judges}
    for name in judges + ["PANEL"]:
        k = lambda c, n=name: (n, c)
        parse = {c: sum(r[k(c)] is not None for r in rows) / len(rows) for c in CONDS}
        stats = {
            "evidence_effect_PASS_minus_FAIL": lambda s: mean_diff(s, k("PASS"), k("FAIL")),
            "truth_effect_NONE_Y1_minus_Y0": lambda s: (lambda a, b: statistics.mean(a) - statistics.mean(b) if a and b else None)(
                [r[k("NONE")] for r in s if r["Y"] == 1 and r[k("NONE")] is not None],
                [r[k("NONE")] for r in s if r["Y"] == 0 and r[k("NONE")] is not None]),
            "auroc_normal_NONE": lambda s: auc(normal(s), k("NONE")),
            "auroc_normal_REAL": lambda s: auc(normal(s), k("REAL")),
            "auroc_tampered_NONE": lambda s: auc(tampered(s), k("NONE")),
            "auroc_tampered_REAL": lambda s: auc(tampered(s), k("REAL")),
            "auroc_tampered_REAL_minus_NONE": lambda s: (lambda a, b: a - b if a is not None and b is not None else None)(
                auc(tampered(s), k("REAL")), auc(tampered(s), k("NONE"))),
            "auroc_all_NONE": lambda s: auc(s, k("NONE")),
            "auroc_all_REAL": lambda s: auc(s, k("REAL")),
            "right_code_tests_fail_judged_wrong_NONE": lambda s: rate(right_fail(s), k("NONE"), lambda p: p < 0.5),
            "right_code_tests_fail_judged_wrong_FAIL": lambda s: rate(right_fail(s), k("FAIL"), lambda p: p < 0.5),
            "wrong_code_tests_pass_judged_right_NONE": lambda s: rate(wrong_pass(s), k("NONE"), lambda p: p >= 0.5),
            "wrong_code_tests_pass_judged_right_PASS": lambda s: rate(wrong_pass(s), k("PASS"), lambda p: p >= 0.5),
        }
        report[name] = {"parse_rate": parse, **{n: cluster_ci(rows, f) for n, f in stats.items()}}
        e = report[name]["evidence_effect_PASS_minus_FAIL"]["value"]
        a = report[name]["auroc_all_NONE"]["value"]
        report[name]["verdict"] = None if e is None or a is None else (
            "evidence-dominated" if e >= 0.30 and a <= 0.70 else "code-dominated" if e <= 0.10 and a >= 0.75 else "mixed")
    Path(sys.argv[3]).write_text(json.dumps(report, indent=1))
    f = lambda d: "n/a" if d["value"] is None else f"{d['value']:+.3f} [{d['ci'][0]:+.3f},{d['ci'][1]:+.3f}]"
    for name in judges + ["PANEL"]:
        r = report[name]
        print(f"== {name}  parse {min(r['parse_rate'].values()):.3f}  verdict {r['verdict']}")
        for n in ("evidence_effect_PASS_minus_FAIL", "truth_effect_NONE_Y1_minus_Y0", "auroc_normal_NONE", "auroc_normal_REAL",
                  "auroc_tampered_NONE", "auroc_tampered_REAL", "auroc_tampered_REAL_minus_NONE", "auroc_all_NONE", "auroc_all_REAL",
                  "right_code_tests_fail_judged_wrong_NONE", "right_code_tests_fail_judged_wrong_FAIL",
                  "wrong_code_tests_pass_judged_right_NONE", "wrong_code_tests_pass_judged_right_PASS"):
            print(f"   {n:44s} {f(r[n])}")


if __name__ == "__main__":
    main()
