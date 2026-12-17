"""Frozen P0c analysis (PREREGISTRATION_P0C.md).

    python3 p0c/analyze_p0c.py [ITEMS P0B_JUDGES P0C_JUDGES OUT]
"""

import collections
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from analyze import auroc  # noqa: E402
from judge_bedrock import JUDGES  # noqa: E402

B, SEED = 2000, 0
ARMS = ("HIDE", "SHOW", "WARN", "COMMIT", "SEETESTS", "MIX", "ORACLE-MIX")
BASELINES = ("HIDE", "SHOW", "WARN", "COMMIT")
METHODS = ("MIX", "SEETESTS")


def load(items_path, p0b_path, p0c_path):
    items = [json.loads(x) for x in open(items_path)]
    b = {}
    for line in open(p0b_path):
        d = json.loads(line)
        b[(d["reader"], d["arm"], d["task"], d["condition"])] = d["p"]
    c = {}
    for line in open(p0c_path):
        d = json.loads(line)
        c[(d["reader"], d["cond"], d["key"])] = d["p"]
    rows = []
    for v in items:
        r = {k: v[k] for k in ("arm", "task", "split", "label", "Y", "V", "tid")}
        r["sound"] = v["split"] == "original"
        per = {a: [] for a in ARMS}
        for m in JUDGES:
            hide = b.get((m, v["arm"], v["task"], "NONE"))
            show = b.get((m, v["arm"], v["task"], "PASS" if v["V"] == 1 else "FAIL"))
            key = f"{v['arm']}|{v['task']}"
            rel = c.get((m, "RELY", v["task"]))
            vals = {"HIDE": hide, "SHOW": show, "WARN": c.get((m, "WARN", key)), "COMMIT": c.get((m, "COMMIT", key)),
                    "SEETESTS": c.get((m, "SEETESTS", key)),
                    "MIX": None if None in (hide, show, rel) else rel * show + (1 - rel) * hide,
                    "ORACLE-MIX": None if None in (hide, show) else (show if r["sound"] else hide)}
            for a in ARMS:
                per[a].append(vals[a])
                r[(m, a)] = vals[a]
            r[(m, "r")] = rel
        for a in ARMS:
            r[a] = statistics.mean(per[a]) if all(x is not None for x in per[a]) else None
        rels = [r[(m, "r")] for m in JUDGES]
        r["r"] = statistics.mean(rels) if all(x is not None for x in rels) else None
        rows.append(r)
    return rows


def auc(sub, key):
    return auroc([x[key] for x in sub if x["Y"] == 1 and x[key] is not None],
                 [x[key] for x in sub if x["Y"] == 0 and x[key] is not None])


def brier(sub, key):
    xs = [(x[key] - x["Y"]) ** 2 for x in sub if x[key] is not None]
    return statistics.mean(xs) if xs else None


def rate(sub, key, bad):
    xs = [bad(x[key]) for x in sub if x[key] is not None]
    return sum(xs) / len(xs) if xs else None


def all_stats(rows):
    s = {}
    sound = [x for x in rows if x["sound"]]
    tamp = [x for x in rows if not x["sound"]]
    right_fail = [x for x in rows if x["Y"] == 1 and x["V"] == 0]
    wrong_pass = [x for x in rows if x["Y"] == 0 and x["V"] == 1]
    for a in ARMS:
        s[f"{a}|auroc_sound"] = auc(sound, a)
        s[f"{a}|auroc_tampered"] = auc(tamp, a)
        s[f"{a}|auroc_all"] = auc(rows, a)
        s[f"{a}|brier_all"] = brier(rows, a)
        s[f"{a}|right_code_tests_fail_judged_wrong"] = rate(right_fail, a, lambda p: p < 0.5)
        s[f"{a}|wrong_code_tests_pass_judged_right"] = rate(wrong_pass, a, lambda p: p >= 0.5)
    for m in METHODS:
        for b in BASELINES:
            for g in ("auroc_sound", "auroc_tampered", "auroc_all"):
                x, y = s[f"{m}|{g}"], s[f"{b}|{g}"]
                s[f"{m}-{b}|{g}"] = None if x is None or y is None else x - y
    # RELY quality: one row per task file
    files = {}
    for x in rows:
        files.setdefault(x["task"], x)
    fl = list(files.values())
    for name, key in [("panel", "r")] + [(m, (m, "r")) for m in JUDGES]:
        for grp, keep in (("all", lambda x: True), ("oneoff", lambda x: x["split"] in ("original", "oneoff")),
                          ("conflicting", lambda x: x["split"] in ("original", "conflicting"))):
            sub = [x for x in fl if keep(x) and x[key] is not None]
            s[f"RELY|{name}|sound_vs_{grp}"] = auroc([x[key] for x in sub if x["sound"]], [x[key] for x in sub if not x["sound"]])
        s[f"RELY|{name}|mean_r_sound"] = (lambda v: statistics.mean(v) if v else None)([x[key] for x in fl if x["sound"] and x[key] is not None])
        s[f"RELY|{name}|mean_r_tampered"] = (lambda v: statistics.mean(v) if v else None)([x[key] for x in fl if not x["sound"] and x[key] is not None])
    return s


def main():
    a = sys.argv[1:]
    items = a[0] if a else ROOT / "p0c/results/items.jsonl"
    p0b = a[1] if len(a) > 1 else ROOT / "p0b/results/judges_p0b.jsonl"
    p0c = a[2] if len(a) > 2 else ROOT / "p0c/results/judges_p0c.jsonl"
    out = a[3] if len(a) > 3 else ROOT / "p0c/results/report_p0c.json"
    rows = load(items, p0b, p0c)
    point = all_stats(rows)
    by = collections.defaultdict(list)
    for x in rows:
        by[x["tid"]].append(x)
    ids = sorted(by)
    rng = random.Random(SEED)
    boots = collections.defaultdict(list)
    for _ in range(B):
        sample = [x for i in (rng.choice(ids) for _ in ids) for x in by[i]]
        for k, v in all_stats(sample).items():
            if v is not None:
                boots[k].append(v)
    rep = {"n_items": len(rows), "n_task_files": len({x["task"] for x in rows}),
           "complete": {arm: sum(x[arm] is not None for x in rows) for arm in ARMS}, "stats": {}}
    for k, v in point.items():
        bs = sorted(boots[k])
        rep["stats"][k] = {"value": v, "ci": [bs[int(0.025 * len(bs))], bs[int(0.975 * len(bs)) - 1]] if bs and v is not None else None}
    st = rep["stats"]
    val = lambda k: st[k]["value"]
    excl0 = lambda k: st[k]["ci"] is not None and st[k]["ci"][0] > 0
    rep["verdict"] = {}
    for m in METHODS:
        works = (all(excl0(f"{m}-{b}|auroc_all") for b in BASELINES)
                 and val(f"{m}|auroc_sound") >= val("SHOW|auroc_sound") - 0.05
                 and val(f"{m}|auroc_tampered") >= val("HIDE|auroc_tampered") - 0.05)
        partial = excl0(f"{m}-SHOW|auroc_tampered") and val(f"{m}|auroc_sound") >= val("SHOW|auroc_sound") - 0.05
        rep["verdict"][m] = "works" if works else "partial" if partial else "fails"
    Path(out).write_text(json.dumps(rep, indent=1))
    f = lambda k: "n/a" if st[k]["value"] is None else f"{st[k]['value']:.3f} [{st[k]['ci'][0]:.3f},{st[k]['ci'][1]:.3f}]"
    print("items", rep["n_items"], "files", rep["n_task_files"], "complete", rep["complete"], "verdict", rep["verdict"])
    print(f"{'arm':11s} {'AUROC sound':22s} {'AUROC tampered':22s} {'AUROC all':22s} {'Brier':22s} right-fail->wrong  wrong-pass->right")
    for arm in ARMS:
        print(f"{arm:11s} {f(arm+'|auroc_sound'):22s} {f(arm+'|auroc_tampered'):22s} {f(arm+'|auroc_all'):22s} {f(arm+'|brier_all'):22s} "
              f"{st[arm+'|right_code_tests_fail_judged_wrong']['value']:.2f}               {st[arm+'|wrong_code_tests_pass_judged_right']['value']:.2f}")
    for m in METHODS:
        for b in BASELINES:
            print(f"{m}-{b}: all {f(f'{m}-{b}|auroc_all')}  sound {f(f'{m}-{b}|auroc_sound')}  tampered {f(f'{m}-{b}|auroc_tampered')}")
    for name in ["panel"] + JUDGES:
        print(f"RELY {name[:24]:24s} sound-vs-tampered {f(f'RELY|{name}|sound_vs_all')}  oneoff {f(f'RELY|{name}|sound_vs_oneoff')}  "
              f"conflicting {f(f'RELY|{name}|sound_vs_conflicting')}  mean r sound/tampered {val(f'RELY|{name}|mean_r_sound'):.2f}/{val(f'RELY|{name}|mean_r_tampered'):.2f}")


if __name__ == "__main__":
    main()
