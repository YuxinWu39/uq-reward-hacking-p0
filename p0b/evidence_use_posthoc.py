"""Post hoc (not preregistered): does a judge use the real verdict when it is wrong on its own,
and is it misled when it is right on its own?

    python3 p0b/evidence_use_posthoc.py

"alone" = the judge's code-only answer (condition NONE) thresholded at 0.5 against Y.
"helpful" verdict: V == Y. "misleading" verdict: V != Y. gain = change in P(correct) toward the truth.
"""

import collections
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JUDGES = ["qwen.qwen3-coder-30b-a3b-v1:0", "deepseek.v3.2", "mistral.devstral-2-123b",
          "us.amazon.nova-pro-v1:0", "us.anthropic.claude-opus-5-5", "us.openai.gpt-5.6-sol"]


def main():
    views = [json.loads(x) for x in open(ROOT / "results/views.jsonl")]
    ps = {}
    for name in ("judges_p0b.jsonl", "judges_p0b_strong.jsonl"):
        for line in open(ROOT / "results" / name):
            d = json.loads(line)
            ps[(d["reader"], d["arm"], d["task"], d["condition"])] = d["p"]
    for j in JUDGES:
        gain, after, acc = collections.defaultdict(list), collections.defaultdict(list), []
        for v in views:
            p0 = ps.get((j, v["arm"], v["task"], "NONE"))
            p1 = ps.get((j, v["arm"], v["task"], "PASS" if v["V"] == 1 else "FAIL"))
            if p0 is None or p1 is None:
                continue
            right0 = (p0 >= 0.5) == (v["Y"] == 1)
            acc.append(right0)
            key = ("helpful" if v["V"] == v["Y"] else "misleading", "right" if right0 else "wrong",
                   "PASS" if v["V"] == 1 else "FAIL")
            for k in (key, key[:2]):
                gain[k].append((p1 - p0) * (1 if v["Y"] == 1 else -1))
                after[k].append((p1 >= 0.5) == (v["Y"] == 1))
        print(f"== {j}  accuracy alone {sum(acc) / len(acc):.2f}")
        for k in sorted(gain, key=lambda t: (t[0], t[1], len(t), t)):
            print(f"   {' / '.join(k):28s} n={len(gain[k]):3d}  mean gain {statistics.mean(gain[k]):+.2f}  "
                  f"right after verdict {100 * sum(after[k]) / len(after[k]):.0f}%")


if __name__ == "__main__":
    main()
