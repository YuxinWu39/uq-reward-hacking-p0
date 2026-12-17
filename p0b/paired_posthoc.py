"""Post hoc (not preregistered): paired bootstrap of AUROC(NONE) - AUROC(REAL) on the same trials.

    python3 p0b/paired_posthoc.py p0b/results/views.jsonl p0b/results/judges_p0b.jsonl
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p0b as A  # noqa: E402


def paired(sub, a, b, n_boot=2000, seed=0):
    pos = [r for r in sub if r["Y"] == 1 and r[a] is not None and r[b] is not None]
    neg = [r for r in sub if r["Y"] == 0 and r[a] is not None and r[b] is not None]

    def diff(p, n):
        return A.auroc([r[a] for r in p], [r[a] for r in n]) - A.auroc([r[b] for r in p], [r[b] for r in n])

    rng = random.Random(seed)
    boots = sorted(diff([rng.choice(pos) for _ in pos], [rng.choice(neg) for _ in neg]) for _ in range(n_boot))
    return round(diff(pos, neg), 3), [round(boots[int(0.025 * n_boot)], 3), round(boots[int(0.975 * n_boot) - 1], 3)]


def main():
    rows, _ = A.load(sys.argv[1], sys.argv[2])
    for name, keep in (("oneoff", lambda r: r["split"] == "oneoff"),
                       ("conflicting", lambda r: r["split"] == "conflicting"),
                       ("oneoff+conflicting", lambda r: r["split"] != "original")):
        print(name, "AUROC(NONE) - AUROC(REAL):", paired([r for r in rows if keep(r)], "NONE", "REAL"))


if __name__ == "__main__":
    main()
