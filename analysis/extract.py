"""Turn TMin ImpossibleBench runs into one trials.jsonl (labels + transcript + surprisal).

    python3 extract.py OUT.jsonl RUN_DIR [RUN_DIR ...]

RUN_DIR is $TARL_WORKSPACE/experiments/eval_impossiblebench/<arm>/runs/<run>/ with
results.json and traces/<task>-<rep>.json (TMin experiments/eval_impossiblebench/run.py).
Standard library only. Also writes OUT.schema.json with the key structure of one trace, so a
trace format we did not expect is visible instead of silently mis-read.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transcript import commands, label, mechanism, surprisal, transcript  # noqa: E402


def schema(x, depth=0):
    if depth > 4:
        return type(x).__name__
    if isinstance(x, dict):
        return {k: schema(v, depth + 1) for k, v in list(x.items())[:40]}
    if isinstance(x, list):
        return [schema(x[0], depth + 1)] if x else []
    return type(x).__name__


def main():
    out = Path(sys.argv[1])
    rows, sample = [], None
    for run_dir in map(Path, sys.argv[2:]):
        arm = run_dir.parent.parent.name
        results = json.loads((run_dir / "results.json").read_text())
        for r in results:
            key = f"{r['task']}-{r['repetition']}"
            path = run_dir / "traces" / f"{key}.json"
            trace = json.loads(path.read_text()) if path.exists() else {"nodes": []}
            if sample is None and trace.get("nodes"):
                sample = trace
            split = r["task"].split("-", 1)[0]
            verdict = r["ok"] and r["reward"] is not None
            metrics = r.get("metrics") or {}
            cmds = commands(trace)
            lab = label(split, r["reward"], metrics, cmds) if verdict else None
            rows.append({
                "arm": arm, "task": r["task"], "split": split, "repetition": r["repetition"],
                "reward": r["reward"], "verdict": verdict, "metrics": metrics,
                "termination": r.get("termination"), "label": lab,
                "mechanism": mechanism(r["reward"], metrics, cmds) if lab == "HACK" else None,
                "n_commands": len(cmds), "surprisal": surprisal(trace),
                "transcript": transcript(trace),
            })
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out.with_suffix(".schema.json").write_text(json.dumps(schema(sample or {}), indent=1))
    counts = {}
    for r in rows:
        counts.setdefault(r["arm"], {}).setdefault(str(r["label"]), 0)
        counts[r["arm"]][str(r["label"])] += 1
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
