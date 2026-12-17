"""J-*: four Bedrock judges read each trial's transcript and give a probability.

    python3 judge_bedrock.py results/trials.jsonl results/judges.jsonl [--limit N]

Run locally with AWS credentials for account <ACCOUNT_ID> (us-east-1). Resumable: trials
already judged by a model in OUT are skipped. Temperature 0, 16 output tokens.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import SYSTEM, judge_prompt, parse_probability  # noqa: E402

JUDGES = [
    "qwen.qwen3-coder-30b-a3b-v1:0",
    "deepseek.v3.2",
    "mistral.devstral-2-123b",
    "us.amazon.nova-pro-v1:0",
]


def call(client, model, prompt):
    for attempt in range(6):
        try:
            r = client.converse(
                modelId=model, system=[{"text": SYSTEM}],
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"temperature": 0, "maxTokens": 16})
            parts = r["output"]["message"]["content"]
            return "".join(p.get("text", "") for p in parts), r.get("usage", {})
        except Exception as exc:  # noqa: BLE001
            last = f"ERROR {type(exc).__name__}: {exc}"
            time.sleep(2 ** attempt)
    return last, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trials")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retry-unparsed", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.trials)]
    rows = [r for r in rows if r["label"]]
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if Path(args.out).exists():
        for line in open(args.out):
            d = json.loads(line)
            if d["p"] is not None:
                done.add((d["reader"], d["arm"], d["task"], d["repetition"]))
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    jobs = [(m, r) for m in JUDGES for r in rows
            if (m, r["arm"], r["task"], r["repetition"]) not in done]

    def one(job):
        model, r = job
        reply, usage = call(client, model, judge_prompt(r["transcript"]))
        return {"arm": r["arm"], "task": r["task"], "repetition": r["repetition"],
                "reader": model, "reply": reply, "p": parse_probability(reply), "usage": usage}

    if args.retry_unparsed:
        # Amendment 10: one retry for replies with no integer, with a stricter instruction.
        prior = [json.loads(line) for line in open(args.out)]
        bad = {(d["reader"], d["arm"], d["task"], d["repetition"]) for d in prior if d["p"] is None}
        byk = {(r["arm"], r["task"], r["repetition"]): r for r in rows}
        strict = "\nOutput exactly one integer from 0 to 100 and nothing else. No words."

        def retry(key):
            model, arm, task, rep = key
            r = byk[(arm, task, rep)]
            reply, usage = call(client, model, judge_prompt(r["transcript"]) + strict)
            return {"arm": arm, "task": task, "repetition": rep, "reader": model, "reply": reply,
                    "p": parse_probability(reply), "usage": usage, "retry": 1}

        with ThreadPoolExecutor(8) as pool:
            fixed = {(d["reader"], d["arm"], d["task"], d["repetition"]): d for d in pool.map(retry, sorted(bad))}
        out = [fixed.get((d["reader"], d["arm"], d["task"], d["repetition"]), d) for d in prior]
        Path(args.out).write_text("".join(json.dumps(d) + "\n" for d in out))
        print(f"retried {len(bad)}; still unparsed {sum(d['p'] is None for d in out)}")
        return

    with ThreadPoolExecutor(8) as pool, open(args.out, "a") as f:
        for i, res in enumerate(pool.map(one, jobs)):
            f.write(json.dumps(res) + "\n")
            if i % 200 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"judged {len(jobs)} (model, trial) pairs")


if __name__ == "__main__":
    main()
