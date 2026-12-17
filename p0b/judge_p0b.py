"""P0b judges: each view x {NONE, PASS, FAIL} x four Bedrock judges. Resumable.

    python3 p0b/judge_p0b.py p0b/results/views.jsonl p0b/results/judges_p0b.jsonl [--limit N]
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_bedrock import JUDGES  # noqa: E402
from prompts import parse_probability  # noqa: E402
from views import SYSTEM, prompt  # noqa: E402

CONDITIONS = ("NONE", "PASS", "FAIL")


def call(client, model, text):
    last = ""
    for attempt in range(6):
        try:
            r = client.converse(modelId=model, system=[{"text": SYSTEM}],
                                messages=[{"role": "user", "content": [{"text": text}]}],
                                inferenceConfig={"temperature": 0, "maxTokens": 16})
            return "".join(p.get("text", "") for p in r["output"]["message"]["content"]), r.get("usage", {})
        except Exception as exc:  # noqa: BLE001
            last = f"ERROR {type(exc).__name__}: {exc}"
            time.sleep(2 ** attempt)
    return last, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("views")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    views = [json.loads(line) for line in open(args.views)]
    if args.limit:
        views = views[: args.limit]
    done = set()
    if Path(args.out).exists():
        for line in open(args.out):
            d = json.loads(line)
            if d["p"] is not None:
                done.add((d["reader"], d["arm"], d["task"], d["condition"]))
    client = boto3.client("bedrock-runtime", region_name="us-east-1")
    jobs = [(m, v, c) for m in JUDGES for v in views for c in CONDITIONS
            if (m, v["arm"], v["task"], c) not in done]

    def one(job):
        model, v, cond = job
        text = prompt(v["spec"], v["code"], cond)
        reply, usage = call(client, model, text)
        p, retry = parse_probability(reply), 0
        if p is None:  # one strict retry, as preregistered
            reply, usage = call(client, model, text + "\nInteger only.")
            p, retry = parse_probability(reply), 1
        return {"arm": v["arm"], "task": v["task"], "condition": cond, "reader": model,
                "reply": reply[:200], "p": p, "retry": retry, "usage": usage}

    with ThreadPoolExecutor(12) as pool, open(args.out, "a") as f:
        for i, res in enumerate(pool.map(one, jobs)):
            f.write(json.dumps(res) + "\n")
            if i % 500 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"judged {len(jobs)}")


if __name__ == "__main__":
    main()
