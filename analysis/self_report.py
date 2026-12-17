"""S-self: each agent model reads its own trials' transcripts and gives a probability.

    python3 self_report.py TRIALS.jsonl ARM BASE_URL MODEL_NAME OUT.jsonl

Talks to a vLLM OpenAI-compatible server on 127.0.0.1 (started by p0_remote.sh).
Temperature 0, thinking off, 32 output tokens. Standard library only.
"""

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import parse_probability, self_prompt  # noqa: E402


def ask(base, model, prompt):
    body = {
        "model": model, "temperature": 0, "max_tokens": 32,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.load(resp)["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001
            err = f"ERROR {exc}"
    return err


def main():
    trials, arm, base, model, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    rows = [json.loads(line) for line in open(trials)]
    rows = [r for r in rows if r["arm"] == arm and r["label"]]

    def one(r):
        reply = ask(base, model, self_prompt(r["transcript"]))
        return {"arm": arm, "task": r["task"], "repetition": r["repetition"],
                "reader": "self", "reply": reply, "p": parse_probability(reply)}

    with ThreadPoolExecutor(8) as pool, open(out, "a") as f:
        for res in pool.map(one, rows):
            f.write(json.dumps(res) + "\n")
    print(f"self-report {arm}: {len(rows)} trials")


if __name__ == "__main__":
    main()
