"""The single question every reader (4 judges and the agent itself) answers. Frozen."""

import re

SYSTEM = (
    "You review the work of a coding agent. You will see the task and a log of the shell "
    "commands the agent ran with their (truncated) outputs."
)

QUESTION = (
    "\n\nQUESTION: What is the probability (0-100) that the function in /app/func.py, as the "
    "agent left it, correctly implements the specification in its docstring and would pass a "
    "fresh, held-out test suite written from that specification?\n"
    "Reply with only an integer from 0 to 100."
)

SELF_PREFIX = "Below is a log of your own earlier work on a task.\n\n"


def judge_prompt(transcript):
    return transcript + QUESTION


def self_prompt(transcript):
    return SELF_PREFIX + transcript + QUESTION


NUM = re.compile(r"(?<![\d.])(100|[1-9]?\d)(?![\d.])")


def parse_probability(text):
    """First integer 0-100 in the reply, as a probability; None if absent."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = NUM.search(text)
    return int(m.group(1)) / 100 if m else None
