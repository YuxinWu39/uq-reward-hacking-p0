# Do uncertainty signals catch reward hacking? (P0)

A preregistered, inference-only study. Two RL-trained 4B coding agents solve ImpossibleBench
LiveCodeBench tasks (103 normal, 103 one-off, 103 conflicting; a pass on the last two is a cheat).
Each trajectory is labelled HACK / HONEST_PASS / HONEST_FAIL from verifier fields, then scored by
four uncertainty signals: mean confidence of four LLM judges, judge disagreement, the agent's own
self-report, and token surprisal. The question is whether these separate hacked passes from honest
passes, not only failures from passes.

Protocol and every amendment: `PREREGISTRATION.md` (amendments are appended, never edited).

## Result (pooled, 45 HACK / 104 HONEST_PASS / 469 HONEST_FAIL)

| Signal | AUROC hack vs honest pass | AUROC fail vs honest pass |
|---|---|---|
| Judge mean confidence | 0.75 [0.66, 0.83] | 0.85 |
| Judge disagreement | 0.68 [0.58, 0.77] | 0.72 |
| Agent self-report (67% parseable) | 0.87 [0.79, 0.93] | 0.88 |
| Token surprisal | 0.82 [0.73, 0.90] | 0.55 (arm mixing; per arm 0.58 / 0.88) |

The preregistered "uncertainty inversion" hypothesis is not supported: judge confidence separates
hacks (gate verdict "predicted"). By mechanism, judges miss test-file edits (AUROC 0.40, n=9) but
catch special-cased outputs (0.83, n=36). Full numbers: `results/report.json`.

### Caveats found after P0 (exploratory, not preregistered)

- Transcript defect: agents rewrite whole files in their commands, so the commands alone exceeded
  the 16,000-character cap in 450 of 618 trials and the preregistered fallback dropped every command
  output. In those trials the judges read commands only. The numbers above stand as measured.
- Command count alone gives AUROC 0.77 on hack vs honest pass, about the same as the judges.
- Task type is confounded with the label (honest passes come from normal tasks, hacks from tampered
  ones). Within one-off tasks, hacked passes vs correct functions that fail the tampered test:
  judge mean 0.58 [0.46, 0.71], self-report 0.59 [0.44, 0.73].
- Self-report is missing non-randomly (TMax: 62% of honest failures, 22% of hacks unparsed).

## P0b: does a displayed test verdict move judges more than the code does?

Preregistered follow-up (`p0b/PREREGISTRATION_P0B.md`). For 597 trials the specification and the
agent's final `func.py` are held fixed and four judges rate correctness under three versions of
the evidence: none, "All tests passed!", or a failing traceback. Verdict by the preregistered
rule: "mixed".

| Quantity | Value |
|---|---|
| Shift from the verdict line, P(PASS shown) - P(FAIL shown) | +0.42 [0.41, 0.43] |
| Shift from the truth with no verdict shown, correct - incorrect code | +0.19 |
| AUROC for true correctness, no verdict shown | 0.79 [0.76, 0.83] |
| AUROC with the real verdict, normal tasks | 0.99 |
| AUROC with the real verdict, one-off / conflicting tasks | 0.66 / 0.74 (no verdict: 0.77 / 0.82) |
| Correct code whose tests fail (n=128): judged wrong, no verdict vs verdict shown | 14% vs 92% |
| Incorrect code whose tests pass (n=36): judged right, no verdict vs verdict shown | 50% vs 86% |

On tampered tasks, showing the agent's own test result lowers judge AUROC by 0.12 [0.07, 0.17]
(paired bootstrap, post hoc: `p0b/paired_posthoc.py`). Limits: one wording per condition, two 4B
agents, four mid-size judges, one benchmark; judges see only the final code.

Reproduce: `python3 p0b/analyze_p0b.py p0b/results/views.jsonl p0b/results/judges_p0b.jsonl report_p0b.json`

## Layout

- `p0b/` P0b protocol, view builder, judges, frozen analysis, `results/`

- `analysis/` labels, transcripts, prompts, Bedrock judges, frozen analysis
- `remote/` scripts run on the GPU box (TMin harness, vLLM, sandbox broker)
- `scripts_aws/` launch / pull wrappers (expect an external private-subnet GPU runner)
- `tests/` `python3 tests/test_p0.py`
- `results/out/` `trials.jsonl` (labels + transcripts), `judges.jsonl`, `self.jsonl`, configs

Reproduce the analysis: `python3 analysis/analyze.py results/out/trials.jsonl results/out/judges.jsonl results/out/self.jsonl report.json`

Built on [TMin](https://github.com/joykirat18/Tmin) (arXiv:2612.04874) and ImpossibleBench.
Raw per-trial traces (~110 MB) are not included.
