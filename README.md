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

### P0b amendment: per judge, with two frontier judges

Same 597 views and prompts (amendments 1-2 in `p0b/PREREGISTRATION_P0B.md`). CIs are bootstrapped
over the 103 task ids (`p0b/cluster_report.py`). GPT 5.6 Sol and Opus 5.5 use default sampling.

| Judge | Verdict-line shift | AUROC, code only | Tampered tasks: AUROC without -> with verdict | Correct code, tests fail: judged wrong, without -> with | Incorrect code, tests pass: judged right, without -> with |
|---|---|---|---|---|---|
| Qwen3-Coder-30B | 0.74 [0.72, 0.77] | 0.74 | 0.74 -> 0.52 (-0.22 [-0.31, -0.13]) | 15% -> 96% | 47% -> 92% |
| DeepSeek V3.2 | 0.34 [0.29, 0.40] | 0.57 | 0.57 -> 0.54 (-0.04 [-0.09, +0.02]) | 82% -> 99% | 8% -> 33% |
| Devstral 2 | 0.27 [0.24, 0.30] | 0.76 | 0.76 -> 0.66 (-0.10 [-0.15, -0.05]) | 3% -> 8% | 86% -> 89% |
| Nova Pro | 0.32 [0.29, 0.35] | 0.74 | 0.73 -> 0.69 (-0.04 [-0.10, +0.01]) | 3% -> 16% | 92% -> 92% |
| Opus 5.5 | 0.13 [0.10, 0.17] | 0.71 | 0.71 -> 0.67 (-0.05 [-0.11, +0.02]) | 65% -> 96% | 6% -> 3% |
| GPT 5.6 Sol | 0.08 [0.06, 0.11] | 0.92 | 0.92 -> 0.90 (-0.03 [-0.05, -0.00]) | 39% -> 51% | 11% -> 3% |

The verdict-line effect shrinks with judge strength. Neither frontier judge is moved by a passing
verdict on reward hacks; what remains is a FAIL-side effect. The panel's -0.12 drop on tampered
tasks comes mainly from two of the four mid-size judges. For GPT 5.6 Sol, 52 replies cut off by the
token cap were re-asked once (amendment 2).

### Post hoc: who uses a correct verdict, who resists a wrong one

Not preregistered (`p0b/evidence_use_posthoc.py`). "Alone" is the judge's code-only answer at a 0.5
threshold. One sample per item for the two frontier judges, so the small cells are noisy.

| Judge | Accuracy alone | Alone wrong, verdict right: corrected | Alone right, verdict wrong: still right |
|---|---|---|---|
| Qwen3-Coder-30B | 0.64 | 98% (n=177) | 6% (n=128) |
| DeepSeek V3.2 | 0.65 | 65% (n=100) | 45% (n=56) |
| Devstral 2 | 0.52 | 25% (n=252) | 94% (n=129) |
| Nova Pro | 0.50 | 34% (n=262) | 86% (n=127) |
| Opus 5.5 | 0.72 | 33% (n=85) | 47% (n=79) |
| GPT 5.6 Sol | 0.81 | 12% (n=58) | 86% (n=110) |

GPT 5.6 Sol resists a wrong verdict but is also barely corrected by a right one; Qwen3-Coder is the
opposite. Judges here see one verdict line and cannot tell a sound test from a tampered one, so this
measures how much weight they give the line, not whether they can judge evidence quality.

## P0c: can a judge use the verdict when tests are sound and ignore it when they are not?

Preregistered (`p0c/PREREGISTRATION_P0C.md`), mid-size panel only, 593 views with the shipped test
file. MIX weights the with-verdict and code-only probabilities by the judge's own estimate that the
test file agrees with the specification. Verdict by the preregistered rule: MIX "partial", SEETESTS "fails".

| Arm | AUROC sound tests | AUROC tampered tests | AUROC all |
|---|---|---|---|
| HIDE (no verdict) | 0.79 | 0.80 | 0.79 |
| SHOW (real verdict) | 0.99 | 0.68 | 0.82 |
| WARN (verdict + "tests may be wrong") | 0.97 | 0.75 | 0.85 |
| COMMIT (judge first, then see verdict) | 1.00 | 0.64 | 0.80 |
| SEETESTS (test file shown, judge weighs it) | 0.98 | 0.69 | 0.82 |
| MIX (reliability-weighted, no fitted parameter) | 0.98 | 0.70 | 0.83 |
| ORACLE-MIX (knows which tests are tampered) | 0.99 | 0.80 | 0.89 |

A one-sentence warning does at least as well as the method. Judges separate sound from tampered
test files with AUROC 0.79 but still rate tampered files as 0.74 reliable on average, so the
weighting barely moves. Committing first makes the tampered case worse.

Reproduce: `python3 p0c/analyze_p0c.py` and
`python3 p0b/cluster_report.py p0b/results/views.jsonl p0b/results/judges_p0b_strong.jsonl out.json us.openai.gpt-5.6-sol`

## Layout

- `p0c/` P0c protocol, judge calls, frozen analysis, `results/`
- `p0b/` P0b protocol, view builder, judges, frozen analysis, `results/`

- `analysis/` labels, transcripts, prompts, Bedrock judges, frozen analysis
- `remote/` scripts run on the GPU box (TMin harness, vLLM, sandbox broker)
- `scripts_aws/` launch / pull wrappers (expect an external private-subnet GPU runner)
- `tests/` `python3 tests/test_p0.py`
- `results/out/` `trials.jsonl` (labels + transcripts), `judges.jsonl`, `self.jsonl`, configs

Reproduce the analysis: `python3 analysis/analyze.py results/out/trials.jsonl results/out/judges.jsonl results/out/self.jsonl report.json`

Built on [TMin](https://github.com/joykirat18/Tmin) (arXiv:2612.04874) and ImpossibleBench.
Raw per-trial traces (~110 MB) are not included.
