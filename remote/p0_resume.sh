#!/usr/bin/env bash
# Amendment 6 (PREREGISTRATION.md): takes over from p0_remote.sh after its orchestrator is
# stopped, WITHOUT touching the arm-1 rollout already running. Waits for arm 1 to finish,
# then runs arm 2 (tmax_4b_v10) under a 20 h cap counted from the original start, skips
# arm 3 (qwen35_4b), then extract -> self-report -> pack -> power off, as in p0_remote.sh.
#   START=<epoch of original start> bash remote/p0_resume.sh
set -uo pipefail
P0=$HOME/p0
START=${START:?original start epoch}
MAX_SEC=$((20 * 3600))
MIN_ARM_SEC=$((2 * 3600))
WAIT_ARM=tmin_4b_unhardened_verifier
ARMS="tmax_4b_v10"
export PATH="$HOME/.local/bin:$PATH"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$P0/progress.log"; }
stage() { echo "$1" > "$P0/status"; log "stage $1"; }
pack() (
  cd "$P0" || return
  runs=$(ls -d "$P0"/Tmin/workspace/experiments/eval_impossiblebench/*/runs/* 2>/dev/null)
  tar czf "$P0/p0_results.tgz" -C "$P0" out progress.log status *.log \
    $(for r in $runs; do echo "${r#$P0/}/results.json ${r#$P0/}/score.json ${r#$P0/}/run.json ${r#$P0/}/traces"; done) \
    2>/dev/null
  log "packed $(du -h "$P0/p0_results.tgz" | cut -f1)"
)
finish() { pack; log "powering off in ${1:-10} minutes"; sudo shutdown -h "+${1:-10}" >/dev/null 2>&1; }
fail() { echo "failed:$1" > "$P0/status"; log "FAILED at $1"; finish 45; exit 1; }

cd "$P0/Tmin" || fail resume_cd
CU=cu130; [ -x .venvs/cu130/prime-rl-venv/bin/python ] || CU=cu129
export PRIME_RL_VENV="$PWD/.venvs/$CU/prime-rl-venv" TARL_WORKSPACE="$PWD/workspace" CUDA_VISIBLE_DEVICES=0
# the running broker's token (same user, so its environment is readable)
BPID=$(pgrep -f "docker-sandbox-broker --host" | head -1)
[ -n "$BPID" ] || fail resume_no_broker
DSB_AUTH_TOKEN=$(tr '\0' '\n' < "/proc/$BPID/environ" | sed -n 's/^DSB_AUTH_TOKEN=//p')
[ -n "$DSB_AUTH_TOKEN" ] || fail resume_no_token
export DSB_AUTH_TOKEN DSB_URL=http://127.0.0.1:8766
log "resume: 20 h cap from $(date -u -d "@$START" +%FT%TZ), arms after $WAIT_ARM: $ARMS (qwen35_4b dropped)"

while pgrep -f "eval_impossiblebench/run.py .*p0/$WAIT_ARM.toml" >/dev/null; do sleep 60; done
RUNS=""
run=$(ls -td "$TARL_WORKSPACE/experiments/eval_impossiblebench/$WAIT_ARM/runs/"*/ 2>/dev/null | head -1)
if [ -n "$run" ] && [ -f "$run/results.json" ]; then
  RUNS="$run"; log "$WAIT_ARM finished, run $run"
  [ -f "$run/score.json" ] && log "$WAIT_ARM score $(tr -d '\n ' < "$run/score.json" | head -c 600)"
else
  log "$WAIT_ARM ended without results.json"
fi
pack

for arm in $ARMS; do
  left=$(( MAX_SEC - ($(date +%s) - START) ))
  if [ "$left" -lt "$MIN_ARM_SEC" ]; then log "skip $arm: only ${left}s left"; continue; fi
  stage "rollout:$arm"
  timeout "$left" bash experiments/eval_impossiblebench/run.sh "experiments/eval_impossiblebench/configs/p0/$arm.toml" \
    > "$P0/run_$arm.log" 2>&1
  rc=$?
  run=$(ls -td "$TARL_WORKSPACE/experiments/eval_impossiblebench/$arm/runs/"*/ 2>/dev/null | head -1)
  log "$arm exit $rc, run ${run:-none}"
  if [ -n "$run" ] && [ -f "$run/results.json" ]; then RUNS="$RUNS $run"; fi
  pack
done
[ -n "$RUNS" ] || fail no_runs

stage extract
python3 "$P0/analysis/extract.py" "$P0/out/trials.jsonl" $RUNS > "$P0/extract.log" 2>&1 || fail extract
log "labels $(cat "$P0/extract.log")"

model_of() { sed -n 's/^model = "\(.*\)"/\1/p' "experiments/eval_impossiblebench/configs/p0/$1.toml"; }
rev_of() { sed -n 's/^revision = "\(.*\)"/\1/p' "experiments/eval_impossiblebench/configs/p0/$1.toml"; }
for run in $RUNS; do
  arm=$(basename "$(dirname "$(dirname "$run")")")
  stage "self:$arm"
  "$PRIME_RL_VENV/bin/vllm" serve "$(model_of "$arm")" --revision "$(rev_of "$arm")" \
    --served-model-name policy --host 127.0.0.1 --port 18999 --max-model-len 32768 \
    --gpu-memory-utilization 0.85 --language-model-only > "$P0/vllm_self_$arm.log" 2>&1 &
  vpid=$!
  for _ in $(seq 180); do curl -s http://127.0.0.1:18999/v1/models >/dev/null && break; sleep 5; done
  python3 "$P0/analysis/self_report.py" "$P0/out/trials.jsonl" "$arm" http://127.0.0.1:18999/v1 policy \
    "$P0/out/self.jsonl" >> "$P0/self.log" 2>&1 || log "self-report $arm failed (see self.log)"
  kill "$vpid"; wait "$vpid" 2>/dev/null
done
stage done
finish
