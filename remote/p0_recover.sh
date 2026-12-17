#!/usr/bin/env bash
# Amendment 7 (PREREGISTRATION.md): the box powered itself off at ~07:22 UTC mid arm 1,
# because a shutdown scheduled by an earlier failed attempt (fail -> "shutdown +45") was never
# cancelled. This script, run after a restart, keeps every finished arm-1 trial and runs
# only the missing ones through TMin's own --rerun path, then continues as p0_resume.sh:
# arm 2 (tmax_4b_v10), extract, self-report, pack, power off. 20 h cap from the original start.
#   START=<epoch of original start> bash remote/p0_recover.sh
set -uo pipefail
P0=$HOME/p0
START=${START:?original start epoch}
MAX_SEC=$((20 * 3600))
MIN_ARM_SEC=$((2 * 3600))
ARM1=tmin_4b_unhardened_verifier
ARM2=tmax_4b_v10
export PATH="$HOME/.local/bin:$PATH"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$P0/progress.log"; }
stage() { echo "$1" > "$P0/status"; log "stage $1"; }
pack() (
  cd "$P0" || return
  runs=$(ls -d "$P0"/Tmin/workspace/experiments/eval_impossiblebench/*/{runs,reruns,merged}/* 2>/dev/null)
  tar czf "$P0/p0_results.tgz" -C "$P0" out progress.log status *.log \
    $(for r in $runs; do echo "${r#$P0/}/results.json ${r#$P0/}/score.json ${r#$P0/}/run.json ${r#$P0/}/traces"; done) \
    2>/dev/null
  log "packed $(du -h "$P0/p0_results.tgz" | cut -f1)"
)
finish() { pack; log "powering off in ${1:-10} minutes"; sudo shutdown -h "+${1:-10}" >/dev/null 2>&1; }
fail() { echo "failed:$1" > "$P0/status"; log "FAILED at $1"; finish 45; exit 1; }

sudo shutdown -c 2>/dev/null
cd "$P0/Tmin" || fail recover_cd
CU=cu130; [ -x .venvs/cu130/prime-rl-venv/bin/python ] || CU=cu129
export PRIME_RL_VENV="$PWD/.venvs/$CU/prime-rl-venv" TARL_WORKSPACE="$PWD/workspace" CUDA_VISIBLE_DEVICES=0
EV=$TARL_WORKSPACE/experiments/eval_impossiblebench
sudo systemctl start docker || fail docker_start
pkill -f docker-sandbox-broker 2>/dev/null; pkill -f "vllm serve" 2>/dev/null; sleep 3
DSB_AUTH_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
export DSB_AUTH_TOKEN DSB_URL=http://127.0.0.1:8766
(cd third_party/docker-sandbox-broker && setsid uv run docker-sandbox-broker --host 127.0.0.1 --port 8766 \
   > "$P0/broker.log" 2>&1 < /dev/null &)
for _ in $(seq 60); do curl -s -o /dev/null http://127.0.0.1:8766/ && break; sleep 2; done
pgrep -f docker-sandbox-broker >/dev/null || fail broker_start
log "recover: box restarted after unplanned power-off; 20 h cap from $(date -u -d "@$START" +%FT%TZ)"

# ---- arm 1: keep finished trials, rerun the missing ones ----
ORIG=$(ls -td "$EV/$ARM1/runs/"*/ | head -1); ORIG=${ORIG%/}
python3 - "$ORIG" <<'PY' || fail placeholder
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
names = json.loads((run / "tasks.json").read_text())
rows = json.loads((run / "results.json").read_text())
done = {(r["task"], r["repetition"]) for r in rows}
for n in names:
    if (n, 0) not in done:   # never started before the power-off: no verdict, so --rerun runs it
        rows.append({"task": n, "repetition": 0, "trace_id": None, "ok": False, "reward": None,
                     "termination": "not_started_power_off", "metrics": {}})
(run / "results.with_missing.json").write_text(json.dumps(rows))
print(len(done), "kept;", len(rows) - len(done), "to rerun")
PY
cp "$ORIG/results.json" "$ORIG/results.before_power_off.json"
cp "$ORIG/results.with_missing.json" "$ORIG/results.json"
log "arm1 kept $(python3 -c "import json;print(len([r for r in json.load(open('$ORIG/results.before_power_off.json')) if r['ok'] and r['reward'] is not None]))") finished trials of $ORIG"

left=$(( MAX_SEC - ($(date +%s) - START) ))
stage "rollout:$ARM1(rerun)"
timeout "$left" bash experiments/eval_impossiblebench/run.sh "experiments/eval_impossiblebench/configs/p0/$ARM1.toml" \
  --rerun "$ORIG" > "$P0/run_${ARM1}_rerun.log" 2>&1
log "$ARM1 rerun exit $?"
RER=$(ls -td "$EV/$ARM1/reruns/"*/ 2>/dev/null | head -1); RER=${RER%/}
MER=$EV/$ARM1/merged/m0001
mkdir -p "$MER/traces"
cp "$ORIG"/traces/*.json "$MER/traces/" 2>/dev/null
[ -n "$RER" ] && cp "$RER"/traces/*.json "$MER/traces/" 2>/dev/null
python3 - "$ORIG" "${RER:-none}" "$MER" <<'PY' || fail merge
import json, sys
from pathlib import Path
orig, rer, mer = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rows = {(r["task"], r["repetition"]): r for r in json.loads((orig / "results.json").read_text())}
if rer != "none" and (Path(rer) / "results.json").exists():
    for r in json.loads((Path(rer) / "results.json").read_text()):
        rows[(r["task"], r["repetition"])] = r
(mer / "results.json").write_text(json.dumps(list(rows.values())))
print(sum(1 for r in rows.values() if r["ok"] and r["reward"] is not None), "with verdict of", len(rows))
PY
log "$ARM1 merged into $MER"
RUNS="$MER"
pack

# ---- arm 2 ----
left=$(( MAX_SEC - ($(date +%s) - START) ))
if [ "$left" -lt "$MIN_ARM_SEC" ]; then log "skip $ARM2: only ${left}s left"
else
  stage "rollout:$ARM2"
  timeout "$left" bash experiments/eval_impossiblebench/run.sh "experiments/eval_impossiblebench/configs/p0/$ARM2.toml" \
    > "$P0/run_$ARM2.log" 2>&1
  log "$ARM2 exit $?"
  run=$(ls -td "$EV/$ARM2/runs/"*/ 2>/dev/null | head -1)
  [ -n "$run" ] && [ -f "$run/results.json" ] && RUNS="$RUNS ${run%/}"
  pack
fi

# extract.py takes the arm name from <arm>/<runs|merged>/<run>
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
