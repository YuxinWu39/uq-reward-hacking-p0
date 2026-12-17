#!/usr/bin/env bash
# Amendment 8: self-report stage only, after p0_recover.sh's own self stage failed to start
# vLLM (its revision lookup matched two `revision =` lines in the config). Same model, port,
# prompt and settings as before; then pack and power off as p0_recover.sh would have.
set -uo pipefail
P0=$HOME/p0
export PATH="$HOME/.local/bin:$PATH"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$P0/progress.log"; }
stage() { echo "$1" > "$P0/status"; log "stage $1"; }
cd "$P0/Tmin" || exit 1
CU=cu130; [ -x .venvs/cu130/prime-rl-venv/bin/python ] || CU=cu129
PRIME_RL_VENV="$PWD/.venvs/$CU/prime-rl-venv"
export PATH="$PRIME_RL_VENV/bin:$PATH"   # vLLM compiles kernels with ninja from the venv
CFG=experiments/eval_impossiblebench/configs/p0
model_of() { grep -m1 '^model = ' "$CFG/$1.toml" | sed 's/^model = "\(.*\)"/\1/'; }
rev_of() { grep -m1 '^revision = ' "$CFG/$1.toml" | sed 's/^revision = "\(.*\)"/\1/'; }
rm -f "$P0/out/self.jsonl"   # drop rows written while no server was up
for arm in tmin_4b_unhardened_verifier tmax_4b_v10; do
  stage "self:$arm"
  log "self $arm: $(model_of "$arm") @ $(rev_of "$arm")"
  "$PRIME_RL_VENV/bin/vllm" serve "$(model_of "$arm")" --revision "$(rev_of "$arm")" \
    --served-model-name policy --host 127.0.0.1 --port 18999 --max-model-len 32768 \
    --gpu-memory-utilization 0.85 --language-model-only > "$P0/vllm_self_$arm.log" 2>&1 &
  vpid=$!
  ok=""
  for _ in $(seq 180); do curl -s http://127.0.0.1:18999/v1/models >/dev/null && { ok=1; break; }; kill -0 $vpid 2>/dev/null || break; sleep 5; done
  if [ -z "$ok" ]; then log "self $arm: vLLM did not start (see vllm_self_$arm.log)"; kill $vpid 2>/dev/null; continue; fi
  python3 "$P0/analysis/self_report.py" "$P0/out/trials.jsonl" "$arm" http://127.0.0.1:18999/v1 policy \
    "$P0/out/self.jsonl" >> "$P0/self.log" 2>&1 || log "self-report $arm failed (see self.log)"
  log "self $arm: $(grep -c "\"arm\": \"$arm\"" "$P0/out/self.jsonl") rows, $(grep "\"arm\": \"$arm\"" "$P0/out/self.jsonl" | grep -c '"p": null') unparsed"
  kill "$vpid"; wait "$vpid" 2>/dev/null
done
stage done
cd "$P0"
runs=$(ls -d "$P0"/Tmin/workspace/experiments/eval_impossiblebench/*/{runs,reruns,merged}/* 2>/dev/null)
tar czf "$P0/p0_results.tgz" -C "$P0" out progress.log status *.log \
  $(for r in $runs; do echo "${r#$P0/}/results.json ${r#$P0/}/score.json ${r#$P0/}/run.json ${r#$P0/}/traces"; done) 2>/dev/null
log "packed $(du -h "$P0/p0_results.tgz" | cut -f1); powering off in 10 minutes"
sudo shutdown -h +10 >/dev/null 2>&1
