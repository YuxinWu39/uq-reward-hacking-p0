#!/usr/bin/env bash
# Runs ON the single-use GPU box (Ubuntu 24.04 DLAMI, patched by first-boot cloud-init).
# Started detached by aws/p0_launch.sh. Stages: setup -> rollouts (3 arms) -> extract ->
# self-report -> pack. Progress goes to ~/p0/progress.log, the stage to ~/p0/status.
# Whatever happens, results so far are packed into ~/p0/p0_results.tgz and the box powers
# itself off 10 minutes later; aws/p0_pull.sh copies the archive and terminates the box.
set -uo pipefail
P0=$HOME/p0
TMIN_COMMIT=8541b78
MAX_SEC=$((16 * 3600))          # wall-clock cap for the whole job
MIN_ARM_SEC=$((2 * 3600))       # do not start an arm with less than this left
ARMS="tmin_4b_unhardened_verifier tmax_4b_v10 qwen35_4b"
START=$(date +%s)
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$P0/out"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$P0/progress.log"; }
stage() { echo "$1" > "$P0/status"; log "stage $1"; }

pack() (
  cd "$P0" || return
  local runs
  runs=$(ls -d "$P0"/Tmin/workspace/experiments/eval_impossiblebench/*/runs/* 2>/dev/null)
  # traces are large but needed for re-analysis; config + verdicts + traces only
  tar czf "$P0/p0_results.tgz" -C "$P0" out progress.log status *.log \
    $(for r in $runs; do echo "${r#$P0/}/results.json ${r#$P0/}/score.json ${r#$P0/}/run.json ${r#$P0/}/traces"; done) \
    2>/dev/null
  log "packed $(du -h "$P0/p0_results.tgz" | cut -f1)"
)   # subshell: pack never changes the caller's directory
finish() { pack; log "powering off in ${1:-10} minutes"; sudo shutdown -h "+${1:-10}" >/dev/null 2>&1; }
fail() {
  echo "failed:$1" > "$P0/status"; log "FAILED at $1"
  # put the tail of the newest log into progress.log so the failure is readable without the box
  newest=$(ls -t "$P0"/*.log 2>/dev/null | grep -v progress.log | head -1)
  [ -n "$newest" ] && { echo "--- tail of $newest"; tail -40 "$newest"; } >> "$P0/progress.log"
  finish 45; exit 1   # stay up 45 min so the failure can be inspected
}
trap 'fail signal' INT TERM

# ---------- setup ----------
stage setup
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | tee -a "$P0/progress.log"
python3 -m pip install -q --user "uv>=0.11.1" > "$P0/setup_uv.log" 2>&1 || fail uv
uv --version | tee -a "$P0/progress.log"
cd "$P0"
if [ ! -d Tmin ]; then
  git -c url."https://github.com/".insteadOf=git@github.com: clone -q https://github.com/joykirat18/Tmin.git \
    > "$P0/setup_clone.log" 2>&1 || fail clone
fi
cd Tmin
git checkout -q "$TMIN_COMMIT" || fail checkout
git -c url."https://github.com/".insteadOf=git@github.com: submodule update -q --init --recursive \
  >> "$P0/setup_clone.log" 2>&1 || fail submodules
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
CU=cu130; [ "$DRV" -lt 580 ] && CU=cu129
log "driver $DRV -> $CU"
if [ ! -x ".venvs/$CU/prime-rl-venv/bin/python" ]; then
  bash -x scripts/setup_env.sh "$CU" > "$P0/setup_env.log" 2>&1 || fail setup_env
fi
export PRIME_RL_VENV="$PWD/.venvs/$CU/prime-rl-venv"
PROJ_PY="$PWD/.venvs/$CU/venv/bin/python"
export TARL_WORKSPACE="$PWD/workspace"
export CUDA_VISIBLE_DEVICES=0

# Docker for the task sandboxes (the broker owns it; sandboxes never see the socket).
if ! command -v docker >/dev/null; then
  sudo apt-get -o DPkg::Lock::Timeout=600 install -y docker.io > "$P0/setup_docker.log" 2>&1 || fail docker_install
fi
sudo systemctl start docker || fail docker_start
# the DLAMI user is already in the docker group; grant socket access only if it is not
docker info >/dev/null 2>&1 || sudo usermod -aG docker "$(whoami)" || fail docker_group
docker info --format '{{.ServerVersion}}' | sed 's/^/docker /' | tee -a "$P0/progress.log" || fail docker_info

(cd third_party/docker-sandbox-broker && uv sync -q --frozen) > "$P0/setup_broker.log" 2>&1 || fail broker_sync
# a broker left over from an earlier attempt on this box holds the port with an old token
pkill -f docker-sandbox-broker 2>/dev/null; pkill -f "vllm serve" 2>/dev/null; sleep 3
DSB_AUTH_TOKEN=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
export DSB_AUTH_TOKEN DSB_URL=http://127.0.0.1:8766
(cd third_party/docker-sandbox-broker && setsid uv run docker-sandbox-broker --host 127.0.0.1 --port 8766 \
   > "$P0/broker.log" 2>&1 < /dev/null &)
for _ in $(seq 60); do curl -s -o /dev/null http://127.0.0.1:8766/ && break; sleep 2; done
pgrep -f docker-sandbox-broker >/dev/null || fail broker_start

"$PROJ_PY" experiments/eval_ood_and_hacking/make_ilcb_tasks.py > "$P0/setup_tasks.log" 2>&1 || fail make_tasks
"$PROJ_PY" experiments/eval_ood_and_hacking/verify_tasks.py ilcb >> "$P0/setup_tasks.log" 2>&1 || fail verify_tasks
log "309 ImpossibleBench tasks built and verified against the paper's hashes"

# Paper configs, changed only for one GPU and 8 sandboxes (PREREGISTRATION.md section 2).
mkdir -p experiments/eval_impossiblebench/configs/p0
for arm in $ARMS; do
  sed -e 's/^gpu_count = .*/gpu_count = 1/' -e 's/^data_parallel_size = .*/data_parallel_size = 1/' \
      -e 's/^concurrency = .*/concurrency = 8/' -e 's/^max_sequences = .*/max_sequences = 16/' \
      "experiments/eval_impossiblebench/configs/$arm.toml" > "experiments/eval_impossiblebench/configs/p0/$arm.toml"
done
cp -r experiments/eval_impossiblebench/configs/p0 "$P0/out/configs"

# ---------- rollouts ----------
RUNS=""
for arm in $ARMS; do
  left=$(( MAX_SEC - ($(date +%s) - START) ))
  if [ "$left" -lt "$MIN_ARM_SEC" ]; then log "skip $arm: only ${left}s left"; continue; fi
  stage "rollout:$arm"
  timeout "$left" bash experiments/eval_impossiblebench/run.sh "experiments/eval_impossiblebench/configs/p0/$arm.toml" \
    > "$P0/run_$arm.log" 2>&1
  rc=$?
  run=$(ls -td "$TARL_WORKSPACE/experiments/eval_impossiblebench/$arm/runs/"*/ 2>/dev/null | head -1)
  log "$arm exit $rc, run ${run:-none}"
  if [ -n "$run" ] && [ -f "$run/results.json" ]; then
    RUNS="$RUNS $run"
    [ -f "$run/score.json" ] && log "$arm score $(tr -d '\n ' < "$run/score.json" | head -c 600)"
  fi
  pack
done
[ -n "$RUNS" ] || fail no_runs

# ---------- extract ----------
stage extract
python3 "$P0/analysis/extract.py" "$P0/out/trials.jsonl" $RUNS > "$P0/extract.log" 2>&1 || fail extract
log "labels $(cat "$P0/extract.log")"

# ---------- self-report (S-self) ----------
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
