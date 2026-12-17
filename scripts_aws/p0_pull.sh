#!/usr/bin/env bash
# P0: show progress; once the job has ended, copy ~/p0/p0_results.tgz into results/ and
# TERMINATE the single-use box. Safe to run repeatedly.
set -euo pipefail
REGION=${REGION:-us-east-1}
export REGION
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
RUNNER=${RUNNER:-<GPU_RUNNER_DIR>}
SSH="$RUNNER/ssh_gpu.sh"
INST=${1:-$(cat "$HERE/.p0_instance")}

state=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INST" \
          --query 'Reservations[0].Instances[0].State.Name' --output text)
echo "$INST: $state"
if [ "$state" = stopped ]; then          # the job ended and the box powered itself off
  aws ec2 start-instances --region "$REGION" --instance-ids "$INST" >/dev/null
  aws ec2 wait instance-running --region "$REGION" --instance-ids "$INST"
fi
until aws ssm describe-instance-information --region "$REGION" --filters "Key=InstanceIds,Values=$INST" \
        --query 'InstanceInformationList[0].PingStatus' --output text | grep -q Online; do
  echo "waiting for SSM..."; sleep 15
done
STATUS=$("$SSH" "$INST" 'cat ~/p0/status 2>/dev/null || echo none')
echo "status: $STATUS"
"$SSH" "$INST" 'tail -8 ~/p0/progress.log; for f in ~/p0/run_*.log; do [ -f "$f" ] && echo "$(basename $f): $(grep -c "\"task\"" $f) trials done"; done' || true
case $STATUS in
  done|failed:*) ;;
  *) echo "still running; nothing copied."; exit 0 ;;
esac
"$SSH" "$INST" 'sudo shutdown -c 2>/dev/null; true'
mkdir -p "$ROOT/results"
"$SSH" "$INST" 'cat ~/p0/p0_results.tgz' > "$ROOT/results/p0_results.tgz"
tar xzf "$ROOT/results/p0_results.tgz" -C "$ROOT/results"
N=$(wc -l < "$ROOT/results/out/trials.jsonl" 2>/dev/null | tr -d ' ' || echo 0)
echo "copied; trials.jsonl has ${N:-0} rows"
if [ "${N:-0}" -gt 0 ] || [ "${TERMINATE:-0}" = 1 ]; then
  aws ec2 terminate-instances --region "$REGION" --instance-ids "$INST" \
    --query 'TerminatingInstances[0].CurrentState.Name' --output text
  rm -f "$HERE/.p0_instance"
else
  aws ec2 stop-instances --region "$REGION" --instance-ids "$INST" --query 'StoppingInstances[0].CurrentState.Name' --output text
  echo "no trials extracted: box only STOPPED to keep its data. Inspect, then TERMINATE=1 $0"
fi
