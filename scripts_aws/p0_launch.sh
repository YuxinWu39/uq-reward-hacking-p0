#!/usr/bin/env bash
# P0 launcher. Needs AWS credentials for account <ACCOUNT_ID> in the environment.
# Uses an external hardened GPU runner (newest Ubuntu 24.04 DLAMI patched on first
# boot, private subnet, no public IP, no key pair, IMDSv2, SSM only, 443-only egress):
# launch a FRESH box, wait for patching, upload this folder, start remote/p0_remote.sh detached.
set -euo pipefail
REGION=${REGION:-us-east-1}
export REGION
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
RUNNER=${RUNNER:-<GPU_RUNNER_DIR>}
SSH="$RUNNER/ssh_gpu.sh"

echo "caller: $(aws sts get-caller-identity --query '[Account,Arn]' --output text)"
DIRTY=$(git -C "$ROOT" status --porcelain -- PREREGISTRATION.md analysis remote)
[ -z "$DIRTY" ] || { echo "protocol files are not committed:"; echo "$DIRTY"; exit 1; }

INST=$(cat "$HERE/.p0_instance" 2>/dev/null || true)
if [ -n "$INST" ]; then
  state=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$INST" \
            --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo absent)
  echo "previous box $INST: $state"
  [ "$state" = running ] || INST=""
fi
if [ -z "$INST" ]; then
  INST=$("$RUNNER/launch_gpu.sh")
  echo "$INST" > "$HERE/.p0_instance"
  "$RUNNER/wait_patched.sh" "$INST"
fi
aws ec2 describe-instances --region "$REGION" --instance-ids "$INST" \
  --query 'Reservations[0].Instances[0].[InstanceType,PublicIpAddress,MetadataOptions.HttpTokens,ImageId]' --output text

PROBE=$("$SSH" "$INST" 'cat ~/p0/status 2>/dev/null || echo none')
echo "box status: $PROBE"
case $PROBE in none|failed:*) ;; *) echo "a run is already in progress on $INST"; exit 0 ;; esac

cd "$ROOT"
COPYFILE_DISABLE=1 tar cf - --no-xattrs PREREGISTRATION.md analysis remote \
  | "$SSH" "$INST" 'mkdir -p ~/p0 && tar xf - -C ~/p0 && rm -f ~/p0/status'
"$SSH" "$INST" 'cd ~/p0 && setsid nohup bash remote/p0_remote.sh > p0_remote.out 2>&1 < /dev/null & sleep 30; tail -5 ~/p0/progress.log'
echo "Launched on $INST. Check with $HERE/p0_pull.sh"
