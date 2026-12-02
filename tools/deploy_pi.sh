#!/usr/bin/env bash
# Deploy a committed ref, including older releases that used the flat source tree.
# tools/deploy_pi.sh [--dry-run] [REF]
set -euo pipefail
shopt -s nullglob
PI=${MEDUSA_PI:-172.20.10.2}
DEST=Medusa_QNX-bench
DRY=0
if [[ ${1:-} == --dry-run ]]; then DRY=1; shift; fi
REF=${1:-HEAD}
cd "$(dirname "$0")/.."
SHA=$(git rev-parse --short "$REF")
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git archive "$SHA" | tar -x -C "$TMP"
cd "$TMP"

# Keep the installed entry points where the Pi's boot hook and process monitor expect them.
if [[ -d apps/pi ]]; then
  cp apps/pi/*.py apps/pi/start_{medusa,uart}.sh .
  assets=models
  firmware=hardware/arduino
else
  cp pi/start_{medusa,uart}.sh .
  assets=qnx
  firmware=arduino
fi
files=(*.py medusa/*.py start_medusa.sh start_uart.sh
       "$assets"/*.tflite "$assets"/*.onnx "$assets"/cascades/*.xml)
echo "ref $REF = $SHA, ${#files[@]} files -> $PI:$DEST"
if (( DRY )); then printf '  %s\n' "${files[@]}"; exit 0; fi

STAMP=$(date +%Y%m%d-%H%M%S)
ssh -o BatchMode=yes "qnxuser@$PI" "cp -R $DEST $DEST.bak-$STAMP" </dev/null
echo "Pi backup: ~/$DEST.bak-$STAMP"
tar -cf - "${files[@]}" | ssh -o BatchMode=yes "qnxuser@$PI" \
  "cd $DEST && tar -xf - && chmod +x start_medusa.sh start_uart.sh && ./start_medusa.sh && echo $SHA > DEPLOYED_REF"
echo "Deployed $SHA. Firmware for this ref: $firmware/medusa_controller"
echo '  firmware_dir=$(mktemp -d)'
echo "  git archive $SHA $firmware | tar -x -C \"\$firmware_dir\""
echo "  arduino-cli compile --upload -p \"\$(arduino-cli board list | awk '/UNO Q/{print \$1; exit}')\" --fqbn arduino:zephyr:unoq \"\$firmware_dir/$firmware/medusa_controller\""
echo "Then press the turret's D2 button once to arm."
