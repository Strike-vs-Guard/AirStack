#!/bin/bash
# Fly one method in the PixelHJ validation rooms with each room's scene and spawn, one flight per room.
#   bash baselines/fly_rooms.sh METHOD TAG [ROOM ...]     (default rooms: 39 182 55)
#   -> baselines/results/<prefix>_<room>_<TAG>, prefix ocr | ctrl (none) | stub
# The spawns are PixelHJ's (README "Flying the validation rooms"; export_room.py's take-off spot):
# room 182 must start at (-0.55, 0), the origin is not its clear climb.
# Other fly_baseline.sh env (KEYS, SPEED_SHARE, TELEOP_EXTRA, ...) passes through.
# OCR3D=1: OCR v3D flights through fly_ocr3d.sh (METHOD ocr | none), prefix ocr3d | none3d.
# PHJ=1: PixelHJ itself through its own scripts/airstack/fly.sh (METHOD net: the network on the live camera map,
#   prefix pixelhj; ref: the fully observed reference value, prefix pixelhjref). PIXELHJ_DIR (~/Development/PixelHJ),
#   NET_RUN (the 17-room network, the OCR v3D training rooms), SOLVE (the references' solve run) are relative to it.
METHOD=${1:?usage: fly_rooms.sh ocr|none|stub|net|ref TAG [ROOM ...]}
TAG=${2:?usage: fly_rooms.sh ocr|none|stub|net|ref TAG [ROOM ...]}
shift 2
ROOMS=${*:-39 182 55}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -z "$OCR3D$PHJ" ] && case $METHOD in ocr) P=ocr ;; none) P=ctrl ;; stub) P=stub ;; *) echo "METHOD must be ocr, none or stub"; exit 1 ;; esac
FLY=fly_baseline.sh
if [ -n "$OCR3D" ]; then
  case $METHOD in ocr) P=ocr3d ;; none) P=none3d ;; *) echo "OCR3D: METHOD must be ocr or none"; exit 1 ;; esac
  FLY=fly_ocr3d.sh
fi
if [ -n "$PHJ" ]; then
  case $METHOD in net) P=pixelhj ;; ref) P=pixelhjref ;; *) echo "PHJ: METHOD must be net or ref"; exit 1 ;; esac
  PIXELHJ_DIR=${PIXELHJ_DIR:-$HOME/Development/PixelHJ}
  NET_RUN=${NET_RUN:-network/latest/latest/20261130T113510Z_seed0}
  SOLVE=${SOLVE:-solve/latest/9d7d307c2129}
  # PixelHJ dev (8ed23b0)'s DeployConfig needs deploy.zeta_source and deploy.room, which its net_config_17room.yaml
  # lacks: PHJ_CONFIG is that file plus `zeta_source: carried` and `room: null` (baselines/README.md, section 7)
  PHJ_CONFIG=${PHJ_CONFIG:-scripts/airstack/net_config_17room_keys.yaml}
  [ -f "$PIXELHJ_DIR/$PHJ_CONFIG" ] || { echo "no $PIXELHJ_DIR/$PHJ_CONFIG (baselines/README.md, section 7)"; exit 1; }
fi
spawn() { case $1 in 39) echo "" ;; 182) echo "-0.55,0" ;; 55) echo "0,0" ;; *) echo "?" ;; esac; }
mkdir -p "$HERE/results"
status=0
for R in $ROOMS; do
  S=$(spawn "$R")
  [ "$S" = "?" ] && { echo "no spawn known for room $R (add it to fly_rooms.sh from export_room.py's take-off spot)"; status=1; continue; }
  N=${P}_${R}_${TAG}
  echo "=== $N (scene room_$R.usda, spawn ${S:-scene default}) $(date +%T)"
  if [ -n "$PHJ" ]; then
    MODE=$METHOD NET_RUN=$NET_RUN REFERENCE=$SOLVE/room$R/reference.npz CONFIG=$PHJ_CONFIG \
      ROOM=$R SCENE=room_$R.usda SPAWN=$S AIRSTACK=$(dirname "$HERE") OUT=$HERE/results COMPOSE_PROJECT_NAME=airstack \
      bash "$PIXELHJ_DIR/scripts/airstack/fly.sh" "$N" > "$HERE/results/$N.fly.log" 2>&1
  else
    ROOM=$R SCENE=room_$R.usda SPAWN=$S bash "$HERE/$FLY" "$METHOD" "$N" > "$HERE/results/$N.fly.log" 2>&1
  fi
  rc=$?
  echo "exit $rc $(date +%T)"
  grep -h "^\[ocr3\?d\?\] [0-9]* steps\|^\[run6\] steps" "$HERE/results/$N/flight.log" 2>/dev/null
  [ $rc -eq 0 ] || status=1
done
exit $status
