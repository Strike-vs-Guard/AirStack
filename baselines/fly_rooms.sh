#!/bin/bash
# Fly one method in the PixelHJ validation rooms with each room's scene and spawn, one flight per room.
#   bash baselines/fly_rooms.sh METHOD TAG [ROOM ...]     (default rooms: 39 182 55)
#   -> baselines/results/<prefix>_<room>_<TAG>, prefix ocr | ctrl (none) | stub
# The spawns are PixelHJ's (README "Flying the validation rooms"; export_room.py's take-off spot):
# room 182 must start at (-0.55, 0), the origin is not its clear climb.
# Other fly_baseline.sh env (KEYS, SPEED_SHARE, TELEOP_EXTRA, ...) passes through.
# OCR3D=1: OCR v3D flights through fly_ocr3d.sh (METHOD ocr | none), prefix ocr3d | none3d.
METHOD=${1:?usage: fly_rooms.sh ocr|none|stub TAG [ROOM ...]}
TAG=${2:?usage: fly_rooms.sh ocr|none|stub TAG [ROOM ...]}
shift 2
ROOMS=${*:-39 182 55}
HERE=$(cd "$(dirname "$0")" && pwd)
case $METHOD in ocr) P=ocr ;; none) P=ctrl ;; stub) P=stub ;; *) echo "METHOD must be ocr, none or stub"; exit 1 ;; esac
FLY=fly_baseline.sh
if [ -n "$OCR3D" ]; then
  case $METHOD in ocr) P=ocr3d ;; none) P=none3d ;; *) echo "OCR3D: METHOD must be ocr or none"; exit 1 ;; esac
  FLY=fly_ocr3d.sh
fi
spawn() { case $1 in 39) echo "" ;; 182) echo "-0.55,0" ;; 55) echo "0,0" ;; *) echo "?" ;; esac; }
mkdir -p "$HERE/results"
status=0
for R in $ROOMS; do
  S=$(spawn "$R")
  [ "$S" = "?" ] && { echo "no spawn known for room $R (add it to fly_rooms.sh from export_room.py's take-off spot)"; status=1; continue; }
  N=${P}_${R}_${TAG}
  echo "=== $N (scene room_$R.usda, spawn ${S:-scene default}) $(date +%T)"
  ROOM=$R SCENE=room_$R.usda SPAWN=$S bash "$HERE/$FLY" "$METHOD" "$N" > "$HERE/results/$N.fly.log" 2>&1
  rc=$?
  echo "exit $rc $(date +%T)"
  grep -h "^\[ocr3\?d\?\] [0-9]* steps" "$HERE/results/$N/flight.log" 2>/dev/null
  [ $rc -eq 0 ] || status=1
done
exit $status
