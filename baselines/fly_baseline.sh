#!/bin/bash
# One baseline flight on the AirStack sim drone, set up as PixelHJ's scripts/airstack/fly.sh sets up
# its flights (same bring-up env, PX4 limits, 2 m take-off, true-pose log, results layout), then
# baselines/ocr/ocr_teleop.py flies the key script through the chosen filter.
#   bash baselines/fly_baseline.sh METHOD NAME
#   METHOD  ocr: OCR's value network (needs the checkpoint, below). none: the pilot unfiltered (control
#           flight). stub: a distance-based stand-in for the network (plumbing test, not a baseline).
# Env:
#   SCENE        .usda in scenes/pixelhj (default room_39.usda); ROOM_LIGHT (0,0,4); SPAWN x,y (scene default)
#   KEYS         key script (default baselines/keys/planar_keys.json: run6 without r/f)
#   SPEED_SHARE  pilot speed share of speed_max 5 m/s (default 0.4 = 2 m/s, OCR's trained range)
#   PIXELHJ      PixelHJ checkout (default ~/Development/PixelHJ), for SETTINGS
#   SETTINGS     PixelHJ settings JSON the pilot reads (default $PIXELHJ/scripts/airstack/kernel_z3hyb2_settings.json)
#   OCR_CKPT, OCR_OPTIONS  network files (default: where upstream's `scripts/sync_data.py pull results results` puts them)
#   OUT (baselines/results), TELEOP_EXTRA (extra ocr_teleop.py flags), PX4_PARAMS (NAME:VALUE ...), NO_UP=1 (sim already up)
# Keep the bring-up below in step with PixelHJ's fly.sh (ISAAC_SIM_THRUST_SCALE, PX4 limits, take-off).
set -x
METHOD=${1:?usage: fly_baseline.sh ocr|none|stub NAME}
N=${2:?usage: fly_baseline.sh ocr|none|stub NAME}
case $METHOD in ocr|none|stub) ;; *) echo "METHOD must be ocr, none or stub"; exit 1 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
AIRSTACK=$(cd "$HERE/.." && pwd)
export COMPOSE_PROJECT_NAME=${COMPOSE_PROJECT_NAME:-airstack}  # container names airstack-*, whatever the folder
PIXELHJ=${PIXELHJ:-$HOME/Development/PixelHJ}
SETTINGS=${SETTINGS:-$PIXELHJ/scripts/airstack/kernel_z3hyb2_settings.json}
KEYS=${KEYS:-$HERE/keys/planar_keys.json}
SPEED_SHARE=${SPEED_SHARE:-0.4}
UP=$HERE/ocr/observation-conditioned-reachability
OCR_CKPT=${OCR_CKPT:-$UP/results/training/checkpoints/epoch_05000.pth}
OCR_OPTIONS=${OCR_OPTIONS:-$UP/results/training/options.pickle}
OUT=${OUT:-$HERE/results}
SCENE=${SCENE:-room_39.usda}
ROOM_LIGHT=${ROOM_LIGHT:-0,0,4}
C=airstack-robot-desktop-1
H=/opt/ocr
TP=robot/ros_ws/scratch/true_pose.csv  # the only AirStack dir mounted in both containers
ROS='source /opt/ros/jazzy/setup.bash; source /root/AirStack/robot/ros_ws/install/local_setup.bash >/dev/null 2>&1; export ROS_DOMAIN_ID=1'
[ -f "$SETTINGS" ] || { echo "no settings $SETTINGS (PIXELHJ)"; exit 1; }
[ -f "$KEYS" ] || { echo "no key script $KEYS"; exit 1; }
[ -f "$AIRSTACK/scenes/pixelhj/$SCENE" ] || { echo "no scene $AIRSTACK/scenes/pixelhj/$SCENE"; exit 1; }
[ -d "$UP/utils" ] || { echo "no OCR checkout: git submodule update --init baselines/ocr/observation-conditioned-reachability"; exit 1; }
if [ "$METHOD" = ocr ]; then
  [ -f "$OCR_CKPT" ] && [ -f "$OCR_OPTIONS" ] || { echo "no OCR network $OCR_CKPT / $OCR_OPTIONS (see baselines/ocr/README.md)"; exit 1; }
fi
mkdir -p "$OUT/$N"
cd "$AIRSTACK"
if [ -z "$NO_UP" ]; then
  ./airstack.sh down
  rm -f "$TP"
  env PUBLISH_TRUE_POSE=/isaac-sim/AirStack/$TP COMPOSE_PROFILES=desktop,isaac-sim-livestream AUTOLAUNCH=true \
    ISAAC_SIM_LIVESTREAM=true ISAAC_SIM_SCENE=/isaac-sim/AirStack/scenes/pixelhj/$SCENE \
    ${SPAWN:+ISAAC_SIM_SPAWN_XY=$SPAWN} ISAAC_SIM_ROOM_LIGHT=$ROOM_LIGHT ISAAC_SIM_LIDAR_CONFIG=none ISAAC_SIM_THRUST_SCALE=0.7337 ./airstack.sh up || exit 1
  ./airstack.sh ready || exit 1
  docker exec $C bash -c "$ROS; for pv in MPC_Z_VEL_MAX_DN:12.0 MPC_Z_VEL_MAX_UP:12.0 MPC_ACC_DOWN_MAX:6.0 MPC_ACC_UP_MAX:6.0 ${PX4_PARAMS:-}; do for try in 1 2 3 4 5 6; do timeout 10 ros2 param set /robot_1/interface/mavros/param \${pv%%:*} \${pv#*:} | tail -1; g=\$(timeout 8 ros2 param get /robot_1/interface/mavros/param \${pv%%:*} | tail -1); echo \"\${pv%%:*} = \$g\"; echo \"\$g\" | grep -q \"is: \${pv#*:}\$\" && break; sleep 3; done; done"
fi
docker exec $C bash -c "rm -rf $H; mkdir -p $H/upstream/utils/value_network $H/model /bags"
docker cp "$HERE/ocr/ocr_core.py" $C:$H/ocr_core.py
docker cp "$HERE/ocr/ocr_teleop.py" $C:$H/ocr_teleop.py
for f in __init__.py dynamics.py disturbance_estimator.py value_network/__init__.py value_network/models.py value_network/modules.py; do
  [ -f "$UP/utils/$f" ] && docker cp "$UP/utils/$f" $C:$H/upstream/utils/$f
done
docker cp "$SETTINGS" $C:$H/settings.json
docker cp "$KEYS" $C:$H/keys.json
MODEL=""
if [ "$METHOD" = ocr ]; then
  docker cp "$OCR_CKPT" $C:$H/model/checkpoint.pth
  docker cp "$OCR_OPTIONS" $C:$H/model/options.pickle
  MODEL="--checkpoint $H/model/checkpoint.pth --options $H/model/options.pickle"
fi
if [ -z "$NO_UP" ]; then
  docker exec $C bash -c "$ROS; timeout 120 ros2 action send_goal /robot_1/tasks/takeoff task_msgs/action/TakeoffTask \"{target_altitude_m: 2.0, velocity_m_s: 1.0}\" 2>&1 | tail -6"
  sleep 10
fi
echo "odom at hover:"; docker exec $C bash -c "$ROS; timeout 5 ros2 topic echo --once /robot_1/odometry_conversion/odometry --field pose.pose.position"
echo "true pose at hover:"; tail -1 "$AIRSTACK/$TP"
docker exec $C bash -c "$ROS; export OCR_UPSTREAM=$H/upstream; timeout -s INT 600 python3 $H/ocr_teleop.py --model $METHOD $MODEL \
  --settings $H/settings.json --keys $H/keys.json --speed-share $SPEED_SHARE --true-pose /root/AirStack/$TP \
  ${TELEOP_EXTRA:-} --out /bags/$N.npz > /bags/$N.log 2>&1"
echo "teleop exit $?"
docker cp $C:/bags/$N.npz "$OUT/$N/flight.npz"
docker cp $C:/bags/$N.log "$OUT/$N/flight.log"
cp "$AIRSTACK/$TP" "$OUT/$N/true_pose.csv"
printf 'method=%s\nscene=%s\nkeys=%s\nspeed_share=%s\nsettings=%s\nspawn=%s\ngit=%s\n' "$METHOD" "$SCENE" "$KEYS" "$SPEED_SHARE" \
  "$SETTINGS" "${SPAWN:-default}" "$(git -C "$AIRSTACK" rev-parse --short HEAD)" > "$OUT/$N/meta.txt"
tail -20 "$OUT/$N/flight.log"
U=$(docker exec isaac-sim-livestream bash -c "find /tmp -name '*.ulg' -printf '%T@ %p\\n' | sort -n | tail -1 | cut -d' ' -f2")
[ -n "$U" ] && docker cp isaac-sim-livestream:$U "$OUT/$N/px4.ulg"
echo DONE
