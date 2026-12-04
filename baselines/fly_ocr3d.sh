#!/bin/bash
# One OCR v3D flight (or its unfiltered control) on the AirStack sim drone: the bring-up of
# fly_baseline.sh / PixelHJ's fly.sh, with the Ouster OS0 lidar (ISAAC_SIM_LIDAR_CONFIG=ouster_os0,
# near range 0.3 m as the network's training scans), then baselines/ocr/ocr3d_teleop.py flies PixelHJ's
# key script on PixelHJ's governed dynamics through OCR's filter.
#   bash baselines/fly_ocr3d.sh METHOD NAME
#   METHOD  ocr: the OCR v3D network (train_ocr3d.py) + calibration. none: the pilot's nominal unfiltered.
# Env:
#   ROOM         validation room seed (39, 182, 55; default 39): scene room_<ROOM>.usda, reference of that room
#   ROOM_LIGHT (0,0,4); SPAWN x,y (scene default)
#   KEYS         key script (default $PIXELHJ/scripts/airstack/run6_keys.json); SPEED_SHARE (default 1.0 = 5 m/s)
#   PIXELHJ      PixelHJ checkout (default ~/Development/PixelHJ): dynamics, pilot, settings, GT value
#   SETTINGS     (default $PIXELHJ/scripts/airstack/kernel_z3hyb2_settings.json)
#   V3D          OCR v3D results (default baselines/results/ocr_v3d): reference/room<ROOM>/reference.npz,
#                train/best.pt, train/calibration.json (CKPT, CALIBRATION override the last two)
#   LIDAR (ouster_os0), LIDAR_MIN_RANGE (0.3)
#   OUT (baselines/results), TELEOP_EXTRA, PX4_PARAMS (NAME:VALUE ...), NO_UP=1 (sim already up with the OS0)
#   TRUE_STATE   1 (default): the sim of PixelHJ's fly.sh (8ed23b0 on): pegasus_attitude.patch (Pegasus no longer
#                tilts the attitude PX4 gets by ~2 deg, the cause of the ~0.9 m slide at take-off) and
#                PEGASUS_TRUE_ODOMETRY=1 (PX4's EKF2 fuses only the simulator's true pose and velocity, so
#                odometry is the true state); the node takes off itself to TAKEOFF_Z (2.0 m, room frame) as
#                PixelHJ's filtered_teleop.py does, since AirStack's take-off task cannot arm under true
#                odometry. 0: the sim as before 2026-12-04 (the first 18 OCR v3D / control
#                flights), patches left as they are.
set -x
METHOD=${1:?usage: fly_ocr3d.sh ocr|none NAME}
N=${2:?usage: fly_ocr3d.sh ocr|none NAME}
case $METHOD in ocr|none) ;; *) echo "METHOD must be ocr or none"; exit 1 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
AIRSTACK=$(cd "$HERE/.." && pwd)
export COMPOSE_PROJECT_NAME=${COMPOSE_PROJECT_NAME:-airstack}
PIXELHJ=${PIXELHJ:-$HOME/Development/PixelHJ}
SETTINGS=${SETTINGS:-$PIXELHJ/scripts/airstack/kernel_z3hyb2_settings.json}
KEYS=${KEYS:-$PIXELHJ/scripts/airstack/run6_keys.json}
SPEED_SHARE=${SPEED_SHARE:-1.0}
ROOM=${ROOM:-39}
SCENE=room_$ROOM.usda
ROOM_LIGHT=${ROOM_LIGHT:-0,0,4}
V3D=${V3D:-$HERE/results/ocr_v3d}
REFERENCE=$V3D/reference/room$ROOM/reference.npz
CKPT=${CKPT:-$V3D/train/best.pt}
CALIBRATION=${CALIBRATION:-$V3D/train/calibration.json}
LIDAR=${LIDAR:-ouster_os0}
LIDAR_MIN_RANGE=${LIDAR_MIN_RANGE:-0.3}
UP=$HERE/ocr/observation-conditioned-reachability
OUT=${OUT:-$HERE/results}
C=airstack-robot-desktop-1
H=/opt/ocr3d
P=/opt/PixelHJ
TP=robot/ros_ws/scratch/true_pose.csv
ROS='source /opt/ros/jazzy/setup.bash; source /root/AirStack/robot/ros_ws/install/local_setup.bash >/dev/null 2>&1; export ROS_DOMAIN_ID=1'
for f in "$SETTINGS" "$KEYS" "$REFERENCE" "$AIRSTACK/scenes/pixelhj/$SCENE"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
if [ "$METHOD" = ocr ]; then
  for f in "$CKPT" "$CALIBRATION"; do [ -f "$f" ] || { echo "missing $f (baselines/ocr/README.md, OCR v3D)"; exit 1; }; done
fi
TRUE_STATE=${TRUE_STATE:-1}
case $TRUE_STATE in 0|1) ;; *) echo "TRUE_STATE must be 0 or 1"; exit 1 ;; esac
mkdir -p "$OUT/$N"
cd "$AIRSTACK"
if [ "$TRUE_STATE" = 1 ]; then  # as PixelHJ's fly.sh: each patch applied once, skipped when present
  PEG=simulation/isaac-sim/extensions/PegasusSimulator
  for PATCH in "$PIXELHJ/scripts/airstack/pegasus_attitude.patch" "$PIXELHJ/scripts/airstack/pegasus_true_odometry.patch"; do
    [ -f "$PATCH" ] || { echo "missing $PATCH (PixelHJ dev 8ed23b0 or later)"; exit 1; }
    git apply --directory=$PEG -R --check "$PATCH" 2>/dev/null || git apply --directory=$PEG "$PATCH" \
      || { echo "$PATCH does not apply to $AIRSTACK/$PEG"; exit 1; }
  done
fi
if [ -z "$NO_UP" ]; then
  ./airstack.sh down
  rm -f "$TP"
  env PUBLISH_TRUE_POSE=/isaac-sim/AirStack/$TP PEGASUS_TRUE_ODOMETRY=$TRUE_STATE COMPOSE_PROFILES=desktop,isaac-sim-livestream AUTOLAUNCH=true \
    ISAAC_SIM_LIVESTREAM=true ISAAC_SIM_SCENE=/isaac-sim/AirStack/scenes/pixelhj/$SCENE \
    ${SPAWN:+ISAAC_SIM_SPAWN_XY=$SPAWN} ISAAC_SIM_ROOM_LIGHT=$ROOM_LIGHT ISAAC_SIM_THRUST_SCALE=1.1336 \
    ISAAC_SIM_LIDAR_CONFIG=$LIDAR ISAAC_SIM_LIDAR_MIN_RANGE=$LIDAR_MIN_RANGE ./airstack.sh up || exit 1
  ./airstack.sh ready || exit 1
  docker exec $C bash -c "$ROS; for pv in MPC_Z_VEL_MAX_DN:12.0 MPC_Z_VEL_MAX_UP:12.0 MPC_ACC_DOWN_MAX:6.0 MPC_ACC_UP_MAX:6.0 ${PX4_PARAMS:-}; do for try in 1 2 3 4 5 6; do timeout 10 ros2 param set /robot_1/interface/mavros/param \${pv%%:*} \${pv#*:} | tail -1; g=\$(timeout 8 ros2 param get /robot_1/interface/mavros/param \${pv%%:*} | tail -1); echo \"\${pv%%:*} = \$g\"; echo \"\$g\" | grep -q \"is: \${pv#*:}\$\" && break; sleep 3; done; done"
fi
docker exec $C bash -c "rm -rf $H $P; mkdir -p $H/upstream/utils/value_network $H/model $P/scripts $P/room /bags"
for f in ocr/ocr3d_teleop.py ocr/ocr_core.py ocr/ocr_teleop.py ocr/retrain/ocr3d_data.py ocr/retrain/ocr3d_model.py; do
  docker cp "$HERE/$f" $C:$H/$(basename $f)
done
for f in __init__.py value_network/__init__.py value_network/models.py value_network/modules.py; do
  [ -f "$UP/utils/$f" ] && docker cp "$UP/utils/$f" $C:$H/upstream/utils/$f
done
docker cp "$PIXELHJ/utils" $C:$P/utils
docker cp "$PIXELHJ/configs" $C:$P/configs
docker cp "$PIXELHJ/scripts/airstack" $C:$P/scripts/airstack
docker cp "$REFERENCE" $C:$P/room/reference.npz
docker cp "$SETTINGS" $C:$H/settings.json
docker cp "$KEYS" $C:$H/keys.json
MODEL=""
if [ "$METHOD" = ocr ]; then
  docker cp "$CKPT" $C:$H/model/best.pt
  docker cp "$CALIBRATION" $C:$H/model/calibration.json
  MODEL="--checkpoint $H/model/best.pt --calibration $H/model/calibration.json"
fi
STATE_ARGS=""
if [ "$TRUE_STATE" = 1 ]; then
  # as PixelHJ's fly.sh: the node takes off itself (AirStack's take-off task cannot arm under true odometry)
  STATE_ARGS="--true-frame --takeoff-z ${TAKEOFF_Z:-2.0}"
elif [ -z "$NO_UP" ]; then
  docker exec $C bash -c "$ROS; timeout 120 ros2 action send_goal /robot_1/tasks/takeoff task_msgs/action/TakeoffTask \"{target_altitude_m: 2.0, velocity_m_s: 1.0}\" 2>&1 | tail -6"
  sleep 10
fi
echo "odom at hover:"; docker exec $C bash -c "$ROS; timeout 5 ros2 topic echo --once /robot_1/odometry_conversion/odometry --field pose.pose.position"
echo "true pose at hover:"; tail -1 "$AIRSTACK/$TP"
docker exec $C bash -c "$ROS; export OCR_UPSTREAM=$H/upstream; timeout -s INT 600 python3 $H/ocr3d_teleop.py --model $METHOD $MODEL \
  --pixelhj $P --settings $H/settings.json --reference $P/room/reference.npz --keys $H/keys.json \
  --speed-share $SPEED_SHARE --true-pose /root/AirStack/$TP $STATE_ARGS ${TELEOP_EXTRA:-} --out /bags/$N.npz > /bags/$N.log 2>&1"
echo "teleop exit $?"
docker cp $C:/bags/$N.npz "$OUT/$N/flight.npz"
docker cp $C:/bags/$N.log "$OUT/$N/flight.log"
cp "$AIRSTACK/$TP" "$OUT/$N/true_pose.csv"
printf 'method=%s3d\nroom=%s\nscene=%s\nkeys=%s\nspeed_share=%s\nsettings=%s\nlidar=%s min_range %s\ncheckpoint=%s\ncalibration=%s\nspawn=%s\ntrue_state=%s\ngit=%s\n' \
  "$METHOD" "$ROOM" "$SCENE" "$KEYS" "$SPEED_SHARE" "$SETTINGS" "$LIDAR" "$LIDAR_MIN_RANGE" "$CKPT" "$CALIBRATION" \
  "${SPAWN:-default}" "$TRUE_STATE" "$(git -C "$AIRSTACK" rev-parse --short HEAD)" > "$OUT/$N/meta.txt"
tail -20 "$OUT/$N/flight.log"
U=$(docker exec isaac-sim-livestream bash -c "find /tmp -name '*.ulg' -printf '%T@ %p\\n' | sort -n | tail -1 | cut -d' ' -f2")
[ -n "$U" ] && docker cp isaac-sim-livestream:$U "$OUT/$N/px4.ulg"
echo DONE
