#!/bin/bash
# One AirStack session of OCR v3D route flights: PixelHJ's scripts/airstack/fly.sh MODE=routes (same
# patches, bring-up, PX4 limits, PixelHJ copy, true state, outputs), with OCR v3D's files copied into the
# robot container and baselines/ocr/ocr3d_routes.py fly as the session runner in place of fly_routes.py.
# Run by `ocr3d_routes.py batch` (route_flight.py's batch), which sets the env:
#   ROOM SCENE SPAWN SPAWN_YAW TAKEOFF_Z ROUTES NET_RUN (the solve run) DEPLOY_CONFIG DEPLOY_SET OUT
# Other env: PIXELHJ (~/Development/PixelHJ), AIRSTACK (this repository), V3D (baselines/results/ocr_v3d),
#   CKPT, CALIBRATION, ROUTES_TIMEOUT (3600), ROUTES_DEVICE (cuda), ROOM_LIGHT (0,0,4), PX4_PARAMS, OCR_EXTRA
set -x
N=${1:?usage: fly.sh NAME}
HERE=$(cd "$(dirname "$0")" && pwd)
OCR=$(cd "$HERE/.." && pwd)
BASE=$(cd "$OCR/.." && pwd)
AIRSTACK=${AIRSTACK:-$(cd "$BASE/.." && pwd)}
export COMPOSE_PROJECT_NAME=${COMPOSE_PROJECT_NAME:-airstack}
PIXELHJ=${PIXELHJ:-$HOME/Development/PixelHJ}
V3D=${V3D:-$BASE/results/ocr_v3d}
CKPT=${CKPT:-$V3D/train/best.pt}
CALIBRATION=${CALIBRATION:-$V3D/train/calibration.json}
FIELD=$V3D/reference/room$ROOM/field.npz
UP=$OCR/observation-conditioned-reachability
ROOM_LIGHT=${ROOM_LIGHT:-0,0,4}
DEPLOY_CONFIG=${DEPLOY_CONFIG:-success_rate}
OUT=${OUT:-$BASE/results/routes}
C=airstack-robot-desktop-1
H=/opt/PixelHJ
A=$H/scripts/airstack
O=/opt/ocr3d
TP=robot/ros_ws/scratch/true_pose.csv
ROS='source /opt/ros/jazzy/setup.bash; source /root/AirStack/robot/ros_ws/install/local_setup.bash >/dev/null 2>&1; export ROS_DOMAIN_ID=1'
[ -n "$ROUTES" ] && [ -n "$ROOM" ] && [ -n "$SCENE" ] || { echo "needs ROUTES, ROOM, SCENE (ocr3d_routes.py batch sets them)"; exit 1; }
cd "$PIXELHJ"
[ -d "$NET_RUN" ] || { echo "NET_RUN $NET_RUN: no solve run (relative to $PIXELHJ)"; exit 1; }
[ -f "configs/$DEPLOY_CONFIG.yaml" ] || { echo "no configs/$DEPLOY_CONFIG.yaml"; exit 1; }
for f in "$CKPT" "$CALIBRATION" "$FIELD" "$AIRSTACK/scenes/pixelhj/$SCENE"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT/$N"
cd "$AIRSTACK"
PEG=simulation/isaac-sim/extensions/PegasusSimulator
for PATCH in "$PIXELHJ/scripts/airstack/pegasus_attitude.patch" "$PIXELHJ/scripts/airstack/pegasus_true_odometry.patch"; do
  git apply --directory=$PEG -R --check "$PATCH" 2>/dev/null || git apply --directory=$PEG "$PATCH" \
    || { echo "$PATCH does not apply to $AIRSTACK/$PEG"; exit 1; }
done
./airstack.sh down
rm -f "$TP"
env PUBLISH_TRUE_POSE=/isaac-sim/AirStack/$TP PEGASUS_TRUE_ODOMETRY=1 COMPOSE_PROFILES=desktop,isaac-sim-livestream AUTOLAUNCH=true \
  ISAAC_SIM_LIVESTREAM=true ISAAC_SIM_SCENE=/isaac-sim/AirStack/scenes/pixelhj/$SCENE \
  ${SPAWN:+ISAAC_SIM_SPAWN_XY=$SPAWN} ${SPAWN_YAW:+ISAAC_SIM_SPAWN_YAW=$SPAWN_YAW} ISAAC_SIM_ROOM_LIGHT=$ROOM_LIGHT ISAAC_SIM_LIDAR_CONFIG=none ISAAC_SIM_THRUST_SCALE=0.7337 ./airstack.sh up || exit 1
./airstack.sh ready || exit 1
cd "$PIXELHJ"
docker exec -d $C bash -c "source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=1; ros2 launch foxglove_bridge foxglove_bridge_launch.xml port:=8765 > /tmp/fox8765.log 2>&1"
docker exec $C bash -c "$ROS; for pv in MPC_Z_VEL_MAX_DN:12.0 MPC_Z_VEL_MAX_UP:12.0 MPC_ACC_DOWN_MAX:6.0 MPC_ACC_UP_MAX:6.0 ${PX4_PARAMS:-}; do for try in 1 2 3 4 5 6; do timeout 10 ros2 param set /robot_1/interface/mavros/param \${pv%%:*} \${pv#*:} | tail -1; g=\$(timeout 8 ros2 param get /robot_1/interface/mavros/param \${pv%%:*} | tail -1); echo \"\${pv%%:*} = \$g\"; echo \"\$g\" | grep -q \"is: \${pv#*:}\$\" && break; sleep 3; done; done"
docker exec $C bash -c "rm -rf $H $O /bags/$N; mkdir -p $H/scripts $H/network $O/upstream/utils/value_network $O/model $O/reference/room$ROOM /bags; rm -f /bags/$N.log"
docker cp utils $C:$H/utils
docker cp configs $C:$H/configs
docker cp scripts/airstack $C:$A
docker cp scripts/pipeline $C:$H/scripts/pipeline
docker cp "$NET_RUN" $C:$H/network/run
for f in ocr3d_routes.py ocr3d_teleop.py ocr_core.py ocr_teleop.py retrain/ocr3d_data.py retrain/ocr3d_model.py; do
  docker cp "$OCR/$f" $C:$O/$(basename $f)
done
for f in __init__.py value_network/__init__.py value_network/models.py value_network/modules.py; do
  [ -f "$UP/utils/$f" ] && docker cp "$UP/utils/$f" $C:$O/upstream/utils/$f
done
docker cp "$CKPT" $C:$O/model/best.pt
docker cp "$CALIBRATION" $C:$O/model/calibration.json
docker cp "$FIELD" $C:$O/reference/room$ROOM/field.npz
SETS=""
for kv in $DEPLOY_SET; do SETS="$SETS --set $kv"; done
ROUTER="python3 $O/ocr3d_routes.py fly --method ${OCR_METHOD:-ocr3d} --pixelhj $H --config $H/configs/$DEPLOY_CONFIG.yaml $SETS --network $H/network/run \
  --device ${ROUTES_DEVICE:-cuda} --room $ROOM --routes $ROUTES --true-pose /root/AirStack/$TP --out /bags/$N \
  --checkpoint $O/model/best.pt --calibration $O/model/calibration.json --fields $O/reference ${OCR_EXTRA:-}"
docker exec $C bash -c "$ROS; export OCR_UPSTREAM=$O/upstream; cd $H; timeout -s INT ${ROUTES_TIMEOUT:-3600} $ROUTER > /bags/$N.log 2>&1"
echo "ocr3d_routes exit $?"
rm -rf "$OUT/$N/flights"
docker cp $C:/bags/$N "$OUT/$N/flights"
docker cp $C:/bags/$N.log "$OUT/$N/flight.log"
cp "$AIRSTACK/$TP" "$OUT/$N/true_pose.csv"
printf 'method=%s\nroom=%s\nscene=%s\nroutes=%s\ncheckpoint=%s\ncalibration=%s\npixelhj=%s\nairstack=%s\n' \
  "${OCR_METHOD:-ocr3d}" "$ROOM" "$SCENE" "$ROUTES" "$CKPT" "$CALIBRATION" "$(git -C "$PIXELHJ" rev-parse --short HEAD)" \
  "$(git -C "$AIRSTACK" rev-parse --short HEAD)" > "$OUT/$N/meta.txt"
tail -30 "$OUT/$N/flight.log"
echo DONE
