#!/bin/bash
# One AirStack session of camera route flights (camera_routes.py): PixelHJ's scripts/airstack/fly.sh
# MODE=routes (same patches, bring-up, PX4 limits, PixelHJ copy, true state, outputs), with
# baselines/ocr/depth's files copied into the robot container and camera_routes.py fly as the session
# runner in place of fly_routes.py. Run by `camera_routes.py batch` (route_flight.py's batch), which sets:
#   ROOM SCENE SPAWN SPAWN_YAW TAKEOFF_Z ROUTES NET_RUN DEPLOY_CONFIG DEPLOY_SET OUT CAM_METHOD
# Other env: PIXELHJ (~/Development/PixelHJ), AIRSTACK (this repository), CKPT, CALIBRATION
#   (baselines/results/ocr_depth/train/...), ROUTES_TIMEOUT (3600), ROUTES_DEVICE (cuda), ROOM_LIGHT (0,0,4),
#   PX4_PARAMS, CAM_EXTRA (more camera_routes.py fly flags)
set -x
N=${1:?usage: fly.sh NAME}
HERE=$(cd "$(dirname "$0")" && pwd)
DEPTH=$(cd "$HERE/.." && pwd)
OCR=$(cd "$DEPTH/.." && pwd)
BASE=$(cd "$OCR/.." && pwd)
AIRSTACK=${AIRSTACK:-$(cd "$BASE/.." && pwd)}
export COMPOSE_PROJECT_NAME=${COMPOSE_PROJECT_NAME:-airstack}
PIXELHJ=${PIXELHJ:-$HOME/Development/PixelHJ}
CKPT=${CKPT:-$BASE/results/ocr_depth/train/best.pt}
CALIBRATION=${CALIBRATION:-$BASE/results/ocr_depth/train/calibration.json}
METHOD=${CAM_METHOD:?camera_routes.py batch sets CAM_METHOD}
UP=$OCR/observation-conditioned-reachability
ROOM_LIGHT=${ROOM_LIGHT:-0,0,4}
DEPLOY_CONFIG=${DEPLOY_CONFIG:-success_rate}
OUT=${OUT:-$BASE/results/ocr_depth/routes}
C=airstack-robot-desktop-1
H=/opt/PixelHJ
A=$H/scripts/airstack
O=/opt/ocr_depth
TP=robot/ros_ws/scratch/true_pose.csv
ROS='source /opt/ros/jazzy/setup.bash; source /root/AirStack/robot/ros_ws/install/local_setup.bash >/dev/null 2>&1; export ROS_DOMAIN_ID=1'
[ -n "$ROUTES" ] && [ -n "$ROOM" ] && [ -n "$SCENE" ] || { echo "needs ROUTES, ROOM, SCENE (camera_routes.py batch sets them)"; exit 1; }
cd "$PIXELHJ"
[ -d "$NET_RUN" ] || { echo "NET_RUN $NET_RUN: no solve run (relative to $PIXELHJ)"; exit 1; }
[ -f "configs/$DEPLOY_CONFIG.yaml" ] || { echo "no configs/$DEPLOY_CONFIG.yaml"; exit 1; }
NEED="$AIRSTACK/scenes/pixelhj/$SCENE"
[ "$METHOD" = ocr_depth ] && NEED="$NEED $CKPT $CALIBRATION"
for f in $NEED; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT/$N"
cd "$AIRSTACK"
PEG=simulation/isaac-sim/extensions/PegasusSimulator
# H3's pegasus_odometry_noise.patch (NOISE_PATCH) applies on top of the true-odometry patch; once it is applied
# the true-odometry patch no longer reverse-checks, so it counts as present. The noise is forced off below.
NOISE_PATCH=${NOISE_PATCH:-$HOME/Development/PixelHJ/scripts/airstack/pegasus_odometry_noise.patch}
for PATCH in "$PIXELHJ/scripts/airstack/pegasus_attitude.patch" "$PIXELHJ/scripts/airstack/pegasus_true_odometry.patch"; do
  case "$PATCH" in *true_odometry*) [ -f "$NOISE_PATCH" ] && git apply --directory=$PEG -R --check "$NOISE_PATCH" 2>/dev/null && continue;; esac
  git apply --directory=$PEG -R --check "$PATCH" 2>/dev/null || git apply --directory=$PEG "$PATCH" \
    || { echo "$PATCH does not apply to $AIRSTACK/$PEG"; exit 1; }
done
./airstack.sh down
rm -f "$TP"
env PUBLISH_TRUE_POSE=/isaac-sim/AirStack/$TP PEGASUS_TRUE_ODOMETRY=1 PEGASUS_ODOM_NOISE_P=0 PEGASUS_ODOM_NOISE_V=0 COMPOSE_PROFILES=desktop,isaac-sim-livestream AUTOLAUNCH=true \
  ISAAC_SIM_LIVESTREAM=true ISAAC_SIM_SCENE=/isaac-sim/AirStack/scenes/pixelhj/$SCENE \
  ${SPAWN:+ISAAC_SIM_SPAWN_XY=$SPAWN} ${SPAWN_YAW:+ISAAC_SIM_SPAWN_YAW=$SPAWN_YAW} ISAAC_SIM_ROOM_LIGHT=$ROOM_LIGHT ISAAC_SIM_THRUST_SCALE=1.1336 ./airstack.sh up || exit 1
./airstack.sh ready || exit 1
cd "$PIXELHJ"
docker exec -d $C bash -c "source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=1; ros2 launch foxglove_bridge foxglove_bridge_launch.xml port:=8765 > /tmp/fox8765.log 2>&1"
docker exec $C bash -c "$ROS; for pv in MPC_Z_VEL_MAX_DN:12.0 MPC_Z_VEL_MAX_UP:12.0 MPC_ACC_DOWN_MAX:6.0 MPC_ACC_UP_MAX:6.0 ${PX4_PARAMS:-}; do for try in 1 2 3 4 5 6; do timeout 10 ros2 param set /robot_1/interface/mavros/param \${pv%%:*} \${pv#*:} | tail -1; g=\$(timeout 8 ros2 param get /robot_1/interface/mavros/param \${pv%%:*} | tail -1); echo \"\${pv%%:*} = \$g\"; echo \"\$g\" | grep -q \"is: \${pv#*:}\$\" && break; sleep 3; done; done"
docker exec $C bash -c "rm -rf $H $O /bags/$N; mkdir -p $H/scripts $H/network $O/depth $O/retrain $O/upstream/utils/value_network $O/model /bags; rm -f /bags/$N.log"
docker cp utils $C:$H/utils
docker cp configs $C:$H/configs
docker cp scripts/airstack $C:$A
docker cp scripts/pipeline $C:$H/scripts/pipeline
docker cp "$NET_RUN" $C:$H/network/run
for f in camera_routes.py ocrd.py ocrd_filter.py scene.py; do docker cp "$DEPTH/$f" $C:$O/depth/$f; done
docker cp "$OCR/ocr3d_routes.py" $C:$O/ocr3d_routes.py
docker cp "$OCR/retrain/ocr3d_model.py" $C:$O/retrain/ocr3d_model.py
for f in __init__.py dynamics.py disturbance_estimator.py value_network/__init__.py value_network/models.py value_network/modules.py; do
  [ -f "$UP/utils/$f" ] && docker cp "$UP/utils/$f" $C:$O/upstream/utils/$f
done
if [ "$METHOD" = ocr_depth ]; then
  docker cp "$CKPT" $C:$O/model/best.pt
  docker cp "$CALIBRATION" $C:$O/model/calibration.json
fi
SETS=""
for kv in $DEPLOY_SET; do SETS="$SETS --set $kv"; done
ROUTER="python3 $O/depth/camera_routes.py fly --method $METHOD --pixelhj $H --config $H/configs/$DEPLOY_CONFIG.yaml $SETS --network $H/network/run \
  --device ${ROUTES_DEVICE:-cuda} --room $ROOM --routes $ROUTES --true-pose /root/AirStack/$TP --out /bags/$N \
  --checkpoint $O/model/best.pt --calibration $O/model/calibration.json ${CAM_EXTRA:-}"
docker exec $C bash -c "$ROS; export OCR_UPSTREAM=$O/upstream; cd $H; timeout -s INT ${ROUTES_TIMEOUT:-3600} $ROUTER > /bags/$N.log 2>&1"
echo "camera_routes exit $?"
rm -rf "$OUT/$N/flights"
docker cp $C:/bags/$N "$OUT/$N/flights"
docker cp $C:/bags/$N.log "$OUT/$N/flight.log"
cp "$AIRSTACK/$TP" "$OUT/$N/true_pose.csv"
printf 'method=%s\nroom=%s\nscene=%s\nroutes=%s\ncheckpoint=%s\ncalibration=%s\nextra=%s\npixelhj=%s\nairstack=%s\n' \
  "$METHOD" "$ROOM" "$SCENE" "$ROUTES" "$CKPT" "$CALIBRATION" "${CAM_EXTRA:-}" "${PIXELHJ_REV:-$(git -C "$PIXELHJ" rev-parse --short HEAD)}" \
  "$(git -C "$AIRSTACK" rev-parse --short HEAD)" > "$OUT/$N/meta.txt"
tail -30 "$OUT/$N/flight.log"
echo DONE
