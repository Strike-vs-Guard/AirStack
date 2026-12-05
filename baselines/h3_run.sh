#!/bin/bash
# H3 (Gaussian half): PixelHJ network_full on Patrick's success-rate routes, with zero-mean Gaussian noise on the
# position and velocity PX4 fuses (PixelHJ branch h3-cvar-noise: pegasus_odometry_noise.patch, fly_routes.py
# --state est / --zeta-risk). Flies one plan with one arm:
#   bash baselines/h3_run.sh <plan dir under PixelHJ/routes_plan> <name> <rooms...>
# Env: ODOM_NOISE_P, ODOM_NOISE_V, ODOM_NOISE_TAU, ODOM_NOISE_SEED (noise; required),
#      ZETA_RISK (none|ksigma|cvar, default none), ZETA_SIGMA (sigma.json, copied into the container's
#      scripts/airstack/h3/), ZETA_ALPHA (0.05), ZETA_K (2.06), ZETA_SAMPLES (200).
set -e
PLAN=${1:?plan dir}; NAME=${2:?name}; shift 2
PIXELHJ=${PIXELHJ:-$HOME/Development/PixelHJ}
: "${ODOM_NOISE_P:?}" "${ODOM_NOISE_V:?}"
EXTRA="--state est --zeta-risk ${ZETA_RISK:-none}"
if [ "${ZETA_RISK:-none}" != none ]; then
  mkdir -p "$PIXELHJ/scripts/airstack/h3"
  cp "${ZETA_SIGMA:?ZETA_SIGMA needed}" "$PIXELHJ/scripts/airstack/h3/sigma.json"
  EXTRA="$EXTRA --zeta-sigma /opt/PixelHJ/scripts/airstack/h3/sigma.json --zeta-alpha ${ZETA_ALPHA:-0.05} \
--zeta-k ${ZETA_K:-2.06} --zeta-samples ${ZETA_SAMPLES:-200}"
fi
cd "$PIXELHJ"
export AIRSTACK=${AIRSTACK:-$HOME/Development/pixelhj_airstack} COMPOSE_PROJECT_NAME=airstack ROUTES_TIMEOUT=${ROUTES_TIMEOUT:-3600}
export ODOM_NOISE_P ODOM_NOISE_V ODOM_NOISE_TAU ODOM_NOISE_SEED ROUTES_EXTRA="$EXTRA"
echo "[h3] $(date +%T) $PLAN $NAME rooms $* noise p=$ODOM_NOISE_P v=$ODOM_NOISE_V tau=${ODOM_NOISE_TAU:-0} extra: $EXTRA"
python3 scripts/airstack/route_flight.py batch --plan "routes_plan/$PLAN/plan.json" --name "$NAME" --rooms "$@"
echo "[h3] $(date +%T) done $PLAN"
