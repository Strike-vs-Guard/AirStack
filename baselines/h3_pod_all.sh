#!/bin/bash
# H3 on the OSMO pod: the four arms one after another (sigma.json from the calibration flights).
cd /root/AirStack
N="ODOM_NOISE_P=0.10 ODOM_NOISE_V=0.2 ODOM_NOISE_TAU=0.5 ODOM_NOISE_SEED=1"
S=/root/AirStack/baselines/sigma.json
export PIXELHJ=/root/PixelHJ AIRSTACK=/root/AirStack
env $N bash baselines/h3_run.sh h3_none h3none 182 39 55 > /root/h3_logs/arm_none.log 2>&1
env $N ZETA_RISK=cvar ZETA_ALPHA=0.05 ZETA_SIGMA=$S bash baselines/h3_run.sh h3_cvar h3cvar 182 39 55 > /root/h3_logs/arm_cvar.log 2>&1
env $N ZETA_RISK=ksigma ZETA_K=2.06 ZETA_SIGMA=$S bash baselines/h3_run.sh h3_ksig h3ksig 182 39 55 > /root/h3_logs/arm_ksig.log 2>&1
# noise-free reference on the same hardware: Patrick's protocol unchanged (true state, no noise)
cd /root/PixelHJ && env COMPOSE_PROJECT_NAME=airstack ROUTES_TIMEOUT=3600 python3 scripts/airstack/route_flight.py batch \
  --plan routes_plan/h3_nonoise/plan.json --name h3ref --rooms 182 39 55 > /root/h3_logs/arm_nonoise.log 2>&1
echo ALL DONE > /root/h3_logs/all_done
