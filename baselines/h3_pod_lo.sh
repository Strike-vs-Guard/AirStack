#!/bin/bash
# H3 lower noise level on the second OSMO pod: calibration flights, Sigma, then none / CVaR / ksigma.
cd /root/AirStack
N="ODOM_NOISE_P=0.05 ODOM_NOISE_V=0.1 ODOM_NOISE_TAU=0.5 ODOM_NOISE_SEED=1"
S=/root/AirStack/baselines/sigma_lo.json
export PIXELHJ=/root/PixelHJ AIRSTACK=/root/AirStack
env $N bash baselines/h3_run.sh h3lo_smoke h3losmk 39 > /root/h3_logs/lo_smoke.log 2>&1
python3 baselines/h3_cvar_summary.py calibrate /root/PixelHJ/routes_plan/h3lo_smoke/deploy --out $S > /root/h3_logs/lo_calib.log 2>&1 || { echo CALIB FAILED >> /root/h3_logs/lo_calib.log; exit 1; }
env $N bash baselines/h3_run.sh h3lo_none h3lonone 182 39 55 > /root/h3_logs/lo_none.log 2>&1
env $N ZETA_RISK=cvar ZETA_ALPHA=0.05 ZETA_SIGMA=$S bash baselines/h3_run.sh h3lo_cvar h3locvar 182 39 55 > /root/h3_logs/lo_cvar.log 2>&1
env $N ZETA_RISK=ksigma ZETA_K=2.06 ZETA_SIGMA=$S bash baselines/h3_run.sh h3lo_ksig h3loksig 182 39 55 > /root/h3_logs/lo_ksig.log 2>&1
echo ALL DONE > /root/h3_logs/lo_done
