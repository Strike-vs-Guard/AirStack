# H3 (Gaussian half): risk-adjusted tube under Gaussian state-estimate noise, on AirStack

Flown 2026-12-04 in Isaac Sim (AirStack + Pegasus, PX4) on three OSMO pods and one workstation. PixelHJ
(`network_full`) flew Patrick's success-rate routes in rooms 182, 39 and 55. Only the state-estimate noise and the
rule that sets the tube ζ differ between arms.

## Takeaways

1. **A worst-case tube freezes the drone; CVaR lets it move with bounded risk.** At σ/2, the worst-case tube
   (99.9 % quantile) reaches 2/30 goals and progresses at 0.05 m/s. CVaR's success rises with α, from 4/28 (14 %)
   at α = 0.05 to 9/30 (30 %) at α = 0.2 and 17/30 (57 %) at α = 0.5. At every α, the true tracking error leaves
   the tube on fewer steps than α allows: 0 %, 0.01 % and 0.9 %.
2. **Without mitigation the drone moves most but its risk is unbounded.** It reaches 27/30 goals, but the true
   error leaves the measured tube on 27 % of control steps (0 % without noise).
3. **Collisions don't separate the arms at σ/2.** Every arm has 0–2 collisions in 30 (95 % upper bounds 10–20 %).
   Every collision of a risk-adjusted arm happened while braking, with the drone drifting by PX4's estimate
   error (about 0.25 m) inside an intact tube. Tube violations, not collisions, carry the risk comparison.
4. **CVaR is more conservative than its α here.** The measured tube already contains the noise, and the risk
   rule adds it again (see Caveats). Even α = 0.5 inflates ζ 1.7× and violates the tube on 0.9 % of steps.
5. **At the full σ every risk rule freezes, and CVaR equals its Gaussian kσ.** At σ_p = 0.10 m the inflated tube
   (about 0.85 m) exceeds the free space at the route starts. CVaR (α = 0.05) and kσ (k = 2.06) brake on every
   step from the first, reach 1/28 goals each and collide on 12/28 each (common routes): the drone hovers in
   0.25 m of estimate-driven wobble. No mitigation reaches 19/28, with 7/28 collisions and tube violations on
   35 % of steps.
6. **The brief's prediction that both rules cut collisions against no mitigation did not hold.** At σ/2,
   collisions are too rare to tell the arms apart. At σ, freezing makes the risk rules collide more. The
   reframed claim does hold at σ/2: the worst case freezes, and CVaR moves within its risk budget.
7. **No EKF divergence, small overhead.** The largest estimate error was 0.64 m (σ/2) and 0.70 m (σ). The risk
   rule costs 0.3 ms per step (1 ms for the worst case, N = 2000) against a 50 ms control step.

## Risk dial at σ/2 (main result)

Noise σ_p = 0.05 m, σ_v = 0.1 m/s (injected; measured Σ below). Every arm flies the same 30 routes. CVaR α = 0.05
flew 28 (two starts never cleared the start rule).

| Arm | Success | Collision | 95 % upper (collision) | Mean speed | Mean time to goal | Least clearance | Median least clearance | Tube violations | Median ζ | Max est. error |
|---|---|---|---|---|---|---|---|---|---|---|
| No noise | 30/30 (100 %) | 0/30 (0 %) | 10 % | 1.07 m/s | 9.5 s | +0.31 m | +0.46 m | 0.00 % | 0.195 m | 0.000 m |
| Worst case | 2/30 (7 %) | 1/30 (3 %) | 15 % | 0.58 m/s | 17.9 s | -0.01 m | +0.25 m | 0.00 % | 0.616 m | 0.638 m |
| CVaR α=0.05 | 4/28 (14 %) | 1/28 (4 %) | 16 % | 0.41 m/s | 15.5 s | -0.08 m | +0.23 m | 0.00 % | 0.497 m | 0.582 m |
| CVaR α=0.2 | 9/30 (30 %) | 1/30 (3 %) | 15 % | 0.38 m/s | 21.4 s | -0.08 m | +0.23 m | 0.01 % | 0.415 m | 0.369 m |
| CVaR α=0.5 | 17/30 (57 %) | 0/30 (0 %) | 10 % | 0.48 m/s | 18.4 s | +0.01 m | +0.28 m | 0.87 % | 0.358 m | 0.540 m |
| None | 27/30 (90 %) | 2/30 (7 %) | 20 % | 0.74 m/s | 16.8 s | -0.03 m | +0.33 m | 27.15 % | 0.267 m | 0.472 m |

| Arm | Goal / collision / timeout | Progress speed | Brake share (median) | ζ̃ / ζ (median) | ζ̃ cost | Real-time factor (median) | Late steps |
|---|---|---|---|---|---|---|---|
| No noise | 30 / 0 / 0 | 0.90 m/s | 0 % | — | — | 1.19 | 33 % |
| Worst case | 2 / 1 / 27 | 0.05 m/s | 58 % | 3.32 | 0.96 ms | 2.66 | 97 % |
| CVaR α=0.05 | 4 / 1 / 23 | 0.10 m/s | 16 % | 2.57 | 0.29 ms | 1.73 | 78 % |
| CVaR α=0.2 | 9 / 1 / 20 | 0.16 m/s | 7 % | 2.17 | 0.33 ms | 1.49 | 65 % |
| CVaR α=0.5 | 17 / 0 / 13 | 0.27 m/s | 4 % | 1.72 | 0.33 ms | 1.64 | 64 % |
| None | 27 / 2 / 1 | 0.52 m/s | 0 % | — | — | 1.18 | 40 % |

On the 28 routes every σ/2 arm flew (39/3 and 39/4 left out; [common/tables.md](common/tables.md)) the success counts
are 28/28, 2/28, 4/28, 9/28, 16/28 and 25/28 in the order above. Collisions and tube violations are unchanged.
Per-arm data: [arms.json](arms.json); scoring: [success_table.json](success_table.json).

![Fig. 4b](fig4b.png)

- *Success*: within 0.2 m of the goal within 50 s, with no collision.
- *Collision*: the true clearance of the 0.1 m body sphere drops below 0 at any step (true pose).
- *95 % upper*: Clopper–Pearson upper bound on the collision rate; 3/n (rule of three) when there were none.
- *Tube violations*: share of control steps whose true ‖p − p_ref‖ exceeds k_ρ ζ̃, with ζ̃ the tube the filter
  was queried at (k_ρ = 1).
- *Progress speed*: net approach to the goal per second of flight, (start distance − final distance) / flight time.
  *Mean speed* (path length over time, the baseline's column) counts hover wobble as speed, so a frozen drone
  shows about 0.7 m/s there.
- *Max est. error*: largest ‖p̂ − p‖ of PX4's estimate over the arm's flights (EKF divergence check).

## Full noise level σ (supporting)

σ_p = 0.10 m, σ_v = 0.2 m/s. kσ uses k = 2.06, the k that matches CVaR at α = 0.05 for a Gaussian. Table on the
common routes.

| Arm | Success | Collision | 95 % upper (collision) | Mean speed | Mean time to goal | Least clearance | Median least clearance | Tube violations | Median ζ | Max est. error |
|---|---|---|---|---|---|---|---|---|---|---|
| No noise | 28/28 (100 %) | 0/28 (0 %) | 10 % | 1.10 m/s | 9.2 s | +0.31 m | +0.47 m | 0.00 % | 0.203 m | 0.000 m |
| hi:None | 19/28 (68 %) | 7/28 (25 %) | 42 % | 0.73 m/s | 20.0 s | -0.13 m | +0.15 m | 35.11 % | 0.361 m | 0.601 m |
| hi:kσ | 1/28 (4 %) | 12/28 (43 %) | 60 % | 0.74 m/s | 11.6 s | -0.26 m | +0.01 m | 0.00 % | 0.822 m | 0.690 m |
| hi:CVaR | 1/28 (4 %) | 12/28 (43 %) | 60 % | 0.79 m/s | 21.0 s | -0.41 m | +0.06 m | 0.00 % | 0.877 m | 0.697 m |

| Arm | Goal / collision / timeout | Progress speed | Brake share (median) | ζ̃ / ζ (median) | ζ̃ cost | Real-time factor (median) | Late steps |
|---|---|---|---|---|---|---|---|
| No noise | 28 / 0 / 0 | 0.93 m/s | 0 % | — | — | 1.16 | 33 % |
| hi:None | 19 / 7 / 2 | 0.41 m/s | 5 % | — | — | 0.79 | 43 % |
| hi:kσ | 1 / 12 / 15 | 0.03 m/s | 100 % | 2.47 | 0.29 ms | 4.26 | 96 % |
| hi:CVaR | 1 / 12 / 15 | 0.02 m/s | 100 % | 2.55 | 0.25 ms | 3.67 | 95 % |

The 28 routes flown by every arm (39/0 and 182/1 left out). On all flown routes ([high/tables.md](high/tables.md)):
no mitigation 20/29 goals and 7/29 collisions, kσ 1/29 and 13/29, CVaR 1/30 and 14/30.

## What was flown

Patrick's success-rate route protocol on AirStack, as in [../summary_routes/results_summary.md](../summary_routes/results_summary.md):
`configs/success_rate.yaml`, 10 routes per room, `path` pilot, `network_full`, true-state floor-only scenes
(`TRUE_STATE=1`), the same batch settings. Changed: the noise, the state the filter reads, and the tube rule.

- **Noise hook.** Pegasus's PX4 backend sends the true pose to PX4 as MAVLink ODOMETRY (vision position and
  velocity) at 100 Hz. `pegasus_odometry_noise.patch` adds zero-mean Gaussian noise to that position and velocity
  before sending. The noise is a first-order Gauss–Markov process (AR(1), correlation time τ = 0.5 s, stationary
  std σ), seed 1. White noise at 100 Hz was tried first: PX4's EKF smoothed it to 2–4 cm, which left the filter
  unstressed. PX4 flies on its EKF estimate. EKF2 is told the noise (`EKF2_EVP_NOISE = σ_p`,
  `EKF2_EVV_NOISE = σ_v`), and its vision innovation gates are widened to 10, because PX4 1.16.1 refuses to arm
  on an innovation test ratio above its fixed preflight limit of 0.5.
- **What the filter reads.** `fly_routes.py --state est`: PX4's estimate (`/robot_1/odometry_conversion/odometry`,
  body-frame twist rotated to world, position extrapolated by its age up to 0.1 s), not the simulator's state.
  Scoring stays on the true pose: positions, clearances, the goal check and the tube-violation check all use the
  simulator's state.
- **Σ (calibration).** Estimate minus truth over every control step of three flights with noise and no
  mitigation, one per level (`h3_cvar_summary.py calibrate`).

  | Level | Injected σ_p, σ_v | Measured std, position x y z (m) | Measured std, velocity x y z (m/s) | Position–velocity correlation | Steps |
  |---|---|---|---|---|---|
  | σ/2 | 0.05 m, 0.1 m/s | 0.080, 0.067, 0.063 | 0.081, 0.083, 0.069 | 0.79, 0.79, 0.58 | 1558 |
  | σ | 0.10 m, 0.2 m/s | 0.119, 0.145, 0.125 | 0.104, 0.144, 0.093 | 0.71, 0.83, 0.68 | 1793 |

  The full 6×6 covariances are [sigma_lo.json](sigma_lo.json) and [sigma.json](sigma.json). The measured position
  error exceeds the injected σ: the correlated noise passes through the EKF, and PX4's tracking adds to it.
- **Tube rules** (PixelHJ `utils/governed/flight/zeta_risk.py`, flag `--zeta-risk`, default `none`). Each control
  step draws N samples w ~ N(0, Σ) and recomputes the measured tube ζ_p (`plant.measured_tube`) at the estimate
  shifted by each sample. Attitude and rates are not perturbed. ζ_p is then replaced by:
  - `none`: ζ_p itself;
  - `cvar`: the mean of the worst α-fraction of the samples (CVaR_α), N = 200;
  - `ksigma`: mean + k·std of the samples, k = 2.06 (matches CVaR at α = 0.05 for a Gaussian), N = 200;
  - `quantile`: the (1 − α)-quantile, α = 0.001 (the worst case, 99.9 %), N = 2000.

  The filter's tube is `measured_gain`·ζ̃ (0.738·ζ̃) with k_ρ = 1. The same ζ̃ enters the value query and the
  escape certificate. It costs 0.25–0.35 ms per step (N = 200) or 0.9 ms (N = 2000), against a 50 ms control step.
- **Routes flown.** σ/2: every arm flew 30 routes except CVaR α = 0.05 (28): routes 39/3 and 39/4 start 0.55–0.65 m
  above the floor, and in three tries (one in the batch, two retries) the noisy take-off left the drone below the
  start rule's 0.23 m clearance. σ: no mitigation and kσ flew 29 (39/0 and 182/1 could not start); the *common*
  rows use the 28 routes flown by all arms.
- **Hardware.** OSMO pods (RTX PRO 5000 Blackwell, 48 visible CPUs), the same AirStack images. The noise-free
  reference was re-flown on a pod: Patrick's protocol unchanged, no noise, true state. Rooms 39 and 55 of the
  worst-case arm and the retries were flown on the workstation (RTX 5090; median control step about 37 ms against
  31–35 ms on the pods): CVaR α = 0.05 routes 39/3 and 39/4 (failed again), 55/1 and 55/3 (flew), and no
  mitigation 39/0 (flew). All the other σ/2 arms flew on pods.

## Caveats

- **The risk-adjusted tube counts the noise twice, so CVaR is more conservative than its α.** The measured ζ_p
  is a norm of the tracking error at the noisy estimate, so noise already inflates it: median filter tube 0.27 m at
  σ/2 against 0.20 m without noise. Sampling w around the estimate adds the noise again, in effect assuming a flat
  prior on the true tracking error. Even CVaR at α = 0.5 inflates ζ by 1.7× and violates the tube on 0.9 % of steps,
  far below its α. A shrinkage prior on the tracking error, or a risk adjustment of the error term alone, would
  fix this. Neither was done here.
- **Braking is slow, so frozen arms fly 2–4× slower than real time.** When no candidate certifies, the
  certificate rolls every backup out to its full horizon before it brakes, about 110–125 ms per step against a
  50 ms period. The ζ̃ sampling itself is under 1 ms. The frozen arms (worst case at σ/2, kσ and CVaR at σ) ran
  at median real-time factors of 2.7–4.3, so each drone hovered in the noise 2–4× longer per control step than in
  the moving arms. The decision to brake does not depend on timing: at σ the value is below threshold from the
  first step. But the hover collisions at σ scale with hover time.
- **Collisions under noise come from estimate-driven drift, not from the filter's commands.** PX4 holds position
  on its estimate, so a drone that the filter keeps still still drifts by the estimate error: up to 0.46 m at σ/2
  in the one CVaR collision (182/6, braking throughout, estimate error 0.26 m, no EKF divergence). At σ the drift
  is about 0.25 m (std) and route starts lie as close as 0.23 m to obstacles, so frozen drones touch walls. No arm's
  collision count separates statistically at σ/2 (0–2 of 30, 95 % upper bounds 10–22 %). Tube violations carry the
  risk comparison.
- **No EKF divergence.** The largest estimate error over every flight was 0.64 m at σ/2 (about 5σ of the 3D
  error) and 0.70 m at σ. It was never sustained.
- **Settle.** With noise, the drone never meets the noise-free settle rule (speed below 0.04 m/s; the hover wobble
  is about 0.3 m/s). Est-mode flights settle for a fixed 3 s before each route.
- **Start offsets.** The drone parks on its estimate, so measured starts lie 0.05–0.6 m from the planned start.
  Starts below the 0.23 m start clearance end the session. The batch then takes off fresh under that route, and a
  route that fails again is skipped (see *Routes flown*).
- **Mean speed is misleading under noise.** It counts hover wobble as speed: a frozen drone shows 0.6–0.8 m/s.
  The tables also give progress speed, and Fig. 4b uses success against tube violations.
- **One run per route, one noise seed.** No repeats. The σ/2 arms span 28–30 routes each.

## Commands and code versions

Code:

- **PixelHJ:** `dev` 413702e plus the uncommitted changes on branch `h3-cvar-noise` (not pushed):
  `utils/governed/flight/zeta_risk.py` (new); `scripts/airstack/fly_routes.py` (`--state`, `--zeta-*`);
  `scripts/airstack/route_flight.py` (`risk` in `RouteFlight`); `scripts/airstack/fly.sh` (applies the noise patch,
  passes `ODOM_NOISE_*` and `ROUTES_EXTRA`); `scripts/airstack/pegasus_odometry_noise.patch` (new).
- **AirStack:** pods ran the `pat/room-scene` clone at fe935d1, the workstation f9f17b2. Both had the uncommitted
  `simulation/isaac-sim/docker/docker-compose.yaml` (`PEGASUS_ODOM_NOISE_*` passed to the sim container) and the
  noise patch applied to the PegasusSimulator checkout.
- **Scripts here:** [`baselines/h3_run.sh`](../../h3_run.sh) (one arm: noise env plus tube rule, then
  `route_flight.py batch`), [`baselines/h3_cvar_summary.py`](../../h3_cvar_summary.py) (`calibrate`, `summary`;
  scores with `success_table_host.py`, as the route baselines do), [`baselines/h3_style.py`](../../h3_style.py),
  and the pod launchers [`h3_pod_all.sh`](../../h3_pod_all.sh) and [`h3_pod_lo.sh`](../../h3_pod_lo.sh).

One arm (σ/2, CVaR α = 0.2; run from the AirStack root, with PixelHJ at `~/Development/PixelHJ`):

```bash
env ODOM_NOISE_P=0.05 ODOM_NOISE_V=0.1 ODOM_NOISE_TAU=0.5 ODOM_NOISE_SEED=1 \
    ZETA_RISK=cvar ZETA_ALPHA=0.2 ZETA_SAMPLES=200 ZETA_SIGMA=baselines/results/summary_cvar/sigma_lo.json \
    bash baselines/h3_run.sh h3lo_cvar20 h3locvar20 182 39 55
```

The other arms change `ZETA_RISK` / `ZETA_ALPHA` / `ZETA_K` / `ZETA_SAMPLES`. No mitigation leaves `ZETA_RISK`
unset, and σ uses `ODOM_NOISE_P=0.10 ODOM_NOISE_V=0.2` with `sigma.json`. Calibration and summary:

```bash
python3 baselines/h3_cvar_summary.py calibrate <no-mitigation deploy dir> --out sigma_lo.json
H=~/Development/PixelHJ/routes_plan/h3_pod
python3 baselines/h3_cvar_summary.py summary --figure dial --baseline $H/h3_ref3/deploy \
    --arm "Worst case=$H/h3lo_q999/deploy" --arm "CVaR α=0.05=$H/h3lo_cvar/deploy" \
    --arm "CVaR α=0.2=$H/h3lo_cvar20/deploy" --arm "CVaR α=0.5=$H/h3lo_cvar50/deploy" \
    --arm "None=$H/h3lo_none/deploy" [--common] --out baselines/results/summary_cvar
python3 baselines/h3_cvar_summary.py summary --baseline $H/h3_ref3/deploy --level "hi=σ" \
    --arm "hi:None=$H/h3_none/deploy" --arm "hi:kσ=$H/h3_ksig/deploy" --arm "hi:CVaR=$H/h3_cvar/deploy" \
    [--common] --out baselines/results/summary_cvar/high
```

Raw flights (one folder per arm, merged across machines; not in git) are in
`~/Development/PixelHJ/routes_plan/h3_pod/` and backed up at `s3://dsta_osmo_dataset/PixelHJ/results/baselines/20261204/h3_cvar/` (425 files, 4.7 GB; restore with `aws --profile airlab s3 sync <that path> ~/Development/PixelHJ/routes_plan/h3_pod/`).
