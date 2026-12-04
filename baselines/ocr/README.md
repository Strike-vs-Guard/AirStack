# OCR baseline (observation-conditioned reachability) on the AirStack sim drone

Baseline for comparing against PixelHJ trajectories in the same Isaac Sim rooms. OCR is
A. Lin, S. Peng, S. Bansal, *One Filter to Deploy Them All* (arXiv:2412.09989); its code is the
submodule `observation-conditioned-reachability` (upstream `92d1486`).

OCR was built for a ground quadruped. It uses a planar Dubins model (x, y, θ) with controls
v ∈ [0, 2] m/s and ω ∈ [-2, 2] rad/s. Its value network takes the state, two disturbance bounds and
a 360° LiDAR scan of 100 rays, and it was trained on cylinders. Running it on the drone takes
these adaptations:

| | OCR as published | Here |
|---|---|---|
| LiDAR | 2D RPLidar | Ouster OS1 cloud (`/robot_1/sensors/ouster/point_cloud_raw`): points within `band` (0.35 m) of the drone's height, projected to the plane, min range per ray, then OCR's preprocessing. The cloud's frame is yawed **90°** from base_link (Pegasus `spawn_rtx_lidar.py` corrective rotation; `--sensor-yaw-deg`) |
| Heading θ | robot yaw | virtual heading φ, the direction the filter moves the drone (holonomic). Nominal ω steers φ to the pilot's direction; while the commanded speed is ≈ 0, φ snaps to it |
| Command | (v, ω) to the locomotion policy | world velocity v·[cos φ, sin φ] in x, y and the hover height in z, sent to PX4 as `setpoint_raw/local` |
| QP | cvxpy | the same QP in closed form (no cvxpy in the robot image); checked against cvxpy and upstream `SafetyFilter` |
| Disturbance | upstream estimator on Dubins | the same estimator; its model propagates the world command, so the xy bound is the drone's velocity-tracking error |
| Pilot | MPS planner | PixelHJ's key-script teleop pilot, reproduced step for step (`Pilot`, tested against a recorded flight) |

Everything else matches PixelHJ's `scripts/airstack/fly.sh` flights: scene, spawn, 2 m take-off,
PX4 limits, `pid_controller` take-over, settle, 0.05 s control step on the sim clock, 50 Hz
setpoints, the true-pose log, and the `.npz` field names.

## Files

- `ocr_core.py`: everything that needs no ROS (pilot, scan, QP, network wrapper, adapter, disturbance).
- `ocr_teleop.py`: the ROS 2 flight node (robot container). `--model ocr|none|stub`.
- `../fly_baseline.sh`: one flight end to end (bring-up, take-off, fly, copy results to `baselines/results/NAME`).
- `../fly_rooms.sh`: one method in each validation room with that room's spawn.
- `../compare_flights.py`: metrics and figure for any mix of PixelHJ and baseline flights in one room.
- `../plot_flights.py`: per-room trajectories, OCR's estimated BRT snapshots and a GIF.
- `../keys/planar_keys.json`: run6 without the vertical r/f segments (OCR is planar).
- `tests/`: offline tests (`python -m pytest baselines/ocr/tests`; the cvxpy checks skip without cvxpy).
- `ocr3d_teleop.py`, `retrain/`, `../fly_ocr3d.sh`: OCR v3D (below).

## The network

The trained checkpoint is in a gated, auto-approved Hugging Face dataset. The download steps and
checksums are in [../README.md](../README.md#the-ocr-network-gated-on-hugging-face-auto-approved).

## Flying and comparing

See [../README.md](../README.md): setup, the network download, flights per room (with each room's
spawn), the comparison metrics, pinned versions and pitfalls.

## Checks

- `compare_flights.py` reports `scan_err_m`: the median distance of the scan's hits from the true room surfaces. It is about 0.08 m when the LiDAR frame is right, and about 0.7 m with the 90° error.
- `collided` uses PixelHJ's `agent_radius` (0.1 m). `contact` uses a 0.35 m sphere and `disc_contacts` a 0.35 m flat disc (±0.10 m), an estimate of the sim Iris's size (rotor hubs 0.25 m out, body box ±0.26 × ±0.24 m): the stub smoke flight lost altitude after passing 0.17 m from a pillar.

## Defaults and their sources

- threshold 0.35, calibration adjustment -0.5, slack 1000, focus radius 2.0 m: `hardware/configs/default.yaml`.
  `run_sims.py` (Table III) uses focus radius 4; pass `--focus-radius 4` through `TELEOP_EXTRA`.
- Disturbance: 2 s prediction, 10 s window, 80 % coverage, 2σ, capped at [1 m/s, 2 rad/s] (the network's input range).
- If the cloud is older than 0.5 s, the drone is commanded to stop (upstream publishes zero velocity without a scan).

## Faithful OCR (single integrator, online disturbance bound): `depth/`

Upstream's formulation on PixelHJ's routes, with the value from a depth-camera network or the exact clearance.
Code and commands: [depth/README.md](depth/README.md). Fully observed results:
[../results/summary_routes/ocr_fully_observed.md](../results/summary_routes/ocr_fully_observed.md).

## OCR v3D: OCR on PixelHJ's 3D dynamics, retrained (phase 2)

The planar OCR above runs upstream's network on a model the drone does not have, at 2 m/s. OCR v3D
keeps OCR's method (a value network conditioned on the current lidar observation, and its QP
filter) and gives it PixelHJ's problem. Same dynamics, same training rooms, same speed, flown in 3D.

| | PixelHJ | OCR v3D |
|---|---|---|
| Dynamics | governed reference: state [p, u, ζ], control a, \|a\| ≤ 6, \|u\| ≤ 5, kernel tube ζ' = −μζ + cμ\|a\| + μb | the same (PixelHJ's `GovernedFilter.predict`, `admissible`) |
| Failure set, horizon | clearance − agent radius − k_ρ ζ < 0, speed > 5; 4 s | the same: the labels are PixelHJ's own solves |
| Training rooms | the 17 of `net_config_17room.yaml`; validation 182, 39, 55 | the same |
| Observation | depth camera, accumulated into a map | the current Ouster OS0 cloud as a 32 × 128 range image (level yaw frame, ±45° elevation, nearest range per cell, 12 m max) |
| Network | PixelHJ's | upstream's `DepthImageValueNN` (ResNet encoder), state_dim 7, query [p − p_sensor, u, ζ] in the yaw frame; ReLU head (below) |
| Filter | candidate lattice + value check | upstream's rule: nominal while V > threshold, else min \|a − a_nom\|² + 10⁶ s² s.t. dV/dt ≥ −s, \|a\| ≤ 6, \|u + a dt\| ≤ usable speed (slack weight: below) |
| Threshold | 0.02 + hover 0.06 + network margin | upstream's 0.35, and the network margin calibrated by PixelHJ's rule (≤ 0.1 % false-safe on the validation rooms) at that threshold |
| Pilot, stream | run6 keys at 5 m/s; (p_ref, u, a) at 50 Hz | the same |

dV/dt along the tube term is `dV/dζ (−μζ + cμ|a| + μb)`; dV/dζ is clipped at 0 so the constraint
stays convex (a positive dV/dζ would only help; dropping it is conservative).

### Pipeline (`retrain/`)

1. **Labels:** PixelHJ's references `s3://dsta_osmo_dataset/PixelHJ/solve/latest/9d7d307c2129/room<seed>/reference.npz` (the solve the flights fly; its config matches `kernel_z3hyb2_settings.json`). Download into `baselines/results/ocr_v3d/reference/room<seed>/` (`aws --profile airlab s3 cp ...`, 551 MB each). `solve_references.py` re-solves them locally instead (31 GiB of GPU memory per room).
2. **Distance fields:** `build_fields.py` builds each room's field from PixelHJ's `true_map` (0.05 m voxels).
3. **Scans:** `render_bank.py` sphere-traces the OS0's beams in the field (`ocr3d_data.Renderer`): 4000 drone poses per training room, 1000 per validation room. Poses are free (clearance ≥ 0.15 m), yaw uniform, tilt up to 30°, and 70 % of heights in [0.5, 3.5] m. On the sim's Iris the airframe blocks every beam below −20° in the body frame (`occluded_below_deg`), so the scans model that too.
4. **Training:** `train_ocr3d.py --head relu`. Each step draws 64 scans and 512 candidate queries around each drone; candidates must be visible in the image and inside the room. Velocities are drawn uniform in the 5 m/s ball and ζ uniform on [0, 2.2]. The draws are then resampled so the true values follow PixelHJ's training density (`value_resample`, from PixelHJ's `NodeSampler`), which puts most of them at V = 0. The labels are the 7D multilinear interpolant of the reference and its gradient. The loss is upstream's: MSE(value) + MSE(gradient), weights 1 and 1.
5. **Calibration:** `calibrate_ocr3d.py` finds the network margin on the validation rooms and writes `train/calibration.json`.
6. **Flights:** `../fly_ocr3d.sh ocr|none NAME` with `ROOM=39|182|55`; the node is `ocr3d_teleop.py`. `--dry-run ROOM_DIR` flies the loop offline, with exact tracking and rendered clouds.

### Deviations from upstream, and why

- **ReLU head.** Upstream's SIREN head (sine MLP 512 × 3) did not learn this value. With PixelHJ's training density, the network output a constant, and it could not even overfit 256 images of one room. On the state alone (one room, no image) the SIREN head reached MSE 0.041 against a label variance of 0.052, while a ReLU MLP of the same size reached 0.0026. The ResNet encoder, the head's size, the loss and the filter are upstream's; `--head siren` restores upstream's head.
- **Training density.** PixelHJ's density rather than uniform states: uniform draws are 98 % unsafe (high speed), and the filter acts at V ≈ 0.
- **Slack weight 10⁶ and threshold 0.35 (rule tuned on the exact value).** `ocr3d_teleop.py --model gt`
  runs OCR's rule on PixelHJ's exact reference value (central differences). With upstream's slack
  weight 1000 it drives into walls even on the exact value: 1000 was sized for controls in
  [0, 2] × [−2, 2], and against |a| ≤ 6 the QP prefers a ~0.1 m/s violation of dV/dt ≥ 0 to
  overriding the pilot, so V leaks down while the pilot pushes into a wall. A threshold of 0.08
  is also below the one-step drop of V under the nominal at |a| = 6 (about 0.15 at dt 0.05), so
  V crosses 0 before the QP engages. Room 39 dry run, exact tracking, run6 keys:

  | Value | Threshold | Slack weight | Steps inside obstacles | Steps with true V < 0 | Path |
  |---|---|---|---|---|---|
  | exact | 0.08 | 10³ | 532 | 1198 | 125 m |
  | exact | 0.35 | 10³ | 576 | 991 | 115 m |
  | exact | 0.35 | 10⁵ | 0 | 234 | 35 m |
  | exact | 0.35 | 10⁶ | 0 | 238 | 34 m |
  | exact | 0.8 | 10⁶ | 0 | 22 | 29 m |
  | network | 0.35 | 10⁶ | 578 | 626 | 33 m |

  10⁶ is the smallest weight with no obstacle entry on the exact value at every threshold tried
  (10⁵ enters at 0.2; 10⁸ is worse, the solver's conditioning). Even then the true V goes negative
  through tube growth: the rule is continuous-time (dV/dt ≥ 0) applied every 0.05 s, and the
  reference has only 3 ζ nodes, so dV/dζ is coarse. With the rule fixed, the network's run still
  enters obstacles: its gradient error (validation RMSE about 0.34 per component) is as large as
  the gradient (|∇V| about 0.3–0.5), and the QP follows it.
- **Two clouds per image.** The sim's RTX lidar messages miss a ~100° azimuth wedge about every other frame, so the flight builds the image from the union of the last two clouds, each placed with its own pose.

### Observability study: why the network does not learn this value

The final network (`train/best.pt`, step 21k of 40k) reaches a validation RMSE of about 124 mm,
against PixelHJ's 10–25 mm near the boundary, and never predicts V above the flight threshold where
the state is truly safe. `retrain/observability_study.py` asks whether this is the observation:
four networks with the same ReLU value head, the same labels, the same budget (6000 steps,
value loss only) and the same queries (points visible in the scan), differing only in what they see.

| Variant | Input | RMSE | RMSE, \|V\| < 0.05 | Margin for ≤ 0.1 % false-safe at 0.08 | Truly safe states called safe at that margin |
|---|---|---|---|---|---|
| scan | OCR: the OS0 range image, ResNet, one global latent | 150 mm | 82 mm | 0 (never above 0.08) | 0 % |
| sphere | a full-sphere range image (±90°, no airframe occlusion), global latent | 116 mm | 66 mm | 0 (never above 0.08) | 0 % |
| map_global | the complete clearance map, 3D CNN, global latent | 134 mm | 100 mm | 15 mm | 0.1 % |
| map_local | the complete map, 3D U-Net features read at the query position (PixelHJ's design) | 79 mm | 60 mm | 62 mm | 27 % |

Label standard deviation 202 mm; 8.3 % of validation states are safe at 0.08. Validation rooms
182, 39, 55; one seed. Results: `results/ocr_v3d/observability/results.json`.

- A single scan with a global latent (OCR's design) cannot represent the value: neither the OS0
  scan nor a full-sphere scan ever calls a safe state safe.
- A complete map alone does not help: squeezed into a global latent it memorises the 17 training
  rooms (training RMSE about 95 mm, validation 134 mm).
- The map read locally at the query position is the only variant that recognises safe states
  (27 % at 0.03 % false-safe), with half the scan's error.

The map variants see the complete ground-truth map: an upper bound on an accumulated map. 6000
steps and a small U-Net are far below PixelHJ's training (100k steps), so map_local's 60 mm is not
PixelHJ's accuracy. The argument it supports: OCR's single-scan, global-latent observation is the
bottleneck, and a map read locally removes it.

### Sensor

`fly_ocr3d.sh` brings the sim up with `ISAAC_SIM_LIDAR_CONFIG=ouster_os0` and `ISAAC_SIM_LIDAR_MIN_RANGE=0.3`; the launch script's default stays the OS1 at 0.75 m. The OS0 cloud uses the OS1's frame: it is yawed 90° from base_link, and hover images lie 0.04 m from the room's surfaces at the median (`scan_err_m`).
