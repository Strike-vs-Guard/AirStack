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
