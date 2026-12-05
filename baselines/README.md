# PixelHJ baselines: reproducing the comparison flights

This folder flies baseline safety filters on the AirStack Isaac Sim drone, under the same conditions
as PixelHJ's own flights, and compares the trajectories. The first baseline is OCR
(observation-conditioned reachability, "One Filter to Deploy Them All"; method notes in
[ocr/README.md](ocr/README.md)). An unfiltered control flight shows that the pilot script really
does drive into obstacles.

**Results:** [results/summary_routes/results_summary.md](results/summary_routes/results_summary.md) (latest,
2026-12-04). On PixelHJ's 30 success-rate routes with the same path pilot, PixelHJ reached 30/30 goals with
0/30 collisions; OCR v3D 5/30 (25 collisions), no filter 8/30 (22 collisions). Earlier write-ups:
[results/summary_v3d](results/summary_v3d/results_summary.md) (OCR v3D vs no filter, key script) and
[results/summary](results/summary/results_summary.md) (planar OCR).

**BRT comparison:** [results/summary_brt/results_summary.md](results/summary_brt/results_summary.md). In room 182,
OFTDA's BRT (OCR's model, solved exactly) is the failure set plus a few centimetres at every speed. It calls safe
49–63 % of PixelHJ's BRT, and stopping from those positions on PixelHJ's PX4 drone model collides up to 27 % of
the time.

The sections below take you from a fresh clone to a comparison table. Allow about an hour for the
one-time setup, most of it the Docker image pull. After that, each flight takes about 5 minutes.

```
baselines/
├── README.md               this guide
├── fly_baseline.sh         one flight: sim bring-up, take-off, filter, results copied out
├── fly_rooms.sh            one method in each validation room, with that room's spawn
├── fly_ocr3d.sh            one OCR v3D flight (or its control): OS0 lidar, PixelHJ's dynamics and pilot
├── compare_flights.py      metrics + figure for any mix of PixelHJ and baseline flights in a room
├── plot_flights.py         per-room figures and GIF: trajectories, OCR's estimated BRT over the flight
├── score_flights.py        reach / collision / rotor-contact rates of key-script flights (section 7)
├── routes_summary.py       the route comparison's tables, per-route CSV and figure (section 8)
├── success_table_host.py   PixelHJ's success_table.py on a host without jax
├── keys/planar_keys.json   the pilot's key script (PixelHJ's run6 without the up/down keys)
├── brt/                    BRT comparison in one room: PixelHJ vs OFTDA (section 9)
├── deepreach/deepreach/    upstream DeepReach (git submodule, pinned; not in the results)
├── results/                flight outputs (git-ignored, except results/summary*: the write-ups and figures)
└── ocr/
    ├── README.md           how OCR is adapted to the drone, and why
    ├── ocr_core.py         pilot, LiDAR scan, QP, network wrapper, disturbance estimator (no ROS)
    ├── ocr_teleop.py       the ROS 2 flight node run inside the robot container
    ├── ocr3d_teleop.py     OCR v3D flight node (PixelHJ's governed 3D dynamics, OCR's QP)
    ├── ocr3d_routes.py     OCR v3D (and no filter) on PixelHJ's route flights (section 8)
    ├── routes/fly.sh       one AirStack route session for ocr3d_routes.py (PixelHJ fly.sh MODE=routes + OCR)
    ├── retrain/            OCR v3D: labels, distance fields, scan bank, training, calibration
    ├── tests/              offline tests
    └── observation-conditioned-reachability/   upstream OCR (git submodule, pinned)
```

## What is held equal across methods

| | Value | Where it is set |
|---|---|---|
| Rooms | PixelHJ validation seeds 39, 182, 55 (8 × 8 × 8 m, pillars, beams, spheres) | `scenes/pixelhj/room_<seed>.usda` |
| Spawn | 39: scene default; 182: `-0.55,0`; 55: `0,0` | `fly_rooms.sh` (PixelHJ README table) |
| Sim | Isaac Sim + Pegasus Iris, PX4 SITL, `ISAAC_SIM_THRUST_SCALE=1.1336`, room light `0,0,4` | `fly_baseline.sh` (copied from PixelHJ `fly.sh`) |
| PX4 limits | `MPC_Z_VEL_MAX_DN/UP` 12, `MPC_ACC_DOWN/UP_MAX` 6 | `fly_baseline.sh` |
| Take-off | AirStack take-off task to 2 m at 1 m/s, then 10 s of hover | `fly_baseline.sh` |
| Take-over | hold, `pkill pid_controller`, check that no other command source is active, settle below 0.04 m/s | `ocr_teleop.py` (as `filtered_teleop.py`) |
| Pilot | `planar_keys.json`; full key = `speed_share × speed_max` = 0.4 × 5 = **2 m/s**, yaw 45°/s | `KEYS`, `SPEED_SHARE` |
| Control step | 0.05 s on the sim clock; setpoints at 50 Hz | `ocr_teleop.py` |
| Ground truth | the simulator's true pose (`true_pose.csv`), checked against the room's exact geometry | `compare_flights.py` |

The pilot is reproduced step for step from PixelHJ (`ocr_core.Pilot`). A test replays PixelHJ's
recorded flight `k182_net` and matches its keys, velocities and yaw exactly.

## 1. One-time setup

### Machine

- Linux x86-64 with an NVIDIA RTX GPU (Isaac Sim). Tested on an RTX 5090.
- Docker, the NVIDIA Container Toolkit, and at least 25 GB free for the images. `./airstack.sh install` installs the first two.
- Access to the AirLab Docker registry (`airlab-docker.andrew.cmu.edu`), to GitHub `Strike-vs-Guard/AirStack` and `castacks/PixelHJ`, and a Hugging Face account.
- A host Python 3.10+ with `numpy`, `pyyaml` and `matplotlib` for `compare_flights.py`, plus `torch` for `export_room.py`. `pytest` (and optionally `cvxpy`) runs the tests.

### Repositories

The commands assume both repositories sit side by side in `~/Development`. Other locations work if
you set `PIXELHJ` (see below).

```bash
cd ~/Development
git clone git@github.com:Strike-vs-Guard/AirStack.git pixelhj_airstack
cd pixelhj_airstack
git checkout <the branch this README is on>
git submodule update --init --recursive        # includes baselines/ocr/observation-conditioned-reachability

cd ~/Development
git clone git@github.com:castacks/PixelHJ.git  # tested at 24938e7
```

PixelHJ supplies three things: the pilot's settings JSON
(`scripts/airstack/kernel_z3hyb2_settings.json`), `export_room.py` for the scenes, and the room
geometry `compare_flights.py` measures against. No PixelHJ code runs during a baseline flight.

### AirStack images and workspace

Follow [Getting Started](../docs/getting_started/index.md). In short:

```bash
cd ~/Development/pixelhj_airstack
./airstack.sh setup          # adds the `airstack` command and asks for registry credentials
airstack image-pull          # the VERSION in .env (0.18.0 when this was written)
```

There is no separate build step. With `AUTOLAUNCH=true` (which `fly_baseline.sh` sets), the robot
container builds the ROS workspace before launching, so the first bring-up takes longer.

**The folder name matters.** Docker Compose names containers after the folder, and the scripts
expect `airstack-robot-desktop-1`. `fly_baseline.sh` exports `COMPOSE_PROJECT_NAME=airstack` for
you. Export it in your shell too before running `airstack` commands by hand.

### Room scenes (not in git)

`scenes/` is git-ignored, so generate the three scenes from PixelHJ. With PixelHJ at `24938e7`, this
reproduces the scenes used here byte for byte. The configs `latest` and
`scripts/airstack/net_config_17room.yaml` give identical files.

```bash
cd ~/Development/PixelHJ
for R in 39 182 55; do
  python3 scripts/airstack/export_room.py --seed $R --height 2.0 \
      --out ~/Development/pixelhj_airstack/scenes/pixelhj/room_$R.usda
done
# prints each room's take-off spot: 39 (0, 0), 182 (-0.55, 0), 55 (0, 0) = the spawns in fly_rooms.sh
```

### The OCR network (gated on Hugging Face, auto-approved)

1. Log in at huggingface.co, open
   <https://huggingface.co/datasets/albertkuilin/observation-conditioned-reachability> and click
   **Agree and access repository**. Access is granted immediately.
2. Log in from the CLI: `hf auth login` (or `pip install -U huggingface_hub` first).
3. Download the `results` snapshot `2025-08-19_21-41` and unpack it into the submodule. The
   submodule's own `.gitignore` covers `results/`, so it stays clean.

```bash
cd ~/Development/pixelhj_airstack/baselines/ocr/observation-conditioned-reachability
D=$(mktemp -d)
hf download albertkuilin/observation-conditioned-reachability --type dataset \
    --include "snapshots/results/2025-08-19_21-41/*" --local-dir $D
mkdir -p results && tar -xzf $D/snapshots/results/2025-08-19_21-41/parts/part-000.tar.gz -C results
sha256sum results/training/options.pickle results/training/checkpoints/epoch_05000.pth
```

Expected checksums:

```
8422836c1fbc68fad393cd80ccbd1131b38843da0a0df2ec26b2f5a6ffa0fcb3  results/training/options.pickle
a6e301b59d7600fbdf0acecb517e6ffb1f6c195ae3f597eeef03bd37ca55fcde  results/training/checkpoints/epoch_05000.pth
```

Upstream's own `python scripts/sync_data.py pull results results` does the same thing. The flight
code loads `options.pickle` through an allow-list unpickler and the checkpoint with
`weights_only=True`, so neither file can run code.

## 2. Check the setup offline (1 minute, no sim)

```bash
cd ~/Development/pixelhj_airstack
python3 -m pytest baselines/ocr/tests -q
```

You should see 15 passed, or some skipped. The cvxpy tests skip without cvxpy, the pilot replay
skips without PixelHJ's `results/flights/k182_net`, and the network test skips before the download.
The same tests run in the robot image, which has no cvxpy. Expect 12 passed and 3 skipped:

```bash
docker run --rm --entrypoint bash -v $PWD/baselines:/b:ro \
    airlab-docker.andrew.cmu.edu/airstack/airstack:v0.18.0_robot-x86-64_dev \
    -c "cd /tmp && python3 -m pytest /b/ocr/tests -q -p no:cacheprovider"
```

## 3. Fly

`fly_baseline.sh` starts with `airstack.sh down`, so make sure nobody else is using the sim on
this machine.

```bash
cd ~/Development/pixelhj_airstack
bash baselines/fly_rooms.sh ocr  1          # OCR in rooms 39, 182, 55 -> results/ocr_<room>_1
bash baselines/fly_rooms.sh none 1          # unfiltered control      -> results/ctrl_<room>_1
bash baselines/fly_rooms.sh ocr  2 182      # a repeat in one room     -> results/ocr_182_2
```

To fly a single flight, call `fly_baseline.sh` directly. Then you set the scene and spawn yourself:

```bash
SCENE=room_182.usda SPAWN=-0.55,0 bash baselines/fly_baseline.sh ocr ocr_182_1
```

| Env | Default | Meaning |
|---|---|---|
| `SCENE`, `SPAWN`, `ROOM_LIGHT` | `room_39.usda`, scene default, `0,0,4` | Room scene, spawn `x,y`, light |
| `KEYS` | `baselines/keys/planar_keys.json` | Key script |
| `SPEED_SHARE` | `0.4` | Full key = `SPEED_SHARE × 5` m/s |
| `PIXELHJ`, `SETTINGS` | `~/Development/PixelHJ`, its `kernel_z3hyb2_settings.json` | The pilot's limits |
| `OCR_CKPT`, `OCR_OPTIONS` | the submodule's `results/training/...` | The network |
| `TELEOP_EXTRA` | | Extra `ocr_teleop.py` flags, e.g. `--focus-radius 4` (upstream's sim value) |
| `NO_UP=1` | | Skip the bring-up and take-off (sim already up and hovering) |

Each flight writes `baselines/results/<NAME>/`:

| File | Contents |
|---|---|
| `flight.npz` | Per control step: `step_t_sim`, `step_p_meas`, `step_v_meas`, `step_desired` (the pilot's world velocity), `step_u` (velocity sent), `step_value`, `step_intervening`, `step_dst`, `step_lidar` (the network's 100-ray input), ...; per 50 Hz tick: `tick_*`. Also the settings, keys and OCR config as JSON |
| `flight.log` | The node's log, ending in a summary line |
| `true_pose.csv` | The simulator's true pose (TruePoseLogger, every 30 ms) |
| `px4.ulg` | The PX4 log |
| `meta.txt` | Method, scene, keys, speed share, settings path, spawn, AirStack commit |

To check a flight, read the start of `flight.log`:

- `cloud frame ouster: ... world x -4.07..4.08 y -4.05..4.10`: the cloud's world extent should be
  about ±4 m, the room's walls. Extents like `y -5.4..2.7` mean the LiDAR frame is wrong (see
  pitfalls).
- `hover check: |odometry - true| 13.0 mm`: tens of millimetres is normal.
- The summary line, e.g. `1081 steps, step ms median 5.5 ...; stale-cloud steps 0`: 1081 steps =
  the 49 s script plus the 5 s hold. Stale-cloud steps should be 0.

## 4. Compare

```bash
python3 baselines/compare_flights.py --room 182 \
    baselines/results/ctrl_182_1 baselines/results/ocr_182_1 \
    ~/Development/PixelHJ/results/flights/<a PixelHJ flight in room 182> \
    --out baselines/results/compare_182
```

This prints a markdown table and writes `report.md`, `metrics.json` and `compare.png` (a top view
with the obstacles cut at the flight height, plus true clearance over time). Every metric is
computed over the control steps' time span.

| Metric | Definition |
|---|---|
| `collided`, `min_clearance_m`, `time_in_collision_s` | True clearance = room surface distance − PixelHJ's `agent_radius` (0.1 m), on the true pose |
| `contact`, `min_surface_m`, `time_in_contact_s` | Surface distance < 0.35 m, an estimate of the sim Iris's size (rotor hubs 0.25 m out, body box ±0.26 × ±0.24 m). `--physical-radius` changes it. A sphere, so flying 0.3 m over an obstacle also counts |
| `disc_contacts`, `time_in_disc_contact_s`, `min_disc_surface_m` | The drone as a flat disc of radius 0.35 m at its height: a touch is any point of the disc within 0.10 m (half-thickness, an estimate) of a surface; `disc_contacts` counts separate touches. The body model to read for contact |
| `path_m` | Horizontal path length of the true pose |
| `pilot_gap_mps` | Mean ‖measured velocity − pilot's velocity‖ (xy): how far the flight departed from the pilot |
| `command_gap_mps` | Mean ‖velocity sent − pilot's velocity‖ (xy): how much the filter changed the command |
| `intervention` | Share of steps the filter acted (OCR: value below threshold; PixelHJ: `step_changed`) |
| `stuck` | PixelHJ only: share of steps where no candidate passed |
| `scan_err_m` | OCR only, a frame check: median distance of the scan's hits from the true surfaces. About 0.08 m when correct; about 0.7 m means a rotated LiDAR frame |
| `step_ms_median` | Filter time per control step |

### Figures, BRT and GIF per room

```bash
python3 baselines/plot_flights.py --room 182 --ocr baselines/results/ocr_182_1 \
    --ctrl baselines/results/ctrl_182_1 --out baselines/results/summary/room_182
```

This writes, into `--out`:
- `trajectories.png`: both flights over the obstacle layout, plus altitude;
- `brt_snapshots.png`: OCR's estimated BRT at 8 moments. The network is re-evaluated on a grid around the drone
  with that step's logged scan and disturbance;
- `value_timeline.png`: OCR's value against the true rotor-disc gap;
- `flight.gif`: about 45 s of rendering; `--no-gif` skips it;
- `metrics.json`: metrics plus every contact, with the surface touched and whether it was in the scan band.

It runs on the host and needs PixelHJ importable and torch. The first results and how to read the figures are
in `results/summary/results_summary.md`.

## 5. PixelHJ flights with the planar pilot (not run; section 7 flies run6)

PixelHJ's `fly.sh` defaults to `run6_keys` at 5 m/s. For a like-for-like comparison, fly it with
the planar script at 2 m/s. This works without editing `fly.sh`. `fly.sh` copies
`scripts/airstack/` into the container, and a later `--settings` in `TELEOP_EXTRA` overrides its
default. Untested so far:

```bash
cd ~/Development/PixelHJ
cp ~/Development/pixelhj_airstack/baselines/keys/planar_keys.json scripts/airstack/
python3 -c "import json; s=json.load(open('scripts/airstack/kernel_z3hyb2_settings.json')); s['speed_share']=0.4; \
json.dump(s, open('scripts/airstack/kernel_z3hyb2_2mps.json','w'), indent=1)"
AIRSTACK=~/Development/pixelhj_airstack COMPOSE_PROJECT_NAME=airstack KEYS=planar_keys \
  TELEOP_EXTRA="--settings /opt/PixelHJ/scripts/airstack/kernel_z3hyb2_2mps.json" \
  SCENE=room_182.usda SPAWN=-0.55,0 MODE=net ... bash scripts/airstack/fly.sh pixelhj_182_1
```

The other `MODE`/`NET_RUN`/`REFERENCE` settings are as in PixelHJ's README. `AIRSTACK` must point
at this checkout: `fly.sh` defaults to `../AirStack`, which may be upstream AirStack.

## 6. OCR v3D (phase 2): OCR retrained on PixelHJ's 3D problem

Method and deviations: [ocr/README.md](ocr/README.md#ocr-v3d-ocr-on-pixelhjs-3d-dynamics-retrained-phase-2).
On the host (needs PixelHJ importable, torch with CUDA, about 12 GB of GPU memory for training and
about 15 GB of disk for the references):

```bash
V=baselines/results/ocr_v3d
for s in 677 149 156 825 206 179 746 780 882 47 12 139 154 398 638 981 23 182 39 55; do
  aws --profile airlab s3 cp --quiet s3://dsta_osmo_dataset/PixelHJ/solve/latest/9d7d307c2129/room$s/reference.npz $V/reference/room$s/reference.npz
done
python3 baselines/ocr/retrain/build_fields.py --reference $V/reference          # ~2 min
python3 baselines/ocr/retrain/render_bank.py --reference $V/reference --out $V/bank   # ~2 min
python3 baselines/ocr/retrain/train_ocr3d.py --reference $V/reference --bank $V/bank --out $V/train --head relu   # ~1.5 h
python3 baselines/ocr/retrain/calibrate_ocr3d.py --checkpoint $V/train/best.pt --reference $V/reference --bank $V/bank --threshold 0.35
# why the network fails: scan vs full-sphere scan vs complete map (global latent / local readout), ~30 min
python3 baselines/ocr/retrain/observability_study.py --reference $V/reference --bank $V/bank --out $V/observability
# OCR's rule on the exact value (a check of the filter, not a method): same dry run with --model gt
# offline check of the loop (exact tracking, rendered clouds)
python3 baselines/ocr/ocr3d_teleop.py --model ocr --checkpoint $V/train/best.pt --calibration $V/train/calibration.json \
  --settings ~/Development/PixelHJ/scripts/airstack/kernel_z3hyb2_settings.json --reference $V/reference/room39/reference.npz \
  --keys ~/Development/PixelHJ/scripts/airstack/run6_keys.json --dry-run $V/reference/room39 --dry-start -0.7 -0.5 1.7 --out /tmp/dry39.npz
# flights: OCR v3D and the unfiltered control, per room
ROOM=39 bash baselines/fly_ocr3d.sh ocr ocr3d_39_1
ROOM=39 bash baselines/fly_ocr3d.sh none none3d_39_1
python3 baselines/compare_flights.py --room 39 baselines/results/ocr3d_39_1 baselines/results/none3d_39_1
# or all three rooms, one flight each per TAG (results/ocr3d_<room>_<TAG>, results/none3d_<room>_<TAG>)
for i in 1 2 3; do OCR3D=1 bash baselines/fly_rooms.sh ocr $i; done
for i in 1 2 3; do OCR3D=1 bash baselines/fly_rooms.sh none $i; done
# figures: network BRT slices at the drone's height, network V vs PixelHJ's ground truth, GIF
python3 baselines/plot_ocr3d.py --room 39 --ocr baselines/results/ocr3d_39_1 --ctrl baselines/results/none3d_39_1 \
  --checkpoint $V/train/best.pt --out baselines/results/figures_v3d
```

`fly_rooms.sh`'s switch is `OCR3D`, not `V3D`: `fly_ocr3d.sh` already uses `V3D` for the results
folder.

The pilot is PixelHJ's run6 key script, r/f included, at `speed_share` 1.0 (5 m/s), and the reference
PX4 tracks is PixelHJ's governed reference, so the PixelHJ flights (`scripts/airstack/fly.sh`) fly the
same pilot on the same dynamics.

## 7. PixelHJ vs OCR v3D vs no filter: reach and collision rates (run6 key script)

All three methods fly the same rooms, spawns and pilot (run6 at 5 m/s, r/f included) in the sim that
PixelHJ's `fly.sh` sets up from PixelHJ `dev` `8ed23b0` on:

- `pegasus_attitude.patch`: Pegasus no longer tilts the attitude it sends PX4 by about 2°. The tilt held
  the drone at a lean, slid it about 0.9 m during take-off and offset PixelHJ's camera map by about
  0.1 m, enough to fail its frame check.
- `PEGASUS_TRUE_ODOMETRY=1` (`pegasus_true_odometry.patch`): PX4's EKF2 fuses only the simulator's true
  pose and velocity, so odometry is the true state.

`fly.sh` applies both patches to `simulation/isaac-sim/extensions/PegasusSimulator` (once; they show as
local changes in the submodule). `fly_ocr3d.sh` does the same with `TRUE_STATE=1`, its default;
`TRUE_STATE=0` is the sim of the first 18 OCR v3D / control flights (tags 1–3). The flights here
are tagged `ts1`–`ts3`.

PixelHJ is flown as the method: `MODE=net`, the 17-room network (`20261130T113510Z_seed0`, trained on
the same rooms as OCR v3D) on the map the depth camera builds in flight. PixelHJ `dev`'s
`DeployConfig` needs `deploy.zeta_source` and `deploy.room`, which `net_config_17room.yaml` lacks, so
the flights use a copy with `latest.yaml`'s defaults (`zeta_source: carried`, `room: null`):

```bash
cd ~/Development/PixelHJ   # dev, 8ed23b0 or later
aws --profile airlab s3 cp --recursive s3://dsta_osmo_dataset/PixelHJ/network/latest/latest/20261130T113510Z_seed0/ \
  network/latest/latest/20261130T113510Z_seed0/
{ echo "# net_config_17room.yaml + deploy.zeta_source, deploy.room (configs/latest.yaml defaults)"; \
  sed 's/^deploy:$/deploy:\n  zeta_source: carried\n  room: null/' scripts/airstack/net_config_17room.yaml; } \
  > scripts/airstack/net_config_17room_keys.yaml
cd ~/Development/pixelhj_airstack
for t in ts1 ts2 ts3; do
  PHJ=1 bash baselines/fly_rooms.sh net $t          # PixelHJ (PixelHJ's own fly.sh)
  OCR3D=1 bash baselines/fly_rooms.sh ocr $t        # OCR v3D
  OCR3D=1 bash baselines/fly_rooms.sh none $t       # no filter
done
python3 baselines/score_flights.py --methods pixelhj ocr3d none3d --tags ts1 ts2 ts3
```

`score_flights.py` scores each flight on the true pose:

- **collision**: the true clearance of the 0.1 m body sphere drops below 0 (PixelHJ deploy's rule);
- **rotor contact**: the 0.35 m rotor disc comes within 0.1 m of a surface (the physical drone);
- **reach**: the key script has no goal, so a flight reaches when it flies the whole script with no
  collision and is still airborne at the end. A filter that holds the drone still also reaches, so
  read path length and intervention with it.

With no goal this test can't tell a safe filter from a frozen one (PixelHJ's median speed here is
0.16 m/s), so the goal-route test of section 8 is the main comparison.

## 8. Goal routes: PixelHJ vs OCR v3D vs no filter (Patrick's success-rate protocol)

Results: [results/summary_routes/results_summary.md](results/summary_routes/results_summary.md).

The test is PixelHJ's own success-rate experiment on AirStack (PixelHJ `dev` `413702e` or later; PixelHJ
README, *Route flights*):
- the same 30 routes (`configs/success_rate.yaml`: 10 per room, 7 m or more, 5 per room through an
  obstacle);
- the same pilot (`path`, through the true room);
- the true-state sim, on floor-only scenes;
- the same scoring (`scripts/analysis/success_table.py`).

Only the filter differs:
- **PixelHJ** is Patrick's batch, unchanged (`network_full`, the 26-room network).
- **No filter** is deploy's `none` arm.
- **OCR v3D** is deploy's `none` arm with its decision replaced by OCR's rule on the OCR v3D network
  (`ocr/ocr3d_routes.py`). It reads a lidar scan rendered each step from the room's distance field
  (`results/ocr_v3d/reference/room<seed>/field.npz`) at the drone's measured pose.

The two baselines fly through `ocr3d_routes.py batch`, which is PixelHJ's batch run with `ocr/routes/fly.sh`
in place of PixelHJ's `fly.sh`. Its sessions are PixelHJ's `fly_routes.py` with two changes, both to the
unscored take-off:
- the climb is 0.25 m/s, not 1 m/s;
- it waits until the drone is airborne.

After a crash, a session restarts at the next route. From a low start, `fly_routes.py`'s take-off settled
while PX4's take-off ramp still held the drone on the floor, and the route was skipped.

**Get the flight records** (deploy flight files, session logs, true poses; about 1.7 GB) from AirLab Cloud,
with the `airlab` profile (endpoint `https://airlab-cloud.andrew.cmu.edu:8080`; see PixelHJ's README for the
gateway setup):

```bash
cd ~/Development/pixelhj_airstack/baselines
aws --profile airlab s3 sync s3://dsta_osmo_dataset/PixelHJ/results/baselines/20261204/routes/ results/routes/
aws --profile airlab s3 sync s3://dsta_osmo_dataset/PixelHJ/results/baselines/20261204/keyscript/ results/   # section 7
python3 routes_summary.py      # rebuilds results/summary_routes from results/routes/<method>/deploy
```

`routes/<method>/` (`pixelhj`, `ocr3d`, `none`) holds:
- `plan.json`;
- `batch_status.json`;
- `deploy/` (`room<seed>/route<k>/<source>.json`, `success_table.py`'s input);
- `sessions/` (each AirStack session's log, true pose and flights).

**Fly them again** (about 1 h of sim for all three; scenes and networks as in PixelHJ's README):

```bash
cd ~/Development/PixelHJ
for R in 182 39 55; do   # floor-only scenes into this repository
  python3 scripts/airstack/export_room.py --seed $R --floor-only \
    --out ~/Development/pixelhj_airstack/scenes/pixelhj/room_${R}_floor.usda --height 2.0
done
bash -c '
SETS="--set deploy.pilot=path --set deploy.zeta_source=measured --set deploy.park_margin=0.10 --set deploy.duration_s=50.0 --set deploy.node_gap_offset=0.173 --set deploy.planning_buffer=0.15 --set deploy.argmax_steps=1000"
python3 scripts/airstack/route_flight.py plan --config success_rate --set deploy.value_source=network_full $SETS \
  --network network/latest/latest/20261130T183639Z_seed0 --out routes_plan/phj_full
python3 scripts/airstack/route_flight.py plan --config success_rate --set deploy.value_source=none $SETS \
  --network solve/latest/9d7d307c2129 --out routes_plan/none_full'
B=~/Development/pixelhj_airstack/baselines
python3 $B/ocr/ocr3d_routes.py plan --from routes_plan/none_full/plan.json --out routes_plan/ocr3d_full
export AIRSTACK=~/Development/pixelhj_airstack COMPOSE_PROJECT_NAME=airstack ROUTES_TIMEOUT=7200
python3 scripts/airstack/route_flight.py batch --plan routes_plan/phj_full/plan.json --name phj --rooms 55 182 39
python3 $B/ocr/ocr3d_routes.py batch --plan routes_plan/ocr3d_full/plan.json --name ocr3d --rooms 55 182 39
python3 $B/ocr/ocr3d_routes.py batch --plan routes_plan/none_full/plan.json --name none --rooms 55 182 39
python3 $B/success_table_host.py routes_plan/phj_full/deploy routes_plan/ocr3d_full/deploy routes_plan/none_full/deploy
```

The plans are run under `bash -c` because zsh doesn't split `$SETS`. `ocr3d_routes.py check --plan
routes_plan/ocr3d_full/plan.json --room 39 --routes 0 5` flies OCR v3D's routes on PixelHJ's analytic
simulator in about 20 s per route, a quick test of the loop with no sim. `batch` re-plans a session that ends
early and skips a route it can't start; check `batch_status.json` for `skipped`. To fly a skipped route
again, clear the room's `failed` list there and rerun `batch --rooms <seed>`.

## 9. BRTs in one room: PixelHJ's governed reference vs OFTDA

Results: [results/summary_brt/results_summary.md](results/summary_brt/results_summary.md). Method, choices and
commands: [brt/README.md](brt/README.md).

PixelHJ's reference solve of room 182 (section 6, `results/ocr_v3d/reference/room182/reference.npz`) is compared
with OFTDA's model solved on the same position nodes, failure set and horizon (`brt/oftda_room.py`, about 3 s per
speed in PixelHJ's image). Each is sliced with the drone moving along +x at 1, 2 and 3 m/s (`brt/brt_compare.py`).
The slices are then checked with stopping rollouts on PixelHJ's PX4 drone model (`brt/stop_check.py`, about 1 h on
the CPU).

## Pinned versions

| What | Version |
|---|---|
| AirStack fork | `Strike-vs-Guard/AirStack`, branch with `baselines/` (scene and sim changes from `pat/room-scene`, `9b23561`) |
| AirStack images | `.env` `VERSION=0.18.0` |
| OCR upstream | `albertklin/observation-conditioned-reachability` `92d1486` (submodule) |
| OCR network | HF snapshot `results/2025-08-19_21-41` (`epoch_05000.pth`, checksums above) |
| PixelHJ | `castacks/PixelHJ` `24938e7` (settings JSON, scenes, room geometry); section 7: `dev` `8ed23b0`; section 8: `dev` `413702e` |

## Pitfalls

- **The LiDAR frame is yawed 90° from base_link.** Pegasus's `spawn_rtx_lidar.py` adds a corrective
  90° yaw to the OmniLidar prim, and the cloud is published in that frame. `ocr_teleop.py
  --sensor-yaw-deg` defaults to 90. Without it the scan is rotated and the drone crashes.
  `scan_err_m` catches this.
- **Room 182 needs `SPAWN=-0.55,0`.** The default spawn is the origin. Use `fly_rooms.sh`, or set
  `SPAWN` yourself.
- **Robot name under host networking.** On a machine whose DNS resolves its own hostname,
  `robot/docker/.bashrc`'s container-name lookup can return the host's name instead of the
  container's, and the robot doesn't resolve to `robot_1` (the scripts expect `/robot_1/...` topics
  on `ROS_DOMAIN_ID=1`). The fix in `_resolve_container_name` rejects a name equal to `hostname -s`.
  Check with `docker exec airstack-robot-desktop-1 bash -c 'echo $ROBOT_NAME $ROS_DOMAIN_ID'`.
- **`collided` undercounts real contact.** PixelHJ's `agent_radius` is 0.1 m, but the sim drone
  reaches about 0.35 m. A prop strike on a pillar knocks the drone down without counting as a
  collision, so read `disc_contacts` too (`contact`, a sphere, also counts passing over an obstacle).
- **PX4 tracks velocity setpoints loosely.** Measured velocity trails the command by about 0.8 m/s
  on average, so OCR's disturbance estimate often sits at its 1 m/s cap. This is how OCR is meant to
  absorb tracking error, but it makes the filter conservative.
- **`fly_baseline.sh` runs `airstack.sh down` first**, ending anyone else's sim session on the machine.
- If you loop over jobs from zsh, run the loop under `bash -c`: zsh doesn't word-split `$job`.
