# BRT comparison: PixelHJ's governed reference vs OFTDA vs DeepReach

One room, three speeds, three ways to compute the backward reachable tube (BRT): the set of
states from which the drone cannot avoid the failure set within the 4 s horizon. Results:
[../results/summary_brt/results_summary.md](../results/summary_brt/results_summary.md).

| | State | How the BRT is computed | What it assumes about speed |
|---|---|---|---|
| **Ours** | [p (3), u (3), ζ], 7D | PixelHJ's grid solve of the room (`reference.npz`: 41³ × 11³ × 3, WENO3/RK3, braking floor) | the reference velocity u is state; it changes at most at 6 m/s², and the tube ζ grows with the acceleration the drone is asked for (PX4 tracking lag) |
| **OFTDA** | [x, y, z, θ], 4D | OCR's own model (`Dubins3D`, speed and turn rate are controls, a disturbance ball), lifted to 3D with a vertical speed control; solved here on the same position nodes and the same l (`oftda_room.py`) | speed is a control in [0, v_max], so the drone can stop instantly; the current velocity is not an input |
| **DeepReach** | the same 7D as ours | upstream DeepReach (`../deepreach/deepreach`, `public_release`) trained on ours' dynamics, failure set and horizon (`deepreach_room.py`) | the same as ours |

All three use the same failure set: `l(p) < 0`, l the reference's clearance bound on its 41³
position nodes (true room less agent radius 0.1 m and node-gap margin 0.173 m), and for ours and
DeepReach also `ζ > l` and `|u| > 5 m/s`. DeepReach reads l by trilinear interpolation, as the grid
solve does. So DeepReach vs ours isolates the solver, and OFTDA vs ours the model.

**DeepReach is not in the results.** Its training was stopped early (2026-12-04) because the comparison no
longer needs it. `deepreach_room.py` and the submodule are kept so it can be run again, and `brt_compare.py`
adds it only when a checkpoint exists.

## Slices and metrics

`brt_compare.py` reads every method on a 0.05 m grid of positions over the room with the drone
moving at v along +x: ours and DeepReach at u = (v, 0, 0), ζ = b = 0.03 m (the tube at steady
flight); OFTDA at heading θ = 0 with v_max = v (the only way its model can take a speed). It reports:

- BRT volume in the 512 m³ room, and its growth beyond the failure set;
- agreement with ours: IoU, the volume of ours' BRT a method calls safe (missed), and the volume
  it calls unsafe that ours calls safe (extra);
- DeepReach only: sign agreement, false-safe rate and RMSE against ours over 1M random 7D states,
  and BRT IoU against training time over its checkpoints;
- compute: grid solve time, or training time.

`stop_check.py` checks the slices against neither value: from every position outside the failure
set (0.1 m grid) the drone flies at v along +x and stops, flown on PixelHJ's PX4-cascade model of
the AirStack drone. "instant" drops the velocity setpoint to 0 (OCR's command, and OFTDA's
assumption); "brake" has the governed reference brake at 6 m/s². A rollout collides when the
0.1 m body touches the true room within 3 s.

## Choices and their reasons

- **Room 182** (4 pillars, 8 beams, 19 spheres). In all three validation rooms our BRT fills the
  whole room at 4 m/s, because braking from 4 m/s at 6 m/s² grows the tracking tube by about
  1.4 m. Room 182 is the least dense, so its safe set is still visible at 3 m/s (3 %); room 55 is
  96 % unsafe at 2 m/s.
- **Speeds 1, 2, 3 m/s**: velocity nodes of the reference grid (no interpolation in u). They span
  OCR's own speed range (≤ 2 m/s) and beyond it.
- **OFTDA disturbance**: d = 0, the model alone, and d = 1 m/s, the top of OCR's network input
  range, where OCR's disturbance estimator saturated in our AirStack flights (baseline-plan notes in
  `../ocr/README.md`). The turn-rate disturbance is 0 (the drone's heading is virtual), and the
  vertical disturbance bound equals the horizontal one.
- **Horizon 4 s** for every method (PixelHJ's). OCR labels with 2 s; a longer horizon can only
  enlarge OFTDA's BRT.
- **DeepReach settings**: upstream defaults (sine 3 × 512, lr 2e-5, 65 000 points per step, exact
  boundary condition, no pretraining, no CSL), with a curriculum of 100k epochs to the full horizon
  and 100k more at it.
- **Exact OFTDA value, not OCR's network**: the network is trained to approximate this solve from a
  lidar scan; the solve is OFTDA's best case.
- **Solve times**: ours' 306 s is the solve record of PixelHJ's reference (OSMO cluster GPU). The
  grid needs about 31 GiB of device memory, more than the RTX 5090 here had free with Isaac Sim
  running. OFTDA and DeepReach were timed on the RTX 5090.

## Running

```bash
B=baselines
# OFTDA: 6 solves, ~3 s each, in PixelHJ's image (jax, hj_reachability)
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
  -v $PWD/$B:/baselines airlab-docker.andrew.cmu.edu/phj/pixelhj:latest python /baselines/brt/oftda_room.py \
  --reference /baselines/results/ocr_v3d/reference/room182/reference.npz --out /baselines/results/brt/oftda_room182 \
  --speeds 1 2 3 --disturbances 0 1
# DeepReach: ~4 h on the RTX 5090 (host torch)
python3 $B/brt/deepreach_room.py --reference $B/results/ocr_v3d/reference/room182/reference.npz \
  --out $B/results/brt/deepreach_room182
# Compare (uses DeepReach's model_final.pth when it exists, or --deepreach-checkpoint), stop check
python3 $B/brt/brt_compare.py --room 182 --speeds 1 2 3 --out $B/results/summary_brt
python3 $B/brt/stop_check.py --room 182 --speeds 1 2 3 --out $B/results/summary_brt
```

The references come from section 6 of [../README.md](../README.md). `git submodule update --init
baselines/deepreach/deepreach` fetches DeepReach. `brt_compare.py` and `stop_check.py` need PixelHJ
importable (`--pixelhj`, default `~/Development/PixelHJ`) and pyvista for the renders.
