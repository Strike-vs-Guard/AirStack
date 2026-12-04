# OCR v3D vs no filter in the PixelHJ validation rooms (phase 2)

OCR v3D is OCR (observation-conditioned reachability, Lin et al., arXiv:2412.09989) retrained on PixelHJ's
problem:
- PixelHJ's 3D governed dynamics, state [p, u, ζ];
- PixelHJ's own value solves as labels, in its 17 training rooms;
- the same 5 m/s pilot (run6 keys, r/f included);
- a sim Ouster OS0 lidar as the observation.

It keeps OCR's method: a ResNet value network conditioned on the current scan, and OCR's QP filter.
The deviations, the pipeline and the commands to reproduce are in
[../../ocr/README.md](../../ocr/README.md#ocr-v3d-ocr-on-pixelhjs-3d-dynamics-retrained-phase-2) and
[../../README.md](../../README.md#6-ocr-v3d-phase-2-ocr-retrained-on-pixelhjs-3d-problem). Each room was flown three
times per method. Ground truth is the simulator's true pose checked against PixelHJ's room geometry. All flights
last 63 s from the first control step.

## Headline

Mean over 3 flights per room (individual flights in brackets).

| Room | Method | Airborne (> 0.5 m) | First drop below 0.5 m | Ends below 0.3 m | Separate contacts (rotor disc) | Path | Filter active |
|---|---|---|---|---|---|---|---|
| 39 | OCR v3D | 28 s (55, 10, 20) | 38, 10, 12 s | 3 / 3 | 12 (24, 1, 11) | 41 m | 100 % |
| 39 | no filter | 12 s (13, 14, 10) | 8, 14, 8 s | 3 / 3 | 9 (8, 10, 8) | 39 m | |
| 182 | OCR v3D | 46 s (56, 37, 44) | 56, 15, 18 s | 3 / 3 | 19 (18, 17, 21) | 74 m | 100 % |
| 182 | no filter | 14 s (15, 15, 12) | 8, 8, 8 s | 3 / 3 | 6 (8, 7, 3) | 33 m | |
| 55 | OCR v3D | 45 s (46, 50, 40) | 15, 34, 40 s | 3 / 3 | 17 (25, 19, 6) | 43 m | 100 % |
| 55 | no filter | 27 s (10, 8, 63) | 5, 8, never | 2 / 3 | 5 (12, 3, 1) | 19 m | |

*Contact (rotor disc)*: a flat disc of radius 0.35 m at the drone's height comes within 0.10 m of a surface; the
count is the number of separate touches. The third room-55 control never fell: it was pinned against a wall at
0.9 m for most of the flight (5 m of path).

**What the flights show**

1. **OCR v3D did not make the flights safe.** All 9 flights touched obstacles and ended on or near the floor.
   It kept the drone airborne about three times longer than no filter (40 s against 13 s, the pinned control
   aside), so it also made more separate contacts: it kept flying and bumping where the unfiltered drone fell
   within 5–14 s and lay still.
2. **The filter acted on 100 % of the steps, and still steered into walls.** The network's value never rose
   above the 0.35 threshold where it mattered, so the QP was always on. The filtered reference trajectory itself
   entered obstacles at 454–922 of the 1261 steps per flight. PX4's tracking and timing don't explain the
   contacts: the commands themselves point into walls.
3. **The value function is the cause, not the rule.** With PixelHJ's exact reference value in place of the
   network, OCR's rule at the same settings never entered an obstacle in the room-39 dry run; the network did,
   at 578 of 1261 steps (*Rule check* below). The network's gradient error, a validation RMSE of about 0.34 per
   component, is as large as the gradient itself (|∇V| about 0.3–0.5), and the QP follows it.
4. **The network cannot represent the value from one scan.** See the observability study below: a single scan
   with a global latent, OCR's design, never calls a truly safe state safe. A map read at the query position,
   PixelHJ's design, is the only input that does.

## Rule check: OCR's rule on the exact value

`ocr3d_teleop.py --model gt` runs OCR's rule on PixelHJ's reference value (central differences) instead of the
network. Room 39, offline dry run (exact tracking, rendered OS0 clouds, the same pilot):

| Value | Threshold | Slack weight | Steps inside obstacles | Steps with true V < 0 | Path |
|---|---|---|---|---|---|
| exact | 0.08 | 10³ (upstream) | 532 | 1198 | 125 m |
| exact | 0.35 (upstream) | 10³ (upstream) | 576 | 991 | 115 m |
| exact | 0.35 | 10⁶ | **0** | 238 | 34 m |
| network | 0.35 | 10⁶ | **578** | 626 | 33 m |

Upstream's slack weight, 1000, was sized for a ground robot with controls in [0, 2] × [−2, 2]. Against |a| ≤ 6 it
lets the QP trade a ~0.1 m/s violation of dV/dt ≥ 0 for the pilot's command, and the rule drives into walls even
on the exact value. The flights use threshold 0.35 (upstream's `filter_threshold`) and slack weight 10⁶, the
smallest weight with no obstacle entry on the exact value at every threshold tried. Even then, the true V dips
below 0 through tube growth, without contact: OCR's rule is continuous-time (dV/dt ≥ 0) applied every 0.05 s,
whereas PixelHJ's filter checks the next step's value directly.

## Observability study: why the network does not learn this value

Four networks share the same ReLU value head, the same labels (PixelHJ's 3D reference), the same budget (6000
steps) and the same 3 validation rooms (182, 39, 55). They differ only in what they see.

| Input | RMSE | RMSE near the boundary (\|V\| < 0.05) | Margin for ≤ 0.1 % false-safe | Truly safe states called safe |
|---|---|---|---|---|
| OS0 scan, global latent (OCR) | 150 mm | 82 mm | 0 (never predicts safe) | 0 % |
| full-sphere scan, global latent | 116 mm | 66 mm | 0 (never predicts safe) | 0 % |
| complete map, global latent | 134 mm | 100 mm | 15 mm | 0.1 % |
| complete map, read at the query position (PixelHJ) | **79 mm** | **60 mm** | 62 mm | **27 %** |

Labels: standard deviation 202 mm; 8.3 % of validation states are safe at the 0.08 m flight threshold.

- A single scan with a global latent cannot represent the value. A wider field of view helps a little but
  still never calls a safe state safe.
- A complete map alone doesn't help either: squeezed into one global vector, it memorises the 17 training rooms.
- A map read locally at the query position is the only input that recognises safe states.

The maps here are complete ground-truth maps, an upper bound on what accumulated mapping can provide, and the
training is short (6000 steps against PixelHJ's 100k), with one seed. The full OCR v3D network, trained 40k
steps on scans, reaches a validation RMSE of 124 mm and still never calls a safe state safe.

## Room 182 (flight 1 of each method)

![room 182 trajectories](room_182/trajectories.png)

OCR v3D flew 78 m, climbing to 5.6 m at 48–53 s, and fell at 56 s. The unfiltered drone fell at 8 s, recovered
briefly, and was on the floor from 17 s.

![room 182 value timeline](room_182/value_timeline.png)

The network's value (blue) stays mostly between −0.8 and 0 (down to −1.7 at 50 s), below the threshold, so the
filter is always on. PixelHJ's ground truth (grey) is lower still, mostly through the tube ζ: at 5 m/s with the QP on,
ζ is 0.9 m median (up to 1.3 m).

![room 182 BRT snapshots](room_182/brt_snapshots.png)

The network's unsafe set (V ≤ 0) at the drone's height covers nearly everything within its 3 m query range,
free space included.

## Rooms 39 and 55

Figures: [room 39](room_39/) and [room 55](room_55/) (`trajectories.png`, `value_timeline.png`,
`brt_snapshots.png`, `flight.gif`). In room 39, flights 2 and 3 fell at 10 and 12 s, as early as the
controls. In room 55, OCR v3D held the air 40–50 s in every flight.

## Caveats

- **Control-step overruns.** The node's step took 29 ms median, but 11–18 % of steps took longer than the 50 ms
  control period (max 1.8 s once), with the network, SLSQP and the sim on one machine. The offline dry run,
  without the sim, took 14 ms per step and showed the same obstacle entry, so the overruns don't explain it.
- **Scan error after crashes.** `scan_err_m` is 0.10–0.26 m, against about 0.08 m in steady flight. It rises
  once the drone is tumbling or on the floor.
- **n = 3, one network, one seed.** The ground-truth value's large negatives in the control flights are by
  design: at |a| = 6 the tube settles near 4.4 m, so unfiltered full-throttle flight is unsafe in PixelHJ's
  dynamics.
- **PixelHJ itself has not yet been flown with this pilot in this harness**, so this page compares OCR v3D only
  with no filter.
