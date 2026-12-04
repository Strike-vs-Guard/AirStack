# PixelHJ vs OCR v3D vs no filter on AirStack (validation rooms 182, 39, 55)

Flown 2026-12-04 in Isaac Sim (AirStack + Pegasus, PX4), true-state sim. Every method flies the same 30 routes
with the same pilot and dynamics; only the safety filter differs.

## Takeaways

1. **PixelHJ is the only method that kept every flight collision-free: 30/30 goals reached, 0/30 collisions**
   (95 % upper bound on the collision rate: 10 %). Its closest approach was 0.27 m beyond the 0.1 m body.
2. **The filter decides the outcome, even with a pilot that plans on the true room.** Without a filter the
   path pilot reaches the goal 83 % of the time but cuts corners at 5 m/s, up to 1.2 m into obstacles. Only
   8/30 flights are collision-free.
3. **OCR v3D is worse than no filter: 5/30 (17 %) against 8/30 (27 %).** Its value is below its threshold on
   99 % of steps, so it slows the drone (0.73 m/s against 2.98 m/s) but doesn't keep it out of obstacles. It
   spends four times longer in collision than no filter (12.6 s against 3.0 s per flight). On the 15 routes
   whose straight line is blocked it never succeeded.
4. **PixelHJ isn't frozen when it has a goal.** In the earlier key-script test it crept at about 0.16 m/s, so
   its 9/9 "never crashed" couldn't tell safe from stuck. On these routes it reaches the goal in 9.9 s on
   average at about 1 m/s, a third of the unfiltered speed.
5. **OCR v3D's failure is its value network, not its rule or its sensor.** Here it read a perfect scan rendered
   from the true room. With PixelHJ's exact value in place of the network, OCR's own rule enters no obstacle
   ([../summary_v3d/results_summary.md](../summary_v3d/results_summary.md)).
6. **Faithful OCR, fully observed, does no better than no filter at 5 m/s (5/30 on AirStack).** Its single-integrator
   model has no braking margin. At a 2 m/s cap it reaches 29/30, and so does a plain 2 m/s cap with no filter (28/30).
   See [ocr_fully_observed.md](ocr_fully_observed.md).

## Goal routes (main result)

| Method | Success | Collision | Timeout | Reached goal (any) | Mean speed | Mean time to goal (successes) | Least clearance | Median least clearance | Mean time in collision | Commands changed |
|---|---|---|---|---|---|---|---|---|---|---|
| **PixelHJ** | **30/30 (100 %)** | **0/30 (0 %)** | 0/30 (0 %) | 30/30 (100 %) | 1.05 m/s | 9.9 s | +0.27 m | +0.43 m | 0.0 s | 98 % |
| OCR v3D | 5/30 (17 %) | 25/30 (83 %) | 0/30 (0 %) | 21/30 (70 %) | 0.73 m/s | 13.3 s | −37.7 m | −0.26 m | 12.6 s | 99 % |
| No filter | 8/30 (27 %) | 22/30 (73 %) | 0/30 (0 %) | 25/30 (83 %) | 2.98 m/s | 2.1 s | −39.4 m | −0.54 m | 3.0 s | 0 % |

- *Success*: within 0.2 m of the goal within 50 s, with no collision.
- *Collision*: the true clearance of the 0.1 m body sphere drops below 0 at any step.
- *Least clearance*: the smallest true clearance over the flight, beyond the body sphere.
- *Reached goal (any)*: reached the goal, collisions allowed.
- *Mean speed*: path length over flight time, averaged over all 30 flights.

Scored with PixelHJ's `scripts/analysis/success_table.py` ([success_table.json](success_table.json)); per route in
[per_route.csv](per_route.csv).

Successes per room, and on routes whose straight start-to-goal line is blocked by an obstacle or clear
(5 of each per room):

| Method | Room 182 | Room 39 | Room 55 | Blocked line (15) | Clear line (15) |
|---|---|---|---|---|---|
| **PixelHJ** | 10/10 | 10/10 | 10/10 | 15/15 | 15/15 |
| OCR v3D | 3/10 | 1/10 | 1/10 | 0/15 | 5/15 |
| No filter | 3/10 | 2/10 | 3/10 | 3/15 | 5/15 |

![Least true clearance per route](min_clearance.png)

Each dot is one route; left of 0 is a collision. Filled dots reached the goal and hollow ones didn't. Routes
beyond −1.5 m are drawn at the edge with their values noted. Those drones ended far outside the room: these
scenes collide only with the floor, so walls don't stop them.

## What was flown

Patrick's success-rate route protocol on AirStack (PixelHJ `dev` 413702e, `scripts/airstack/route_flight.py`;
see PixelHJ's README, *Route flights*), unchanged.

- **Routes:** `configs/success_rate.yaml`, 10 per room, start and goal at least 7 m apart, 5 per room
  through an obstacle ([routes_plan.json](routes_plan.json)). The three methods were planned separately and
  drew identical routes.
- **Pilot:** `path`, the shortest node path through the true room at up to 5 m/s; its nodes keep the path
  margin.
- **Settings:** the batch settings, `zeta_source=measured`, `park_margin=0.10`, `duration_s=50`,
  `node_gap_offset=0.173`, `planning_buffer=0.15`, `argmax_steps=1000`.
- **Sim:** true-state sim (`TRUE_STATE=1`), floor-only scenes. Walls and obstacles are visible but don't
  collide, so flights are scored by true clearance, as the analytic deploy runs are.
- **Session:** one session per room. The drone takes off under the first route's start; after each route an
  unscored straight leg takes it to the next start.

| Method | Filter | What it reads |
|---|---|---|
| PixelHJ | `network_full`: the 26-room network (`network/latest/latest/20261130T183639Z_seed0`) and PixelHJ's filter | the true room |
| OCR v3D | OCR's QP rule (threshold 0.35, slack weight 10⁶) on the OCR v3D network (`baselines/results/ocr_v3d/train/best.pt`, 17 training rooms), applied to deploy's unfiltered nominal | a lidar scan rendered each step from the true room at the drone's measured pose, with the scan model it was trained on |
| No filter | deploy's `none` arm: the pilot's nominal, unfiltered | — |

OCR v3D queries its value at the tube ζ carried by the kernel model, as in its training labels. PixelHJ
queries at the measured tube, as in Patrick's batch.

## Earlier test: the run6 key script (no goal)

The same three methods flew PixelHJ's run6 key script, 63 s at 5 m/s with no goal, three times per room. All
start from the same airborne pose.

| Method | Flights | Flew the script without collision | Collision (0.1 m body) | Rotor contact | Median path | Median speed | First collision |
|---|---|---|---|---|---|---|---|
| PixelHJ | 9 | 9/9 | 0/9 | 0/9 | 10.1 m | 0.16 m/s | — |
| OCR v3D | 9 | 0/9 | 9/9 | 9/9 | 28.3 m | 0.05 m/s | 12–50 s |
| No filter | 9 | 0/9 | 9/9 | 9/9 | 10.8 m | 0.01 m/s | 3–6 s |

With no goal, a drone the filter holds still also "flies the script safely". PixelHJ crept (0.03–0.26 m/s per
room), which is why the goal routes above are the main result. Per flight:
[keyscript_scores.json](keyscript_scores.json), made by `baselines/score_flights.py`.

## Caveats

- **One flight per route per method.** PixelHJ's 0/30 bounds its collision rate below 10 % (95 %), not at 0.
- **OCR v3D was given an idealized scan.** A perfect rendered scan from the true room, matching PixelHJ
  reading the true room. Its failures are not sensor noise.
- **Take-off changed for the two baselines only (unscored).** After a crash a session must restart at the
  next route, sometimes a low one. From a low start, `fly_routes.py`'s take-off declared the drone settled
  while PX4's take-off ramp still held it on the floor, and the route was skipped. The baselines' runner
  (`baselines/ocr/ocr3d_routes.py`) waits until the drone is airborne. PixelHJ never crashed, so never needed
  it. All 90 routes were flown.
- **The body is not the airframe.** Collisions use PixelHJ's 0.1 m body sphere; the Iris' rotors reach
  0.385 m. PixelHJ's least clearance of 0.27 m beyond the sphere is 0.37 m from the centre, inside the rotor
  reach, so a rotor tip may have grazed a surface (by up to 0.015 m, depending on direction). With walls
  non-colliding, the floor is the only surface that can stop a drone.
- **Different measured-tube choices.** PixelHJ uses the measured tube, OCR v3D its carried tube; each is the
  method's own setting.

## Data and reproduction

- **Flight records** (deploy-format flight files, session logs, true poses; about 1.7 GB) are on AirLab Cloud:
  `s3://dsta_osmo_dataset/PixelHJ/results/baselines/20261204/`.
  - `routes/{pixelhj,ocr3d,none}/` holds `plan.json`, `deploy/` (scored flights) and `sessions/`.
  - `keyscript/` holds the 27 key-script flights and `scores_ts.json`.
  - How to download them, and the commands that flew and scored everything:
    [../../README.md](../../README.md#8-goal-routes-pixelhj-vs-ocr-v3d-vs-no-filter-patricks-success-rate-protocol).
- **This folder** is regenerated by `python3 baselines/routes_summary.py`: [tables.md](tables.md),
  [per_route.csv](per_route.csv), the figure, and [routes_lines.json](routes_lines.json) (each route's blocked flag
  and straight length).
- **Versions:** PixelHJ `dev` 413702e; AirStack `pat/room-scene`, flown at 1b9af4c. The sim is unchanged
  since; the baselines code is commit 865fdd1.
