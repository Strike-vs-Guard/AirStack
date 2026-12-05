# Varying-density rooms: PixelHJ against fixed speed caps and OCR

Does PixelHJ speed up where the room is open and slow down where it is cluttered? And what does a
fixed speed cost in collisions? Flown on PixelHJ's analytic simulator (not AirStack), 4 December 2026.

## Setup

- **Rooms** ([density_room.py](../density_room.py)): 16 m cubes with floor-to-ceiling pillars. Between
  an open start zone (x < −5 m) and an open goal zone (x > 5 m) lie four 2.5 m bands:
  - *open*: no pillars;
  - *sparse*: a quarter of the training rooms' highest pillar density;
  - *dense*: the training rooms' highest density (6 pillars per 16 m²), at least 0.9 m between surfaces;
  - *gate*: a wall of pillars with a single 1 m gap.

  Room `fixed0` puts the bands in the order sparse, dense, open, gate and is the room in the figures.
  Rooms `shuffled1` to `shuffled4` put them in a random order.
- **Routes**: 4 per room, from x = −7 m to x = +7 m, with a random y at each end, at 2 m height.
  That is 20 flights per arm.
- **Arms** ([density_fly.py](../density_fly.py)). All fly the same path pilot (the shortest node path
  through the true room):
  - **PixelHJ**: the `network_full` arm, with no speed cap beyond the pilot's 5 m/s. The value function
    is built on an 8 m ego cube of the training grid, recentred on the drone, from the true room.
  - **No filter** at a fixed speed cap of 1, 2, 3 or 5 m/s.
  - **OCR**: faithful OCR on the exact clearance (fully observed), at 1, 2, 3 or 5 m/s.
- The simulator keeps flying through a collision, so every flight reaches the goal.
  "Collision" means at least one step with negative true clearance.

## Results

| Arm | Success | Collisions | 95 % upper bound on collision rate | Mean time to goal |
|---|---|---|---|---|
| **PixelHJ** | **20/20** | **0** | 0.14 | 16.8 s |
| No filter, 1 m/s | 20/20 | 0 | 0.14 | 16.6 s |
| No filter, 2 m/s | 17/20 | 3 | 0.34 | 8.6 s |
| No filter, 3 m/s | 9/20 | 11 | 0.74 | 6.4 s |
| No filter, 5 m/s | 2/20 | 18 | 0.98 | 6.5 s |
| OCR, 1 m/s | 20/20 | 0 | 0.14 | 16.7 s |
| OCR, 2 m/s | 17/20 | 3 | 0.34 | 8.6 s |
| OCR, 3 m/s | 7/20 | 13 | 0.82 | 6.5 s |
| OCR, 5 m/s | 2/20 | 18 | 0.98 | 6.3 s |

The upper bound is Clopper–Pearson at 95 %; mean time to goal is over all 20 flights.

Median speed in each band (m/s), over all flights:

| Arm | open | sparse | dense | gate |
|---|---|---|---|---|
| **PixelHJ** | **2.67** | 1.00 | 0.55 | 0.73 |
| No filter, 1 m/s | 1.00 | 1.00 | 1.00 | 1.00 |
| No filter, 2 m/s | 2.08 | 2.06 | 2.02 | 1.99 |
| No filter, 5 m/s | 5.54 | 5.67 | 5.55 | 5.61 |

Where the first contact happened:

| Arm | Pillar strikes | Far-wall overshoots (after the last band, turning toward the goal) | Deepest penetration |
|---|---|---|---|
| No filter, 2 m/s | 3, all in the dense band | 0 | 0.04 m (grazes) |
| No filter, 3 m/s | 7 | 4 | 0.62 m |
| No filter, 5 m/s | 9 | 9 | 2.6 m |
| OCR, 5 m/s | 8 | 10 | 2.6 m |

PixelHJ came no closer than 0.30 m to any obstacle; its median minimum clearance was 0.39 m.

Figures, from [density_report.py](../density_report.py):
- [speed_along.png](speed_along.png): speed against x in `fixed0`, median of its 4 routes.
- [paths.png](paths.png): top-down paths in `fixed0`, coloured by speed; a red × marks where each collision begins.
- [tradeoff.png](tradeoff.png): share of flights with a collision against mean time to goal.

Data: [tables.md](tables.md), [per_route.csv](per_route.csv), [summary.json](summary.json). Raw flights:
`baselines/results/density/full/<room>/route<k>/<arm>.json` (263 MB, ignored by git), with `<room>/room.json`
for each room's pillars, bands and routes. They are backed up on S3 at
`s3://dsta_osmo_dataset/ajong/density/results/full/` (185 files: 180 flights, 5 rooms). The route-room speed
sweep (9 arms × 30 flights, `baselines/results/ocr_depth/analytic/<arm>/`) is at
`s3://dsta_osmo_dataset/ajong/density/route_sweep/<arm>/`. To restore the density flights and rebuild the summary:

```bash
osmo data download s3://dsta_osmo_dataset/ajong/density/results/full baselines/results/density/full
python3 baselines/density/density_report.py --results baselines/results/density/full \
    --summary baselines/density/summary --room fixed0
```

## Findings

1. **PixelHJ adapts its speed to clearance.** It is the only arm whose speed changes with the room:
   2.7 m/s in the open band (peaking near 3.5 m/s), 0.55 m/s in the dense band and 0.4–0.7 m/s
   through the gate gap. It had no collisions in 20 flights.
2. **A fixed speed must drop to 1 m/s to be safe.** At 2 m/s, 3 of 20 flights graze a pillar in the
   dense band; at 3 m/s, 11 of 20 collide; at 5 m/s, 18 of 20. Only a 1 m/s cap matches PixelHJ's
   zero collisions.
3. **PixelHJ matches the safe fixed speed on time without paying for it everywhere.** It takes about
   as long as a 1 m/s cap (16.8 s against 16.6 s), but it runs 2.7× faster in open space and slows
   below 1 m/s only where clearance is tight. Its paths are also longer (mean speed 1.21 m/s).
   PixelHJ is used here only as a filter on a fixed path pilot, with no look-ahead planning.
   Planning with its value function is expected to find much faster trajectories (future work).
4. **OCR does not help in these rooms.** At every cap it collides within a flight or two of no filter
   (0, 3, 13 and 18 of 20 at 1, 2, 3 and 5 m/s, against 0, 3, 11 and 18). At 2 m/s it acts on 3 % of steps,
   at 5 m/s on 25 %. This matches the route results
   ([../../results/summary_routes/ocr_fully_observed.md](../../results/summary_routes/ocr_fully_observed.md)):
   OCR's single-integrator model keeps no braking margin.
5. **The same holds on the 30 route-room routes** (rooms 182, 39, 55; analytic simulator, faithful OCR on the
   exact clearance; [route_speed_sweep.json](route_speed_sweep.json), from `baselines/ocr/depth/analytic_table.py`
   over `baselines/results/ocr_depth/analytic/`):

   | Arm | 1 m/s | 2 m/s | 3 m/s | 5 m/s |
   |---|---|---|---|---|
   | No filter, collisions | 0/30 | 2/30 | 6/30 | 22/30 |
   | OCR, collisions | 0/30 | 1/30 | 7/30 | 23/30 |

   PixelHJ (uncapped): 0/30. Here a fixed 1 m/s reaches the goal faster than PixelHJ (7.8 s against 9.4 s);
   in the density rooms they take about the same time.
6. **In the paper:** Fig. 5 ([fig_density.pdf](fig_density.pdf), from [../plot_density_fig.py](../plot_density_fig.py),
   room `shuffled1`) and Table II: success, collisions, mean speed and the speed–clearance correlation ρ per
   speed cap, both room sets ([speed_stats.md](speed_stats.md), from [../speed_stats.py](../speed_stats.py)).
7. **Speed follows clearance, measured.** ρ is the Spearman correlation between speed and true clearance over
   every step of every flight. PixelHJ: 0.79 (routes) and 0.82 (density rooms); every fixed cap, with or without
   OCR, at most 0.37. PixelHJ's median speed is 6–8× higher where clearance exceeds 1 m than below 0.5 m
   (0.33 → 2.58 m/s in the density rooms); every fixed cap is within 16 % (0.84–1.13×). A standard deviation of
   speed does not separate the two, because it also grows with acceleration, turns and crashes (no filter at
   5 m/s: 1.6–1.8 m/s, above PixelHJ's 0.66–1.03).

## Caveats

- **Analytic simulator only.** These are not AirStack (PX4) flights. Earlier route results tracked
  between the two, but the density rooms were not flown in AirStack.
- **Outside the training rooms.** The network was trained on 8 m rooms. Here it sees an 8 m ego cube
  of a 16 m room, treats everything outside the cube as blocked, and is rebuilt as the drone moves.
  Pillar radii and band densities stay within the training range, and pillars run floor to ceiling
  as in training. Twenty flights with no collisions bound the collision rate at 0.14, not at zero.
- **Half the high-speed collisions are far-wall overshoots**, not pillar strikes. After the last
  band, the drone turns toward the goal and cannot stop in the 3 m before the wall. They are real
  collisions, but they come from braking and turning, not from density. At 2 m/s, every collision
  is a pillar graze in the dense band.
- **The 2 m/s collisions are shallow** (at most 0.04 m of penetration). A slightly larger margin on
  the pilot might remove them. PixelHJ's 0.30 m minimum clearance includes the margins its flight
  settings add, which the fixed-speed arms do not have.

## Compute

- PixelHJ took about 5–8 min per flight (value function plus render each step).
- Baselines took about 1–2 min per flight. That needed an exact cache of the pilot's bound (see
  `cache_bound` in density_fly.py), which gives identical flights.
- Everything ran on the local GPU. OSMO was tried ([osmo_submit.py](../osmo_submit.py),
  [osmo/density.yaml](../osmo/density.yaml), with inputs and outputs on S3 under the `airlab-s3`
  credential). It was slower (11 min per flight on 10 CPUs). OSMO's fair-use quota also allows only
  one running workflow per user, so parallel workflows sat parked, and the run was finished locally.
