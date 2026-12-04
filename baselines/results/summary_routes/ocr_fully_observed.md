# PixelHJ vs faithful OCR vs no filter, fully observed (validation rooms 182, 39, 55)

Flown 2026-12-04. The same 30 success-rate routes, path pilot and settings as the main route comparison
([results_summary.md](results_summary.md)); only the safety filter differs. "Fully observed" means every method
sees the true room: PixelHJ's `network_full` arm reads the complete map, and OCR's rule reads the exact
clearance and its gradient, so OCR has no network or perception error.

## Takeaways

1. **PixelHJ is still the only method with zero collisions: 30/30 on AirStack and 30/30 on the analytic sim.**
2. **Faithful OCR at the drone's speed is no better than no filter: 5/30 against 8/30 on AirStack, 7/30
   against 8/30 on the analytic sim.** Its rule acts, but too late. On the 4 routes where the two disagree, no
   filter succeeds and OCR collides every time (sign test p ≈ 0.13: a tendency, not a significant ranking).
3. **The cause is OCR's model, not its threshold or disturbance bound.** OCR treats the drone as a single
   integrator (it sets its velocity instantly) and leaves the tracking error to an estimated disturbance capped at
   1 m/s. At up to 5 m/s with 6 m/s² of braking, the drone needs about 2 m to stop. OCR steps in only within its
   0.35 m threshold, and the disturbance estimate sits at its cap on every collision route. Raising the cap to
   2.5 or 4 m/s changes nothing (7/30 each).
4. **In its own speed range OCR works, but slowing down does almost all of the work.** With speed capped at
   2 m/s (the paper's legged-robot regime), OCR reaches 29/30, and no filter at the same cap reaches 28/30. The two
   differ on one route.
5. **PixelHJ's speed depends on clearance, which a fixed speed limit cannot copy.** Its median speed is 0.31 m/s
   within 0.3–0.5 m of an obstacle and 2.2 m/s beyond 1.2 m, peaking at 4.2 m/s. The 2 m/s cap flies 2 m/s
   everywhere, including the tightest spots, where its collisions happen. PixelHJ averages 1.0 m/s
   (9.4 s to the goal) against the cap's 1.9 m/s (4.1 s), so the speed–safety trade-off against fixed caps is
   the open question for the paper.

## AirStack (Isaac Sim + PX4, true state)

| Method | Success | Collision | 95 % upper bound on collision rate | Mean speed | Mean time to goal (successes) |
|---|---|---|---|---|---|
| **PixelHJ** (`network_full`) | **30/30** | **0** | 0.10 | 1.05 m/s | 9.9 s |
| No filter | 8/30 | 22 | 0.86 | 2.98 m/s | 2.1 s |
| OCR, fully observed | 5/30 | 25 | 0.93 | 2.80 m/s | 2.1 s |

Per route: [fully_observed_airstack.csv](fully_observed_airstack.csv). PixelHJ and no filter are the main
comparison's flights; OCR was flown with PixelHJ at dev `413702e` (as they were), in one batch, at a median
step time of about 34 ms (control step 50 ms).

Least clearance is not a useful statistic here. A drone that loses control on AirStack sometimes climbs out
through the ceiling, which Isaac does not stop (no filter −39 m, OCR −7.4 m on room 182 route 7, which rose to
15 m before reaching its goal). Use collision and success rates.

## Analytic simulator (PixelHJ's `AnalyticSimulator`, same routes)

| Method | Success | Collision | 95 % upper bound on collision rate | Mean speed | Mean time to goal |
|---|---|---|---|---|---|
| **PixelHJ** (`network_full`) | **30/30** | **0** | 0.10 | 1.02 m/s | 9.4 s |
| No filter, 5 m/s | 8/30 | 22 | 0.86 | 3.19 m/s | 2.1 s |
| OCR, 5 m/s, d̄ ≤ 1 m/s (upstream) | 7/30 | 23 | 0.89 | 3.09 m/s | 2.1 s |
| OCR, 5 m/s, d̄ ≤ 2.5 m/s | 7/30 | 23 | 0.89 | 3.07 m/s | 2.1 s |
| OCR, 5 m/s, d̄ ≤ 4 m/s | 7/30 | 23 | 0.89 | 3.17 m/s | 2.1 s |
| No filter, 2 m/s cap | 28/30 | 2 | 0.20 | 1.88 m/s | 4.1 s |
| OCR, 2 m/s cap | 29/30 | 1 | 0.15 | 1.88 m/s | 4.2 s |

Per route, every arm: [fully_observed_analytic.json](fully_observed_analytic.json). No filter at 2 m/s is OCR's
runner with the threshold set so it never acts. Of the 2 m/s collisions, room 39 route 2 enters about 0.1 m
under both arms; room 55 route 4 grazes (−0.02 m) without OCR and is clean with it.

### Speed against clearance (analytic sim, all 30 routes, median speed in each band)

| Clearance | Share of PixelHJ's time | PixelHJ | No filter, 2 m/s cap | No filter, 5 m/s |
|---|---|---|---|---|
| < 0 (in collision) | 0 % | – | 0.68 m/s | 2.27 m/s |
| 0–0.3 m | 0 % | 1.17 m/s | 1.97 m/s | 3.54 m/s |
| 0.3–0.5 m | 19 % | 0.31 m/s | 2.06 m/s | 3.49 m/s |
| 0.5–0.8 m | 44 % | 0.68 m/s | 2.05 m/s | 2.90 m/s |
| 0.8–1.2 m | 29 % | 1.37 m/s | 2.08 m/s | 2.89 m/s |
| > 1.2 m | 8 % | 2.23 m/s | 2.06 m/s | 3.77 m/s |

## How OCR fails: room 182 route 1 (no filter succeeds, OCR collides)

1. Step 21: diving at a beam at −2.9 m/s vertically, 0.28 m away, OCR commands +0.6 m/s up. The actual vertical
   velocity is still −2.9 a step later and −2.35 two steps after. The drone clears the beam by 0.17 m, the same
   margin as without a filter.
2. That brief correction bends the path enough to miss the goal radius, and the pilot carries on towards the wall.
3. Steps 44–46: OCR commands +4 m/s away from the wall while the drone still moves about 2 m/s towards it. It
   collides two steps later.

The corrections point the right way but arrive about a second too late. They nudge the path rather than save it.

## Reconciling with the OCR paper

The paper's results are on a quadruped with a 2D lidar at about 1–2 m/s, modelled as a planar Dubins car. A
legged robot's velocity controller tracks commands quickly, so the tracking error really does fit inside a
1 m/s disturbance bound, and the guarantee holds. That premise doesn't transfer to a 5 m/s drone braking at
6 m/s². The braking margin is absent from OCR's model, and it lives in the second-order dynamics PixelHJ
certifies. At 2 m/s, closer to the paper's regime, OCR is collision-free on 29/30 routes, consistent with the
paper.

## OCR as configured (faithful to upstream)

- **Model:** p' = v + d, |v| ≤ 5 m/s, |d_xy| ≤ d̄_xy, |d_z| ≤ d̄_z. Value V = signed distance − 0.1 m body radius,
  exact for any d̄ below the speed limit.
- **Filter:** upstream's least-restrictive QP, min |v − v_nom|² + k s², subject to ∇V·v ≥ d̄_xy|∇_xyV| +
  d̄_z|∂_zV| − s and |v| ≤ v_max, applied when V ≤ 0.35 (upstream's threshold); slack weight k = 1000
  (upstream's). The QP's velocity goes through PixelHJ's governed reference to PX4.
- **Disturbance:** upstream's online estimator (2 s prediction, 10 s window, coverage 0.8, 2σ), capped at
  (1, 1) m/s, half the cap until the prediction horizon fills.
- **Threshold check** (training rooms only, exact value, 12 routes): at 5 m/s, threshold 0.35 gives 5/12, 1.0
  gives 3/12 and 2.0 gives 1/12, so a larger threshold is worse. At a 2 m/s cap OCR gives 11/12 (one 5 mm graze)
  and no filter 11/12 (one −0.14 m). The test rooms were never used for tuning.

## Partial observability (parked)

Started first, then set aside as a problem for later work (active perception):

- **Faithful depth-camera OCR.** Upstream's depth-image value network (ResNet + SIREN), retrained on PixelHJ's
  192×108, 87° depth camera rendered from the true room in 17 training rooms. At 30,000 steps the validation
  value MSE is 0.118 (0.082 near the drone). It is kept, not calibrated and not flown on the test routes.
- **PixelHJ's camera-map arm stalls on these routes.** It counts unseen space as an obstacle, and its camera
  sees only ±28° vertically while the routes change height by 3–7 m. On the analytic sim it timed out on 11 of
  12 routes with no collision. It reached the goal only on the flattest route, which it also reached on a
  levelled version in 8.15 s.

## Files and commands

Code: [../../ocr/depth/](../../ocr/depth/README.md). Raw flights (git-ignored):
`baselines/results/ocr_depth/` and PixelHJ's `routes_plan/full_ocr_exact/`.

```bash
# AirStack batch, fully observed OCR (about 40 min for 30 routes)
python3 baselines/ocr/depth/camera_routes.py batch --plan $PIXELHJ/routes_plan/full_ocr_exact/plan.json --name full_ocr_exact
# analytic sim, one room: OCR, OCR at a 2 m/s cap, no filter at a 2 m/s cap
python3 baselines/ocr/depth/camera_routes.py check --plan $PIXELHJ/routes_plan/full_ocr_exact/plan.json --room 182 \
    --routes 0 1 2 3 4 5 6 7 8 9 --out baselines/results/ocr_depth/analytic/ocr_exact [--speed-cap 2] [--threshold -1000]
# analytic sim, PixelHJ and no filter with deploy's own fly
python3 baselines/ocr/depth/analytic_deploy.py --plan $PIXELHJ/routes_plan/phj_full/plan.json --room 182 \
    --out baselines/results/ocr_depth/analytic/network_full
python3 baselines/ocr/depth/analytic_table.py network_full none ocr_exact never_cap2 ocr_exact_cap2
```
