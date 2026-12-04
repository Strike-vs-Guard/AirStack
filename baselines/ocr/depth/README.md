# Faithful OCR: single-integrator model, online disturbance bound, depth camera or exact value

Results: [../../results/summary_routes/ocr_fully_observed.md](../../results/summary_routes/ocr_fully_observed.md).

OCR as upstream formulates it, on PixelHJ's routes:

- The robot is a single integrator, p' = v + d, with the velocity-tracking error carried in the disturbance d.
- The disturbance bound d̄ is estimated online by upstream's estimator.
- Upstream's least-restrictive QP acts on the velocity.

The value comes from one of two sources:

- **Depth-image network (`ocr_depth`):** upstream's network on PixelHJ's limited-field-of-view depth camera.
  This is partial observability, parked for now.
- **Exact clearance (`ocr_exact`):** the true clearance and its gradient. This is the fully observed comparison.

## Files

| File | What |
|---|---|
| `scene.py` | PixelHJ's room in torch (`TorchRoom`: distance, clearance) and a sphere-traced depth camera matching PixelHJ's camera model (Triton kernel, 2–10 ms per image) |
| `ocrd.py` | Formulation, constants, training poses and queries, the network (upstream's DepthImageValueNN with 7 state inputs) |
| `train_ocrd.py` | Trains the depth network on images rendered on the fly in OCR v3D's 17 training rooms |
| `calibrate_ocrd.py` | Upstream's conformal calibration on held-out rooms |
| `ocrd_filter.py` | Disturbance estimator (`Disturbance3D`), the exact ball-constrained QP (`solve_ball_qp`), `DepthOCR` and `ExactDepthOCR` |
| `camera_routes.py` | Route runner. `plan`, `check` (analytic sim), `fly` (one AirStack session) and `batch` (all sessions), for methods `network` (PixelHJ camera map), `ocr_depth`, `ocr_exact` and `none` |
| `routes/fly.sh` | One AirStack session, adapted from PixelHJ's `scripts/airstack/fly.sh` |
| `threshold_check.py` | OCR's rule on the exact value in the training rooms, at given thresholds and speed caps |
| `analytic_deploy.py` | Flies a route plan with deploy's own `fly` on the analytic sim (PixelHJ `network_full`, no filter) |
| `analytic_table.py` | Success, collision and speed per arm, plus a route-by-route table, on the analytic sim |

## Flags worth knowing

- `--speed-cap V`: OCR's speed limit, which caps both the pilot's desired velocity and the QP's speed ball.
  With `--threshold -1000` OCR never acts, which gives no filter at that speed cap.
- `--dbar-max XY Z`: the cap on the estimated disturbance bound (upstream's is 1, 1). Exact value only, because
  the network was trained on d̄ in [0, 1].
- `--full-routes` (plan): Patrick's routes, the main comparison's. Without it the routes use the network arm's
  take-off rule.

## AirStack notes

- `routes/fly.sh` copies PixelHJ from `PIXELHJ`. The OCR batch ran from a `git archive` of dev `413702e`, with
  `solve/` symlinked from the working tree, because the shared PixelHJ checkout carried another experiment's
  uncommitted edits. Set `PIXELHJ_REV` so `meta.txt` records the commit.
- If H3's `pegasus_odometry_noise.patch` is applied to Pegasus, `fly.sh` counts it as the true-odometry patch,
  which it builds on, and passes `PEGASUS_ODOM_NOISE_P=0` and `_V=0`, so the noise is off.
