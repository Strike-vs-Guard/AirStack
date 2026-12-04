#!/usr/bin/env python3
"""OCR-depth, calibration: upstream's conformal bound (scripts/calibrate_value_network.py) on the
held-out rooms (ocrd.CALIBRATION, never the test rooms).

Errors pred - true at queries near the body (upstream: --rel-radius 0.1, where the filter evaluates),
from images at fresh training-distribution poses (train_ocrd.py), --samples of them. For each epsilon
the error bound is the order statistic that, with probability >= 1 - beta (1e-12, upstream's), the
network over-predicts by more than it at most epsilon of the time (Beta order-statistic bound,
upstream's compute_error_bound); calibration_adjustment = -bound. Writes calibration.json with the
chosen epsilon's adjustment (--epsilon, default 0.05) and the whole table.

    python3 baselines/ocr/depth/calibrate_ocrd.py --checkpoint baselines/results/ocr_depth/train/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.stats as stats
import torch

import ocrd as O
from scene import DepthCamera, euler_rotation, network_image


def error_bound(errors: np.ndarray, epsilon: float, beta: float) -> "float | None":
    """Upstream's compute_error_bound on sorted errors."""
    n = len(errors)
    idx = np.arange(int(0.9 * n), int(0.999 * n))
    eps = 1 - stats.beta.ppf(beta, idx, n - idx + 1)
    ok = np.nonzero(eps <= epsilon)[0]
    return None if len(ok) == 0 else float(errors[idx[ok[0]]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: calibration.json next to the checkpoint")
    ap.add_argument("--pixelhj", default=O.default_pixelhj())
    ap.add_argument("--samples", type=int, default=2_000_000)
    ap.add_argument("--queries", type=int, default=500, help="per image")
    ap.add_argument("--rel-radius", type=float, default=0.1, help="upstream's")
    ap.add_argument("--beta", type=float, default=1e-12, help="upstream's")
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, meta = O.load_checkpoint(str(args.checkpoint), dev)
    cfg, camera = O.pixelhj_setup(args.pixelhj)
    cam = DepthCamera(camera, dev)
    rooms = O.torch_rooms(cfg, O.CALIBRATION, dev)
    pose = O.PoseParams(**meta["pose"])
    q = O.QueryParams(near_share=1.0, near_radius=args.rel_radius)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    errors, values = [], []
    per_room = 20
    while sum(len(e) for e in errors) < args.samples:
        for room in rooms:
            pos, yaw, pitch, roll = O.sample_poses(room, per_room, pose, gen)
            origin, rot = cam.pose(pos, euler_rotation(yaw, pitch, roll))
            imgs = network_image(cam.render(room, origin, rot), cam.far)
            off = O.sample_offsets(per_room, args.queries, q, gen, dev)
            v, _ = O.labels(room, pos, yaw, off)
            dbar = torch.rand(per_room, 2, generator=gen, device=dev) * torch.tensor(O.DBAR_MAX, device=dev)
            with torch.no_grad():
                pred = model(imgs, O.state_inputs(off, pitch, roll, dbar))
            errors.append((pred - v).flatten().cpu().numpy())
            values.append(v.flatten().cpu().numpy())
    err = np.sort(np.concatenate(errors)[: args.samples])
    table = {}
    for eps in np.linspace(0.01, 0.1, 10):
        b = error_bound(err, float(eps), args.beta)
        table[f"{eps:.2f}"] = None if b is None else -b
        print(f"epsilon {eps:.2f}: error bound {b if b is None else f'{b:+.4f}'} -> calibration_adjustment "
              f"{'N/A' if b is None else f'{-b:+.4f}'}")
    chosen = error_bound(err, args.epsilon, args.beta)
    out = {"calibration_adjustment": -chosen, "epsilon": args.epsilon, "beta": args.beta, "rel_radius": args.rel_radius,
           "samples": len(err), "rooms": O.CALIBRATION, "table": table,
           "error_quantiles": {f"{p}": float(np.quantile(err, p)) for p in (0.01, 0.1, 0.5, 0.9, 0.99)},
           "mae": float(np.abs(err).mean()), "checkpoint": str(args.checkpoint)}
    path = args.out or args.checkpoint.parent / "calibration.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("calibration_adjustment", "epsilon", "mae", "error_quantiles")}), f"-> {path}")


if __name__ == "__main__":
    main()
