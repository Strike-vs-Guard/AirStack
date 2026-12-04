#!/usr/bin/env python3
"""OCR v3D, calibration: the network margin by PixelHJ's rule, on the validation rooms.

PixelHJ (utils/governed/settings.py flight_threshold, utils/governed/metrics.py) raises a network's
flight threshold by `network_margin`, the rise that keeps its false-safe rate (prediction at or
above the threshold where the truth is below zero, over all scored states) at the stated level.
Here the states are drawn from the validation rooms (182, 39, 55) as training draws them (scans of
the bank, queries around the drone, values resampled to PixelHJ's density), the flight threshold is
PixelHJ's 0.02 + hover_margin 0.06, and the margin is the smallest m >= 0 with
mean(pred - m >= threshold and truth < 0) <= --target. The flight subtracts m from the network's
value (ocr3d_teleop.py --calibration). Also reported: PixelHJ's error metrics at m and the same on
queries at the drone (what the filter evaluates).

    python3 calibrate_ocr3d.py --checkpoint baselines/results/ocr_v3d/train/best.pt \
        --reference baselines/results/ocr_v3d/reference --bank baselines/results/ocr_v3d/bank
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ocr3d_data as D  # noqa: E402
import ocr3d_model as M  # noqa: E402

VAL = [182, 39, 55]


def metrics(pred: np.ndarray, truth: np.ndarray, threshold: float, band: float = 0.05) -> dict:
    """PixelHJ's error_metrics (utils/governed/metrics.py) on all given states."""
    err = pred - truth
    edge = np.abs(truth) < band
    acc, ok = pred >= threshold, truth >= threshold
    return {"states": int(len(err)), "rmse_mm": float(1e3 * np.sqrt(np.mean(err ** 2))),
            "mae_mm": float(1e3 * np.mean(np.abs(err))),
            "edge_mae_mm": float(1e3 * np.mean(np.abs(err[edge]))) if edge.any() else None,
            "p99_overestimate_mm": float(1e3 * np.percentile(np.maximum(err, 0), 99)),
            "p99_underestimate_mm": float(1e3 * np.percentile(np.maximum(-err, 0), 99)),
            "false_safe_rate": float(np.mean(acc & (truth < 0))),
            "wrong_decision_rate": float(np.mean(acc != ok)),
            "false_unsafe_rate": float(np.mean(~acc & ok)),
            "true_unsafe_rate": float(np.mean(truth < 0))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=0.08, help="flight threshold: 0.02 + hover_margin 0.06")
    ap.add_argument("--target", type=float, default=1e-3, help="false-safe rate to keep (PixelHJ: 0.1 %%)")
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--images", type=int, default=64)
    ap.add_argument("--queries", type=int, default=512)
    ap.add_argument("--keep", type=int, default=128)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=None, help="default: calibration.json next to the checkpoint")
    args = ap.parse_args()
    dev = torch.device("cuda")
    model, meta = M.load_checkpoint(str(args.checkpoint), dev)
    scan, qp = D.ScanParams(**meta["scan"]), D.QueryParams(**meta["query"])
    settings = meta["settings"]
    rooms = [D.Room(args.reference / f"room{s}", dev) for s in VAL]
    bank = D.Bank([args.bank / f"room{s}.npz" for s in VAL], dev)
    labels = D.Labels(rooms)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    preds, truths, ego = [], [], []
    with torch.no_grad():
        for _ in range(args.batches):
            idx = torch.randint(len(bank.yaw), (args.images,), generator=gen, device=dev)
            e, world, inp = D.queries(bank, idx, args.queries, qp, settings, scan, gen)
            v, _ = labels(bank.room[e], world)
            pick = D.value_resample(v, args.keep * args.images, gen)
            e, inp, v = e[pick], inp[pick], v[pick]
            uniq, inv = torch.unique(e, return_inverse=True)
            pred = model.head(model.encode(bank.images[uniq])[inv], inp)
            preds.append(pred.cpu().numpy()); truths.append(v.cpu().numpy())
            ego.append((torch.linalg.norm(inp[:, :3], dim=-1) < 1e-6).cpu().numpy())
    pred, truth, ego = np.concatenate(preds), np.concatenate(truths), np.concatenate(ego)
    unsafe = truth < 0
    # false-safe(m) = mean(pred - m >= thr & unsafe): the smallest m is a quantile of the unsafe preds
    over = np.sort(pred[unsafe] - args.threshold)[::-1]
    allowed = int(np.floor(args.target * len(pred)))
    margin = max(0.0, float(over[allowed]) + 1e-6) if allowed < len(over) else 0.0
    out = {"margin": margin, "threshold": args.threshold, "target": args.target, "checkpoint": str(args.checkpoint),
           "val_rooms": VAL, "seed": args.seed,
           "false_safe_rate_no_margin": float(np.mean((pred >= args.threshold) & unsafe)),
           "all": metrics(pred - margin, truth, args.threshold),
           "at_drone": metrics(pred[ego] - margin, truth[ego], args.threshold),
           "all_no_margin": metrics(pred, truth, args.threshold)}
    path = args.out or args.checkpoint.parent / "calibration.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
