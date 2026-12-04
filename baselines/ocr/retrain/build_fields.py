#!/usr/bin/env python3
"""OCR v3D, scans: each room's 3D distance field, for rendering what the lidar sees.

The field comes from PixelHJ's fully observed voxel map (`true_map`, 0.05 m voxels), the map the
reference value (the labels) was solved on, so the scans and the labels describe the same room.
A voxel is occupied unless free; the walls, floor and ceiling are occupied beyond the box. The
field is the free voxels' distance to the nearest occupied voxel centre less half a voxel (m),
-half a voxel inside. Saved as <reference>/room<seed>/field.npz.

    python3 build_fields.py --reference baselines/results/ocr_v3d/reference
Needs PixelHJ importable (host).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--config", default=None, help="default: <pixelhj>/scripts/airstack/net_config_17room.yaml")
    ap.add_argument("--pixelhj", type=Path, default=Path.home() / "Development/PixelHJ")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.pixelhj))
    from utils.config import load_config
    from utils.experiment_config import ExperimentConfig
    from utils.governed.room import sample_room
    from utils.governed.voxels import FREE, true_map, voxel_settings

    config = load_config(ExperimentConfig, args.config or str(args.pixelhj / "scripts/airstack/net_config_17room.yaml"), [])
    vs = voxel_settings(config)
    xs, ys, zs = vs.axes()
    res = float(vs.resolution)
    for folder in sorted(args.reference.glob("room*")):
        out = folder / "field.npz"
        if out.exists() and not args.overwrite:
            print(f"{folder.name}: kept", flush=True)
            continue
        seed = int(folder.name[4:])
        occupied = true_map(sample_room(config.domain, config.room, seed), vs).codes != FREE
        padded = np.pad(occupied, 1, constant_values=True)
        dist = distance_transform_edt(~padded) * res - res / 2
        dist[padded] = -res / 2
        np.savez_compressed(out, dist=dist.astype(np.float16), res=np.float64(res),
                            origin=np.array([xs[0] - res, ys[0] - res, zs[0] - res]))
        print(f"{folder.name}: field {dist.shape}, {occupied.mean():.1%} occupied", flush=True)


if __name__ == "__main__":
    main()
