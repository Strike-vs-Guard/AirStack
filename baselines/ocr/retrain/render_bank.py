#!/usr/bin/env python3
"""OCR v3D, scans: render a bank of lidar range images per room (see ocr3d_data.py).

For every room folder under --reference (with field.npz from build_fields.py), sample --per-room
free drone poses (position, yaw, tilt) and render the OS0 range image each sees. Saved as
<out>/room<seed>.npz: images (float16 [N, rows, cols]), pos, yaw, tilt, plus params.json.

    python3 render_bank.py --reference baselines/results/ocr_v3d/reference \
        --out baselines/results/ocr_v3d/bank --per-room 4000 --val-per-room 1000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ocr3d_data as D  # noqa: E402

VAL = {182, 39, 55}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-room", type=int, default=4000)
    ap.add_argument("--val-per-room", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scan, pose = D.ScanParams(), D.PoseParams()
    renderer = D.Renderer(scan, dev)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "params.json").write_text(D.params_json(scan=scan, pose=pose))
    for folder in sorted(args.reference.glob("room*")):
        seed = int(folder.name[4:])
        out = args.out / f"{folder.name}.npz"
        if out.exists() and not args.overwrite:
            print(f"{folder.name}: kept", flush=True)
            continue
        room = D.Room(folder, dev, value=False)
        n = args.val_per_room if seed in VAL else args.per_room
        gen = torch.Generator(device=dev).manual_seed(args.seed * 100003 + seed)
        pos, yaw, tilt = D.sample_poses(room, n, pose, gen)
        imgs = torch.cat([renderer.render(room, pos[k:k + args.batch], yaw[k:k + args.batch], tilt[k:k + args.batch])
                          for k in range(0, n, args.batch)])
        np.savez_compressed(out, images=imgs.half().cpu().numpy(), pos=pos.cpu().numpy(),
                            yaw=yaw.cpu().numpy(), tilt=tilt.cpu().numpy())
        print(f"{folder.name}: {n} scans, {(imgs >= scan.max_range).float().mean():.1%} empty cells", flush=True)


if __name__ == "__main__":
    main()
