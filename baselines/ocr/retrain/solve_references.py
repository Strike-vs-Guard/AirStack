#!/usr/bin/env python3
"""OCR v3D training labels: PixelHJ's fully observed 3D reference solve of each room.

Calls PixelHJ's own `scripts/pipeline/solve.py: solve_reference` (true_map -> reference_value:
the governed value on [p (3), u (3), zeta], 41^3 x 11^3 x 3, braking floor, 4 s horizon) with the
settings solve.py builds from the config, so the labels are PixelHJ's by construction. Writes
<out>/room<seed>/reference.npz + reference.json, the layout of PixelHJ's solve runs.

In PixelHJ's image, PixelHJ mounted at /workspace/PixelHJ, as your user (files stay yours):
    docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp \
        -v ~/Development/PixelHJ:/workspace/PixelHJ:ro -v $PWD/baselines:/baselines \
        -w /workspace/PixelHJ airlab-docker.andrew.cmu.edu/phj/pixelhj:latest \
        python /baselines/ocr/retrain/solve_references.py \
        --config scripts/airstack/net_config_17room.yaml --split train --out /baselines/results/ocr_v3d/reference
"""

import os
import sys

PIXELHJ = os.environ.get("PIXELHJ", "/workspace/PixelHJ")
sys.path[:0] = [os.path.join(PIXELHJ, "scripts", "pipeline"), PIXELHJ]
import solve as S  # noqa: E402  (configures JAX on import)

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=("train", "val"), default="train")
    ap.add_argument("--rooms", type=int, nargs="*", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--jax-platform", default="cuda")
    ap.add_argument("--jax-preallocate", default="false")
    args = ap.parse_args()
    config = S.load_config(S.ExperimentConfig, args.config, [])
    tube = S.fit_tube(config.plant.lee, config.plant.tube, config.domain.agent_radius)
    settings = S.governed_settings(config.governed, tube, config.plant.tube)
    seeds = args.rooms or list(getattr(config.splits, args.split))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(seeds)} rooms: {seeds}; settings {settings}", flush=True)
    for seed in seeds:
        S.solve_reference(config, settings, args.out, seed, args.overwrite)


if __name__ == "__main__":
    main()
