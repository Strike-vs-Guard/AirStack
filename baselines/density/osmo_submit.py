#!/usr/bin/env python3
"""Submit the density flights to OSMO, uploading everything they need, and fetch the results.

    python3 baselines/density/osmo_submit.py submit --arms "none:1 none:3" --run-name density_v13
    python3 baselines/density/osmo_submit.py fetch density_v13 --into baselines/results/density/full

`submit` stages a folder (PixelHJ at --pixelhj's utils, scripts, configs and scene_layouts plus the
network run; baselines/density, baselines/ocr/depth, ocr3d_routes.py, retrain/ocr3d_model.py and
upstream OCR's utils), uploads it to S3_ROOT/<run name>/in (needs OSMO's DATA credential for the
bucket) and submits osmo/density.yaml. `fetch` downloads S3_ROOT/<run name>/out and merges the
flights into --into, never overwriting a flight already there.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PARTS = ["density/density_room.py", "density/density_fly.py", "ocr/depth", "ocr/ocr3d_routes.py",
         "ocr/retrain/ocr3d_model.py", "ocr/observation-conditioned-reachability/utils"]


NETWORK = "network/latest/latest/20261130T183639Z_seed0"
S3_ROOT = "s3://dsta_osmo_dataset/ajong/density/"


def stage(pixelhj: Path, run_name: str) -> Path:
    """The folder the task receives as /osmo/run/workspace/in."""
    out = Path(tempfile.gettempdir()) / f"density_osmo_{run_name}" / "in"
    if out.exists():
        shutil.rmtree(out)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "*.png")
    for part in ("utils", "scripts", "configs", "scene_layouts"):
        shutil.copytree(pixelhj / part, out / "PixelHJ" / part, ignore=skip)
    shutil.copytree(pixelhj / NETWORK, out / "PixelHJ" / NETWORK)
    for part in PARTS:
        src, dest = BASE / part, out / "code" / "baselines" / part
        if src.is_dir():
            shutil.copytree(src, dest, ignore=skip)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    return out


def submit(args: argparse.Namespace) -> None:
    staging = stage(args.pixelhj, args.run_name)
    print(f"staged {staging}", flush=True)
    if not args.dry_run and not args.no_upload:
        subprocess.run(["osmo", "data", "upload", f"{S3_ROOT}{args.run_name}/", str(staging)], check=True)
    cmd = ["osmo", "workflow", "submit", str(Path(__file__).parent / "osmo" / "density.yaml"), "--pool", args.pool,
           "--set-string", f"run={args.run_name}", f"tag={args.tag}", f"s3_root={S3_ROOT}",
           f"arms={args.arms}", f"rooms={args.rooms}", f"routes={args.routes}", f"workers={args.workers}",
           f"cpu={args.cpu}", f"platform={args.platform}"]
    if args.dry_run:
        cmd.append("--dry-run")
    subprocess.run(cmd, check=True)


def fetch(args: argparse.Namespace) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="density_fetch_"))
    subprocess.run(["osmo", "data", "download", f"{S3_ROOT}{args.run_name}/", str(tmp)], check=True)
    added = 0
    for src in [p.parent for p in tmp.rglob("units.txt")]:
        added += merge(src, args.into, args.into.parent / f"osmo_logs_{args.run_name}" / src.name)
    print(f"added {added} flights to {args.into}")


def merge(src: Path, into: Path, logs: Path) -> int:
    """Copy src's flights and rooms into `into` (never over a file already there) and its logs to `logs`."""
    added = 0
    for f in src.glob("*/route*/*.json"):
        dest = into / f.relative_to(src)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            added += 1
    for f in src.glob("*/room.json"):
        dest = into / f.relative_to(src)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
    logs.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.txt"):
        shutil.copy2(f, logs / f.name)
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--arms", required=True)
    s.add_argument("--rooms", default="0 1 2 3 4")
    s.add_argument("--routes", default="0 1 2 3")
    s.add_argument("--run-name", required=True)
    s.add_argument("--tag", default="all", help="names this workflow's output folder (out_<tag>), for several workflows on one upload")
    s.add_argument("--no-upload", action="store_true", help="reuse the run's upload")
    s.add_argument("--workers", default="8")
    s.add_argument("--pool", default="airstack")
    s.add_argument("--platform", default="default", help="the pool's node platform (`osmo resource list --pool airstack`), e.g. a100")
    s.add_argument("--cpu", default="10")
    s.add_argument("--pixelhj", type=Path, required=True, help="PixelHJ at the flown commit (a git archive of 413702e)")
    s.add_argument("--dry-run", action="store_true")
    f = sub.add_parser("fetch")
    f.add_argument("run_name")
    f.add_argument("--into", type=Path, required=True)
    args = ap.parse_args()
    submit(args) if args.cmd == "submit" else fetch(args)


if __name__ == "__main__":
    main()
