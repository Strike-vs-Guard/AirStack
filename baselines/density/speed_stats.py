#!/usr/bin/env python3
"""Success, collisions and speed per arm and speed cap, in the density rooms and on the 30 route-room
routes, all on the analytic simulator: the paper's Table II.

Speed is the drone's speed at every 50 ms step of every flight (each flight ends at the goal or at its time
limit), pooled over the arm's flights. Whether speed follows clearance is measured by
- rho: the Spearman rank correlation between speed and true clearance over those steps (near 0 when speed
  ignores the obstacles, near 1 when the drone is fast exactly where it has room);
- ratio: median speed where clearance exceeds 1 m over median speed where it is 0 to 0.5 m.
The standard deviation is kept in the JSON, but it also grows with acceleration, turns and crashes.
Success: reached the goal with no step of negative true clearance.

    python3 baselines/density/speed_stats.py --out baselines/density/summary/speed_stats
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

BASE = Path(__file__).resolve().parents[1]
DT = 0.05
# (arm, cap): (density-room flight name, route-room folder under results/ocr_depth/analytic)
ARMS = [("No filter", 1, "none_v1", "never_cap1"), ("No filter", 2, "none_v2", "never_cap2"),
        ("No filter", 3, "none_v3", "never_cap3"), ("No filter", 5, "none_v5", "none"),
        ("OCR", 1, "ocr_v1", "ocr_exact_cap1"), ("OCR", 2, "ocr_v2", "ocr_exact_cap2"),
        ("OCR", 3, "ocr_v3", "ocr_exact_cap3"), ("OCR", 5, "ocr_v5", "ocr_exact"),
        ("Ours", None, "pixelhj", "network_full")]


def stats(files: "list[str]") -> dict:
    speeds, clearances, success, collided = [], [], 0, 0
    for f in files:
        r = json.load(open(f))
        p = np.array(r["record"]["position"], float)
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / DT  # step k: from position k to k + 1
        c = np.array(r["record"]["true_clearance"], float)[1:len(v) + 1]  # clearance at the step's end
        speeds.append(v[:len(c)])
        clearances.append(c)
        hit = r["summary"]["collision_steps"] > 0
        collided += hit
        success += (r["summary"]["reached_at"] is not None) and not hit
    v, c = np.concatenate(speeds), np.concatenate(clearances)
    tight, room = v[(c >= 0) & (c < 0.5)], v[c > 1.0]
    return {"n": len(files), "success": int(success), "collided": int(collided),
            "speed_mean": float(v.mean()), "speed_std": float(v.std()), "rho": float(spearmanr(v, c)[0]),
            "speed_tight": float(np.median(tight)), "speed_open": float(np.median(room)),
            "ratio": float(np.median(room) / np.median(tight))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--density", type=Path, default=BASE / "results" / "density" / "full")
    ap.add_argument("--routes", type=Path, default=BASE / "results" / "ocr_depth" / "analytic")
    ap.add_argument("--out", type=Path, required=True, help="writes <out>.json and <out>.md")
    args = ap.parse_args()
    rows = []
    for arm, cap, dname, rname in ARMS:
        d = stats(sorted(glob.glob(str(args.density / "*" / "route*" / f"{dname}.json"))))
        r = stats(sorted(glob.glob(str(args.routes / rname / "room*" / "route*" / "*.json"))))
        rows.append({"arm": arm, "cap": cap, "routes": r, "density": d})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    lines = ["| Arm | Cap (m/s) | Route rooms: success | collided | mean speed (m/s) | rho | open/tight speed | "
             "Density rooms: success | collided | mean speed (m/s) | rho | open/tight speed |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        cells = []
        for k in ("routes", "density"):
            s = row[k]
            cells += [f"{s['success']}/{s['n']}", f"{s['collided']}/{s['n']}", f"{s['speed_mean']:.2f}", f"{s['rho']:+.2f}",
                      f"{s['ratio']:.2f} ({s['speed_tight']:.2f} → {s['speed_open']:.2f})"]
        lines.append(f"| {row['arm']} | {row['cap'] or 'none'} | " + " | ".join(cells) + " |")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
