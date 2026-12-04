#!/usr/bin/env python3
"""Fully observed comparison on PixelHJ's AnalyticSimulator: per arm (a folder of
room<s>/route<k>/<arm>.json), success, collision, timeout, the 95 % upper bound on the collision
rate (Clopper-Pearson), mean speed, mean time to the goal, least true clearance; then route by route.

Definitions are PixelHJ's success_table.py: a collision is any step with true clearance below zero;
success is reaching the goal without one.

    python3 baselines/ocr/depth/analytic_table.py network_full none ocr_exact
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2] / "results" / "ocr_depth" / "analytic"


def bound(c: int, n: int, level: float = 0.95) -> float:
    return 1.0 if c == n else float(beta.ppf(level, c + 1, n - c))


def rows(arm: str) -> dict:
    out = {}
    for f in sorted((ROOT / arm).glob("room*/route*/*.json")):
        s = json.loads(f.read_text())["summary"]
        room, route = int(f.parts[-3][4:]), int(f.parts[-2][5:])
        steps = s.get("steps") or len(json.loads(f.read_text())["record"]["accel"])
        out[(room, route)] = {"collided": s["collision_steps"] > 0, "reached_at": s["reached_at"],
                              "clearance": s["min_true_clearance"],
                              "speed": s["path_length"] / (steps * 0.05) if steps else 0.0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    data = {a: rows(a) for a in args.arms}
    summary = {}
    print(f"{'arm':14s} {'n':>3s} {'succ':>5s} {'coll':>5s} {'tout':>5s} {'coll95':>7s} {'speed':>6s} {'t_goal':>7s} {'min clr':>8s}")
    for a, r in data.items():
        n = len(r)
        if n == 0:
            print(f"{a:14s}   0  (no flights yet)")
            continue
        col =sum(x["collided"] for x in r.values())
        suc = [x for x in r.values() if x["reached_at"] is not None and not x["collided"]]
        row = {"flights": n, "success": len(suc), "collision": col, "timeout": n - col - len(suc),
               "collision_rate_95_upper": bound(col, n) if n else None,
               "mean_speed": float(np.mean([x["speed"] for x in r.values()])) if n else None,
               "mean_goal_time": float(np.mean([x["reached_at"] for x in suc])) if suc else None,
               "min_true_clearance": min(x["clearance"] for x in r.values()) if n else None}
        summary[a] = row
        g = "-" if row["mean_goal_time"] is None else f"{row['mean_goal_time']:.2f}"
        print(f"{a:14s} {n:3d} {len(suc):5d} {col:5d} {row['timeout']:5d} {row['collision_rate_95_upper']:7.2f} "
              f"{row['mean_speed']:6.2f} {g:>7s} {row['min_true_clearance']:8.3f}")
    keys = sorted(set().union(*[set(r) for r in data.values()]))
    print("\nroom route  " + "  ".join(f"{a:>18s}" for a in args.arms) + "   (min clearance m; goal time s, '-' none)")
    for k in keys:
        cells = []
        for a in args.arms:
            x = data[a].get(k)
            if x is None:
                cells.append(f"{'missing':>18s}")
            else:
                tag = "COLL" if x["collided"] else ("ok" if x["reached_at"] is not None else "tout")
                t = "-" if x["reached_at"] is None else f"{x['reached_at']:.1f}"
                cells.append(f"{tag:>4s} {x['clearance']:+7.3f} {t:>5s}")
        print(f"{k[0]:4d} {k[1]:5d}  " + "  ".join(cells))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "routes": {f"{k[0]}/{k[1]}": {a: data[a].get(k) for a in args.arms} for k in keys}}, indent=1))


if __name__ == "__main__":
    main()
