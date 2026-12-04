#!/usr/bin/env python3
"""Reach and collision rates of the key-script flights, per method and room (compare_flights.py metrics).

Per flight, on the simulator's true pose over the scored control steps:
- collision: the true clearance of the agent sphere (PixelHJ's agent_radius, 0.1 m) drops below 0, PixelHJ's
  deploy rule (utils/governed/flight/fly.py summary: collision_steps);
- rotor contact: a flat 0.35 m disc at the drone's height comes within 0.1 m of a surface (compare_flights.py);
- reach: the key script has no goal, so a flight reaches when it flies the whole script with no collision and
  is still airborne (above AIRBORNE_M) at the end. A drone the filter holds still also reaches; path_m and
  stuck/intervention tell those apart.

    python3 baselines/score_flights.py --flights baselines/results --methods pixelhj ocr3d none3d --tags ts1 ts2 ts3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import compare_flights as cf

AIRBORNE_M = 0.5
ROOMS = (39, 182, 55)


def score(folder: Path, room) -> dict:
    m = cf.flight_metrics(folder, room)
    d = np.load(folder / "flight.npz", allow_pickle=True)
    tp = np.genfromtxt(folder / "true_pose.csv", delimiter=",", names=True)
    t0, t1 = d["step_t_sim"][0], d["step_t_sim"][-1]
    z = tp["z"][(tp["ros_t"] >= t0) & (tp["ros_t"] <= t1 + 0.05)]
    airborne_end = bool(z[-1] > AIRBORNE_M)
    tr = m["_trace"]
    v = np.linalg.norm(np.diff(tr["p"], axis=0), axis=1) / np.maximum(np.diff(tr["t"]), 1e-6)
    return dict(name=folder.name, collided=m["collided"], rotor_contact=m["disc_contact"],
                rotor_contacts=m["disc_contacts"], airborne_end=airborne_end,
                reached=bool(airborne_end and not m["collided"]), path_m=m["path_m"],
                time_in_collision_s=m["time_in_collision_s"], first_collision_s=m["first_collision_s"],
                median_speed=float(np.median(v)), min_clearance_m=m["min_clearance_m"],
                intervention=m.get("intervention"), stuck=m.get("stuck"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--flights", type=Path, default=Path(__file__).parent / "results")
    ap.add_argument("--methods", nargs="+", default=["pixelhj", "ocr3d", "none3d"])
    ap.add_argument("--rooms", nargs="+", type=int, default=list(ROOMS))
    ap.add_argument("--tags", nargs="+", default=["*"], help="flight tags (<method>_<room>_<tag>), e.g. ts1 ts2 ts3")
    ap.add_argument("--pixelhj", type=Path, default=Path.home() / "Development/PixelHJ")
    ap.add_argument("--out", type=Path, default=None, help="scores.json")
    args = ap.parse_args()
    config = cf.default_config(args.pixelhj)
    rows = []
    for r in args.rooms:
        room = cf.load_room(args.pixelhj, config, r, None)
        for method in args.methods:
            for folder in sorted({p for t in args.tags for p in args.flights.glob(f"{method}_{r}_{t}")}):
                if (folder / "flight.npz").exists() and (folder / "true_pose.csv").exists():
                    rows.append(dict(method=method, room=r, **score(folder, room)))
    print("| method | room | name | reached | collided | rotor contacts | airborne at end | first collision s | path m | median speed m/s | intervention |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        iv = "" if x["intervention"] is None else f"{x['intervention']:.0%}"
        print(f"| {x['method']} | {x['room']} | {x['name']} | {x['reached']} | {x['collided']} | {x['rotor_contacts']} "
              f"| {x['airborne_end']} | {x['first_collision_s']:.1f} | {x['path_m']:.1f} | {x['median_speed']:.2f} | {iv} |")
    print("\n| method | flights | reach rate | collision rate (0.1 m body) | rotor-contact rate | median path m | median speed m/s |")
    print("|---|---|---|---|---|---|---|")
    for method in args.methods:
        xs = [x for x in rows if x["method"] == method]
        if not xs:
            continue
        n = len(xs)
        f = lambda k: sum(x[k] for x in xs)  # noqa: E731
        print(f"| {method} | {n} | {f('reached')}/{n} ({f('reached') / n:.0%}) | {f('collided')}/{n} ({f('collided') / n:.0%}) "
              f"| {f('rotor_contact')}/{n} ({f('rotor_contact') / n:.0%}) "
              f"| {np.median([x['path_m'] for x in xs]):.1f} | {np.median([x['median_speed'] for x in xs]):.2f} |")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
