#!/usr/bin/env python3
"""Fly a route_flight plan's routes on PixelHJ's AnalyticSimulator with deploy's own `fly` (the
arm the plan names, e.g. network_full or none): the fully observed comparison's PixelHJ and
no-filter arms, on the same simulator as camera_routes.py check (ocr_exact).

Checks each route's start and goal against the plan before flying.

    python3 baselines/ocr/depth/analytic_deploy.py --plan ~/Development/PixelHJ/routes_plan/phj_full/plan.json \
        --room 182 --out baselines/results/ocr_depth/analytic/network_full
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camera_routes as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--room", type=int, required=True)
    ap.add_argument("--routes", type=int, nargs="*", default=None, help="default: all the plan's")
    ap.add_argument("--pixelhj", default=os.environ.get("PIXELHJ", os.path.expanduser("~/Development/PixelHJ")))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out = args.out.resolve()
    record = json.loads(Path(args.plan).read_text())
    planned = record["rooms"][str(args.room)]["routes"]
    RF = C.import_route_flight(args.pixelhj)
    os.chdir(args.pixelhj)
    deploy = RF.Deploy(args.pixelhj, record["config"], record["set"], record["network"], args.device)
    source = deploy.config.deploy.value_source
    from utils.governed.flight.fly import fly
    from utils.governed.flight.simulator import AnalyticSimulator

    setup = deploy.room(args.room)
    for k in args.routes if args.routes is not None else range(len(planned)):
        route = setup.routes[k]
        assert np.allclose(route.start, planned[k]["start"]) and np.allclose(route.goal, planned[k]["goal"]), \
            f"room {args.room} route {k}: drawn route differs from the plan"
        pilot = deploy.d.PILOTS[deploy.config.deploy.pilot](deploy.jobs, setup.world, route)
        t0 = time.perf_counter()
        res = fly(setup.world, setup.arm, AnalyticSimulator(setup.world), pilot, route.start, route.goal,
                  deploy.settings, deploy.device)
        s = res["summary"]
        steps = len(res["record"]["accel"])
        print(f"room {args.room} route {k}: {steps} steps ({time.perf_counter() - t0:.0f} s), goal at {s['reached_at']}, "
              f"collision steps {s['collision_steps']}, min true clearance {s['min_true_clearance']:.3f} m", flush=True)
        folder = args.out / f"room{args.room}" / f"route{k}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{source}.json").write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


if __name__ == "__main__":
    main()
