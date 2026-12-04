#!/usr/bin/env python3
"""OCR-depth, threshold: OCR's rule on the exact value (the true clearance and its gradient, no
network) flown on the analytic simulator on routes in the training rooms, at given thresholds.

Upstream's threshold (0.35) was set for a legged robot at 1-2 m/s; the drone here flies at up to
5 m/s and brakes at up to 6 m/s^2 (about 2 m to stop), which the single-integrator model leaves to
the disturbance. With the exact value any collision is the rule's (threshold, model), not the
network's. Routes are drawn as in the test rooms (deploy's success-rate rule, the network arm's
take-off), with the path_view pilot and the route batch's settings; the test rooms are never flown.

    python3 baselines/ocr/depth/threshold_check.py --threshold 0.35 --rooms 677 149 156 825 206 179 --routes 0 1 2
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
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--rooms", type=int, nargs="+", required=True)
    ap.add_argument("--routes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pixelhj", default=os.environ.get("PIXELHJ", os.path.expanduser("~/Development/PixelHJ")))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--references", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "ocr_v3d", "reference"))
    ap.add_argument("--slack-coeff", type=float, default=1000.0)
    ap.add_argument("--speed-cap", type=float, default=None, help="OCR's speed limit (camera_routes.py --speed-cap)")
    ap.add_argument("--out", type=Path, required=True, help="JSON lines, one per flight")
    args = ap.parse_args()
    args.out = args.out.resolve()  # before the chdir into PixelHJ
    import ocrd as O

    assert not set(args.rooms) & set(O.TEST), "the test rooms are not for tuning"
    RF = C.import_route_flight(args.pixelhj)
    RF.Deploy = C.deploy_class(RF)
    os.chdir(args.pixelhj)
    # the none arm records the room's reference value (never flies by it): OCR v3D's solves cover the training rooms
    deploy = RF.Deploy(args.pixelhj, "success_rate", ["deploy.value_source=none", *C.BATCH_SET], args.references, "cpu")
    Flight = C.flight_classes(RF)["ocr_depth"]
    Flight.render = C.Renderer("torch", args.device)
    from utils.governed.flight.simulator import AnalyticSimulator

    ns = argparse.Namespace(value="exact", threshold=args.threshold, slack_coeff=args.slack_coeff,
                            calibration_adjustment=0.0, device=args.device, checkpoint=None, calibration=None,
                            speed_cap=args.speed_cap)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a") as log:
        for seed in args.rooms:
            setup = deploy.room(seed)
            Flight.ocr = C.build_ocr(ns, setup)
            for k in args.routes:
                if k >= len(setup.routes):
                    continue
                route = setup.routes[k]
                heading = RF.bearing(route.start, route.goal)
                sim = AnalyticSimulator(setup.world)
                flight = Flight(deploy, setup, route.start, route.goal, heading)
                drone = sim.start(route.start, heading)
                t0 = time.perf_counter()
                while not flight.over(drone):
                    _, command = flight.step(drone)
                    drone = sim.advance(flight.reference, float(command.yaw_rate[0])).state
                s, rec = flight.result()["summary"], flight.record
                row = {"threshold": args.threshold, "speed_cap": args.speed_cap, "room": seed, "route": k, "reached_at": s["reached_at"],
                       "collision_steps": s["collision_steps"], "min_true_clearance": s["min_true_clearance"],
                       "speed": s["path_length"] / (s["steps"] * flight.dt), "intervening": s["ocr_intervening_share"],
                       "dbar_max": np.max(rec["ocr_dbar"], axis=0).tolist(), "seconds": time.perf_counter() - t0}
                log.write(json.dumps(row) + "\n"); log.flush()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
