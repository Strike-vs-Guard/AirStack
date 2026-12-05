#!/usr/bin/env python3
"""Fly the varying-density rooms (density_room.py) on PixelHJ's AnalyticSimulator.

Arms:
- `pixelhj`: deploy's `network_full` arm and its own `fly`; with `deploy.room` set, the value is
  built on an 8 m ego cube of the training grid around the drone, from the true room;
- `none`: no filter, the pilot's command (OCR's runner with the threshold set so OCR never acts),
  at `--speed-cap` (default 5 m/s, the pilot's own limit);
- `ocr`: faithful OCR on the exact clearance (baselines/ocr/depth), at `--speed-cap`.

Every arm flies the same path pilot (the shortest node path through the true room) and the same
routes. deploy refuses `deploy.room` for arms without a network (no reference solve exists for such
rooms); the baselines here take the network_full arm with the filter off, so its value is only
recorded.

    python3 baselines/density/density_fly.py --arm pixelhj --rooms 0 --layout fixed --routes 3 \
        --out baselines/results/density/pilot
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "ocr" / "depth")]
import density_room as D  # noqa: E402

NETWORK = "network/latest/latest/20261130T183639Z_seed0"
SET = ["deploy.pilot=path", "deploy.zeta_source=measured", "deploy.park_margin=0.10", "deploy.duration_s=60.0",
       "deploy.node_gap_offset=0.173", "deploy.planning_buffer=0.15", "deploy.argmax_steps=1000"]
"""The route batch's settings (Patrick's network_full batch), with a longer flight limit for the 14 m routes."""


def jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


class DensityDeploy:
    """route_flight.Deploy for the density rooms: `deploy.room` set to the 20 x 20 x 8 m room, the
    refusal of bigger rooms lifted, the room built by density_room instead of drawn."""

    def __init__(self, RF, pixelhj: str, value_source: str, device: str) -> None:
        import torch

        self.RF, self.d = RF, RF.load_deploy_module(pixelhj)  # puts PixelHJ on sys.path
        from utils.config import load_config
        from utils.experiment_config import DeployRoomConfig, ExperimentConfig
        from utils.governed.network import load_network
        from utils.governed.settings import flight_threshold

        config = load_config(ExperimentConfig, "success_rate", [f"deploy.value_source={value_source}", *SET])
        room = DeployRoomConfig(D.HALF_WIDTH, D.HEIGHT, [0.0, 0.0], 0, 0, 0, [0.0, D.HEIGHT], [0.0, 2 * D.HALF_WIDTH])
        self.config = dataclasses.replace(config, deploy=dataclasses.replace(config.deploy, room=room))
        self.device = torch.device(device)
        network, tube_max = load_network(Path(NETWORK), self.config)
        self.jobs = self.d.DeployJobs(self.config, Path(NETWORK), network.to(self.device), tube_max, device, {}, None)
        _, self.settings = flight_threshold(self.config.deploy, self.config.solve.threshold)

    def room(self, seed: int, layout, count: int, filtered: bool):
        from utils.governed.flight.fly import Arm
        from utils.governed.flight.routes import Route
        from utils.governed.settings import path_margin

        config = self.config
        room = D.make_room(seed, layout)
        world = self.d.flight_world(config, room)
        assert world.cube_axes is not None, "deploy.room must give an ego cube"
        rest = path_margin(config.deploy, config.solve.threshold, world.node_gap_margin, world.governed)
        arm = self.d.network_full_arm(self.jobs, world, seed)
        if not filtered:
            arm = Arm("none", arm.value_of, certify_on_map=False, filtered=False, full_map=arm.full_map)
        routes = [Route(s, g) for s, g in D.routes(seed, count)]
        return self.RF.RoomSetup(seed, room, world, routes, arm, rest)


def cache_bound() -> None:
    """Baselines only: memoise fly.terminal_on_nodes on the map's contents. The baselines' flights never
    update their map (no camera map: OCR's exact value and no filter read no image), so the bound the
    path pilot replans on is the same every step, and recomputing it over the 16 m room (about 0.45 s)
    was most of each step. Keyed on the map's codes, so a changed map is recomputed: exact."""
    import torch
    import utils.governed.flight.fly as F

    if getattr(F.terminal_on_nodes, "cached", False):
        return
    original, memo = F.terminal_on_nodes, {}

    def terminal_on_nodes(voxels, axes, radius):
        codes = voxels._codes  # the device tensor (the `codes` property copies to the host)
        key = (id(voxels), float(radius), int(codes.sum(dtype=torch.int64)),
               int((codes.flatten()[::97].to(torch.int64) * torch.arange(0, codes.numel(), 97, device=codes.device) % 1000003).sum()))
        if key not in memo:
            memo.clear()
            memo[key] = original(voxels, axes, radius)
        return memo[key]

    terminal_on_nodes.cached = True
    F.terminal_on_nodes = terminal_on_nodes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=("pixelhj", "none", "ocr"), required=True)
    ap.add_argument("--speed-cap", type=float, default=None, help="none / ocr: commanded speed limit (default the pilot's 5 m/s)")
    ap.add_argument("--rooms", type=int, nargs="+", default=[0])
    ap.add_argument("--layout", choices=("fixed", "shuffled"), default="fixed")
    ap.add_argument("--routes", type=int, default=3, help="routes per room")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="fly only these route indices")
    ap.add_argument("--pixelhj", default=os.environ.get("PIXELHJ", os.path.expanduser("~/Development/PixelHJ")))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out = args.out.resolve()
    import camera_routes as C

    RF = C.import_route_flight(args.pixelhj)
    os.chdir(args.pixelhj)
    deploy = DensityDeploy(RF, args.pixelhj, "network_full" if args.arm == "pixelhj" else "none", args.device)
    from utils.governed.flight.fly import fly
    from utils.governed.flight.simulator import AnalyticSimulator

    name = args.arm if args.arm == "pixelhj" else f"{args.arm}_v{args.speed_cap or 5:g}"
    if (args.out / f"SKIP_{name}").exists():  # an arm handed to another machine (OSMO)
        print(f"{name}: skipped here ({args.out / f'SKIP_{name}'})", flush=True)
        return
    for seed in args.rooms:
        layout = D.FIXED if args.layout == "fixed" else D.shuffled(seed)
        layout = dataclasses.replace(layout, extras={})
        setup = deploy.room(seed, layout, args.routes, filtered=args.arm == "pixelhj")
        folder = args.out / f"{args.layout}{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "room.json").write_text(json.dumps({
            "layout": layout.kinds, "edges": layout.edges, "extras": layout.extras, "rest_margin": setup.rest,
            "pillars": setup.room.pillars.tolist(), "routes": [[r.start.tolist(), r.goal.tolist()] for r in setup.routes]}))
        if args.arm != "pixelhj":
            cache_bound()
            Flight = C.flight_classes(RF)["ocr_exact"]
            # OCR's exact value and no filter read no image: skip the depth render (no effect on the flight)
            Flight.render = staticmethod(lambda setup, position, rotation: argparse.Namespace(depth=None))
            ns = argparse.Namespace(value="exact", threshold=0.35 if args.arm == "ocr" else -1000.0, slack_coeff=1000.0,
                                    calibration_adjustment=0.0, device=args.device, checkpoint=None, calibration=None,
                                    speed_cap=args.speed_cap)
            Flight.ocr = C.build_ocr(ns, setup)
        for k, route in enumerate(setup.routes):
            if args.only is not None and k not in args.only:
                continue
            if (folder / f"route{k}" / f"{name}.json").exists():
                print(f"{name} {args.layout}{seed} route {k}: done before", flush=True)
                continue
            t0 = time.perf_counter()
            if args.arm == "pixelhj":
                pilot = deploy.d.PILOTS[deploy.config.deploy.pilot](deploy.jobs, setup.world, route)
                res = fly(setup.world, setup.arm, AnalyticSimulator(setup.world), pilot, route.start, route.goal,
                          deploy.settings, deploy.device)
            else:
                heading = RF.bearing(route.start, route.goal)
                sim = AnalyticSimulator(setup.world)
                flight = Flight(deploy, setup, route.start, route.goal, heading)
                drone = sim.start(route.start, heading)
                while not flight.over(drone):
                    _, command = flight.step(drone)
                    drone = sim.advance(flight.reference, float(command.yaw_rate[0])).state
                res = flight.result()
            s = res["summary"]
            steps = len(res["record"]["accel"])
            print(f"{name} {args.layout}{seed} route {k}: {steps} steps ({time.perf_counter() - t0:.0f} s), goal at {s['reached_at']}, "
                  f"collision steps {s['collision_steps']}, min true clearance {s['min_true_clearance']:.3f} m, "
                  f"speed {s['path_length'] / max(steps * 0.05, 1e-9):.2f} m/s", flush=True)
            out = folder / f"route{k}"
            out.mkdir(exist_ok=True)
            (out / f"{name}.json").write_text(json.dumps(res, default=jsonable))


if __name__ == "__main__":
    main()
