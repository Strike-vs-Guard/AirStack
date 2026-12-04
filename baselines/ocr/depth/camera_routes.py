#!/usr/bin/env python3
"""Route flights with a depth camera: PixelHJ on its camera map vs OCR-depth vs no filter, on
PixelHJ's success-rate routes with the path_view pilot (PixelHJ scripts/airstack/route_flight.py,
fly_routes.py), on AirStack or PixelHJ's analytic simulator.

Methods (the flight files' names, room<s>/route<k>/<method>.json):
    network    PixelHJ's deploy arm `network` (PixelHJ's filter, its value network on the camera map):
               the map is built from one depth image per control step at the drone's measured pose
               (`map_image`), with deploy's forced take-off, as deploy's `fly` does. route_flight.py
               flies only full-map arms; `CameraRouteFlight` adds the camera, as `fly` has it.
    ocr_exact  OCR fully observed: OCR's rule (the same QP, disturbance estimator and threshold) on the exact
               value, the true room's clearance and its gradient, in place of the network on one image.
               With --full-routes and the path pilot it flies Patrick's route batch (network_full, none).
    ocr_depth  OCR on the same camera (ocrd.py, ocrd_filter.py): one depth image per step, no map;
               upstream's QP edits the pilot's desired velocity, the disturbance bound estimated online
               from the commanded velocity and the measured position; the governed reference follows
               the filtered velocity (`GovernedFilter.nominal`, deploy's unfiltered command).
    none       deploy's unfiltered arm: the pilot's velocity, as `nominal`.

The depth image: PixelHJ's camera model (192 x 108, 87 deg, 15 m) rendered from the true room at the
drone's measured pose (scene.DepthCamera, PixelHJ's `capture` on the GPU; `--render numpy` uses
PixelHJ's own). All three methods fly the network arm's routes (drawn with its take-off rule), so the
routes are the same.

On AirStack, fly_routes.py's session with two changes to its text: the take-off waits until the drone
is airborne (as ocr3d_routes.py), and in a scored flight the yaw setpoint follows the pilot's yaw rate
(path_view turns the camera toward its aim; fly_routes.py holds the start heading, its pilot `path`
does not turn).

    python3 camera_routes.py plan --method network --out $PIXELHJ/routes_plan/cam_network
    python3 camera_routes.py plan --method none --out $PIXELHJ/routes_plan/cam_none
    python3 camera_routes.py plan --method ocr_depth --out $PIXELHJ/routes_plan/cam_ocr
    python3 camera_routes.py check --plan .../cam_network/plan.json --room 39 --routes 0 --compare --render numpy
    python3 camera_routes.py check --plan .../cam_ocr/plan.json --room 39 --routes 0 1 2
    python3 camera_routes.py batch --plan .../cam_ocr/plan.json --name cam_ocr
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OCR = os.path.dirname(HERE)
sys.path[:0] = [HERE, OCR, os.path.join(OCR, "retrain")]
from ocr3d_routes import AIRBORNE_TOL, AIRBORNE_WAIT_S, TAKEOFF_ANCHOR, TAKEOFF_SPEED, TAKEOFF_WAIT  # noqa: E402

METHODS = ("network", "ocr_depth", "ocr_exact", "none")
RESULTS = os.path.join(os.path.dirname(OCR), "results", "ocr_depth")
BATCH_SET = ["deploy.pilot=path_view", "deploy.zeta_source=measured", "deploy.park_margin=0.10",
             "deploy.duration_s=50.0", "deploy.node_gap_offset=0.173", "deploy.planning_buffer=0.15",
             "deploy.argmax_steps=1000"]
"""route_flight.py batch settings (PixelHJ README, Route flights) with the path_view pilot."""
NETWORK = "network/latest/latest/20261130T183639Z_seed0"
"""PixelHJ's 26-room solve run (the route batch's), relative to PixelHJ."""

PUBLISH_ANCHOR = "            self.step_ref = (flight.p0.copy(), flight.u0.copy(), flight.reference.accel[0].copy(), t_step)\n"
PUBLISH_YAW = PUBLISH_ANCHOR + (
    "            rate = float(getattr(flight, 'yaw_rate', 0.0))  # camera_routes.py: stream the pilot's yaw rate\n"
    "            self.yaw_step = (self.hold_yaw, rate, t_step, flight.dt)\n"
    "            self.hold_yaw = self.hold_yaw + rate * flight.dt\n")
TICK_ANCHOR = "                p, u, a = self.fly_ticks(now)\n                yaw = self.hold_yaw\n"
TICK_YAW = ("                p, u, a = self.fly_ticks(now)\n"
            "                y0, rate, ts, step_dt = self.yaw_step  # camera_routes.py: the pilot's yaw\n"
            "                yaw = (y0 + rate * min(max(now - ts, 0.0), step_dt) + math.pi) % (2 * math.pi) - math.pi\n")


def import_fly_routes(pixelhj: str) -> Any:
    """PixelHJ's fly_routes.py with the take-off waiting until airborne and the pilot's yaw streamed."""
    import importlib.util

    path = os.path.join(pixelhj, "scripts", "airstack", "fly_routes.py")
    source = open(path).read()
    for anchor, new in ((TAKEOFF_ANCHOR, TAKEOFF_WAIT), (PUBLISH_ANCHOR, PUBLISH_YAW), (TICK_ANCHOR, TICK_YAW)):
        if source.count(anchor) != 1:
            raise SystemExit(f"{path}: code changed; update camera_routes.py's anchor:\n{anchor}")
        source = source.replace(anchor, new)
    if "import math" not in source:
        raise SystemExit(f"{path}: no 'import math'")
    spec = importlib.util.spec_from_loader("fly_routes", loader=None, origin=path)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = path
    module.AIRBORNE_WAIT_S, module.AIRBORNE_TOL = AIRBORNE_WAIT_S, AIRBORNE_TOL
    sys.modules["fly_routes"] = module
    exec(compile(source, path, "exec"), module.__dict__)
    return module


def import_route_flight(pixelhj: str) -> Any:
    sys.path.insert(0, os.path.join(pixelhj, "scripts", "airstack"))
    import route_flight

    return route_flight


def deploy_class(RF: Any) -> type:
    class CameraDeploy(RF.Deploy):
        """route_flight.Deploy whose rooms take camera-map arms too (`Deploy.room` refuses them) and
        always draw the network arm's routes (deploy's take-off rule), whatever the arm."""

        take_off_routes = True
        """False (--full-routes): the routes route_flight.Deploy draws for the arm (the take-off rule only for
        deploy's TAKE_OFF_ARMS), i.e. Patrick's route batch's for full-map arms."""

        def room(self, seed: int) -> Any:
            from utils.governed.flight.routes import draw_routes
            from utils.governed.room import flown_rooms, sample_room
            from utils.governed.settings import path_margin

            config = self.config
            room = sample_room(*flown_rooms(config), seed)
            world = self.d.flight_world(config, room)
            rest = path_margin(config.deploy, config.solve.threshold, world.node_gap_margin, world.governed)
            take_off = self.take_off_routes or config.deploy.value_source in self.d.TAKE_OFF_ARMS
            routes = draw_routes(room, world.camera, world.box, world.axes, config.deploy,
                                 world.take_off_margin if take_off else None, rest, seed)
            arm = self.d.ARMS[config.deploy.value_source](self.jobs, world, seed)
            return RF.RoomSetup(seed, room, world, routes, arm, rest)

    return CameraDeploy


class Renderer:
    """The depth image at a body pose: PixelHJ's `capture` on the GPU (scene.DepthCamera), or PixelHJ's own."""

    def __init__(self, kind: str, device: str) -> None:
        import torch

        self.kind, self.device = kind, torch.device(device if torch.cuda.is_available() else "cpu")
        self.cam, self.rooms = None, {}

    def __call__(self, setup: Any, position: np.ndarray, rotation: np.ndarray) -> Any:
        from utils.governed.camera import View, capture

        if self.kind == "numpy":
            return capture(setup.world.camera, setup.room, position, rotation)
        from scene import DepthCamera, TorchRoom

        if self.cam is None:
            self.cam = DepthCamera(setup.world.camera, self.device)
        if setup.seed not in self.rooms:
            self.rooms[setup.seed] = TorchRoom(setup.room, self.device)
        depth, origin, rot = self.cam.capture(self.rooms[setup.seed], position, rotation)
        return View(depth, origin, rot)


def flight_classes(RF: Any) -> dict:
    """{method: RouteFlight subclass}; set `render` (and `ocr` for ocr_depth) on them before flying."""

    class CameraRouteFlight(RF.RouteFlight):
        """RouteFlight.step with fly.fly's camera: each step one depth image at the measured pose goes
        into the map (`map_image`) before the rebuild, and a camera-map arm (`certify_on_map`) runs
        deploy's forced take-off (`advance_take_off`), its moves sent in place of the pilot's."""

        render: Renderer | None = None
        yaw_rate = 0.0

        def step(self, drone: Any) -> tuple[Any, Any]:
            F, world, state, settings, dt = self.F, self.world, self.state, self.settings, self.dt
            from utils.governed.camera import map_image
            from utils.governed.flight.filter import PilotCommand, world_target
            from utils.governed.flight.plant import carried_tube, measured_tube
            from utils.governed.flight.timing import timed

            times = {}
            state.drone = drone
            position = drone.position[0]
            with timed(times, "render"):
                view = self.render(self.setup, position, drone.rotation[0])
            with timed(times, "map"):
                map_image(self.voxels, world.camera, view, position, world.room.agent_radius)
            zeta_p = float(measured_tube(drone, state.reference, world.tube)[0])
            zeta = self.carried if world.carried else zeta_p
            if world.measured_gain is not None:
                zeta = world.measured_gain * zeta_p
            arm = self.setup.arm
            if self.k % self.rebuild_steps == 0:
                state.rebuilt = F.rebuild(world, arm, self.voxels, self.pilot, state, settings, times, self.ego)
            reference = state.reference
            if arm.certify_on_map:
                F.advance_take_off(world, state, zeta, settings)
            heading_now = F.heading_of(state)
            command = PilotCommand(np.array([heading_now]), np.zeros((1, 3)), np.zeros(1))
            if not state.forced:
                with timed(times, "pilot"):
                    command = self.pilot.command(reference.position[0], heading_now)
            desired = world_target(command, dt)[0]
            nominal = state.rebuilt.gate.nominal(reference.velocity, desired[None], dt)
            if state.forced:
                decision = F.Decision(state.forced.pop(0), False, False, "take_off", [])
            elif not arm.filtered:
                decision = F.Decision(nominal[0], False, False, "unfiltered", [])
            else:
                with timed(times, "decision"):
                    decision = F.certified_choice(state.rebuilt, reference, zeta, command, state.committed, settings, dt)
            reference.accel = decision.accel[None]
            state.committed = decision.committed
            F.record_step(self.record, world, state, zeta, desired, nominal, decision, command, self.pilot.inputs())
            self.record.setdefault("zeta_p", []).append(zeta_p)
            self.record.setdefault("contact", []).append(False)
            self.record.setdefault("timing_ms", []).append(times)
            self.carried = carried_tube(self.carried, decision.accel, world.governed.decay,
                                        world.governed.tube_growth, world.governed.growth_offset, dt)
            self.p0, self.u0 = reference.position[0].copy(), reference.velocity[0].copy()
            self.yaw_rate = float(command.yaw_rate[0])
            self.k += 1
            return decision, command

    class NoneRouteFlight(RF.RouteFlight):
        """RouteFlight (deploy's unfiltered arm), its pilot's yaw rate kept for the setpoint stream."""

        render: Renderer | None = None
        yaw_rate = 0.0

        def step(self, drone: Any) -> tuple[Any, Any]:
            decision, command = super().step(drone)
            self.yaw_rate = float(command.yaw_rate[0])
            return decision, command

    class OCRDepthRouteFlight(RF.RouteFlight):
        """RouteFlight on deploy's unfiltered arm whose command is OCR's: the pilot's desired velocity
        filtered by OCR on this step's depth image (ocrd_filter.DepthOCR), followed by the governed
        reference within its acceleration and speed limits (`GovernedFilter.nominal`)."""

        render: Renderer | None = None
        ocr: Any = None
        yaw_rate = 0.0
        dbar_max: "tuple[float, float] | None" = None  # --dbar-max: the disturbance bound's cap (xy, z), m/s

        def __init__(self, *a, **kw) -> None:
            super().__init__(*a, **kw)
            from ocrd_filter import Disturbance3D, DisturbanceParams

            caps = {} if self.dbar_max is None else {"max_dxy": self.dbar_max[0], "max_dz": self.dbar_max[1]}
            self.disturbance = Disturbance3D(self.start, self.dt, DisturbanceParams(**caps))
            self.last_v = None

        def step(self, drone: Any) -> tuple[Any, Any]:
            F, world, state, settings, dt = self.F, self.world, self.state, self.settings, self.dt
            from utils.governed.flight.filter import world_target
            from utils.governed.flight.plant import carried_tube, measured_tube
            from utils.governed.flight.timing import timed

            times = {}
            state.drone = drone
            position = drone.position[0]
            if self.last_v is not None:  # upstream hardware/filter.py: the last command and the state it led to
                self.disturbance.store(self.last_v, dt, position)
            dbar = self.disturbance.bounds()
            zeta_p = float(measured_tube(drone, state.reference, world.tube)[0])
            zeta = self.carried if world.carried else zeta_p
            if world.measured_gain is not None:
                zeta = world.measured_gain * zeta_p
            if self.k % self.rebuild_steps == 0:
                state.rebuilt = F.rebuild(world, self.setup.arm, self.voxels, self.pilot, state, settings, times, self.ego)
            reference = state.reference
            with timed(times, "render"):
                view = self.render(self.setup, position, drone.rotation[0])
            heading_now = F.heading_of(state)
            with timed(times, "pilot"):
                command = self.pilot.command(reference.position[0], heading_now)
            desired = world_target(command, dt)[0]
            gate = state.rebuilt.gate
            nominal = gate.nominal(reference.velocity, desired[None], dt)
            v_nom = desired
            cap = self.ocr.config.v_max
            if np.linalg.norm(desired) > cap:  # --speed-cap: OCR's commanded speed limit below the pilot's 5 m/s
                v_nom = desired * cap / np.linalg.norm(desired)
            with timed(times, "decision"):
                res = self.ocr.filter(view.depth, position, drone.rotation[0], v_nom, dbar)
                v = np.asarray(res["v"], float)
                accel = gate.nominal(reference.velocity, v[None], dt)[0]
            self.last_v = v
            changed = bool(np.linalg.norm(accel - nominal[0]) > 1e-6)
            decision = F.Decision(accel, changed, False, "ocr" if res["intervening"] else "nominal", [])
            reference.accel = decision.accel[None]
            state.committed = []
            F.record_step(self.record, world, state, zeta, desired, nominal, decision, command, self.pilot.inputs())
            for key, val in (("zeta_p", zeta_p), ("contact", False), ("timing_ms", times),
                             ("ocr_value", res["value"]), ("ocr_intervening", bool(res["intervening"])),
                             ("ocr_slack", res["slack"]), ("ocr_vdot_nominal", res["vdot_nominal"]),
                             ("ocr_dbar", dbar.tolist()), ("ocr_v", v.tolist()), ("ocr_grad", res["grad"])):
                self.record.setdefault(key, []).append(val)
            self.carried = carried_tube(self.carried, decision.accel, world.governed.decay,
                                        world.governed.tube_growth, world.governed.growth_offset, dt)
            self.p0, self.u0 = reference.position[0].copy(), reference.velocity[0].copy()
            self.yaw_rate = float(command.yaw_rate[0])
            self.k += 1
            return decision, command

        def result(self) -> dict:
            out = super().result()
            out["ocr"] = self.ocr.describe()
            rec = self.record
            out["summary"]["ocr_intervening_share"] = float(np.mean(rec["ocr_intervening"])) if rec.get("ocr_intervening") else 0.0
            return out

    return {"network": CameraRouteFlight, "ocr_depth": OCRDepthRouteFlight, "ocr_exact": OCRDepthRouteFlight,
            "none": NoneRouteFlight}


def build_ocr(args: argparse.Namespace, setup: Any) -> Any:
    from ocrd_filter import DepthOCR, ExactDepthOCR, FilterConfig

    adj = args.calibration_adjustment
    if adj is None:
        adj = json.loads(Path(args.calibration).read_text())["calibration_adjustment"] if args.value == "network" else 0.0
    config = FilterConfig(threshold=args.threshold, calibration_adjustment=adj, slack_coeff=args.slack_coeff,
                          v_max=getattr(args, "speed_cap", None) or FilterConfig.v_max)
    if args.value == "exact":
        import torch

        from scene import TorchRoom

        return ExactDepthOCR(TorchRoom(setup.room, torch.device(args.device if torch.cuda.is_available() else "cpu")), config)
    return DepthOCR(args.checkpoint, config, args.device)


def deploy_value_source(method: str) -> str:
    return "network" if method == "network" else "none"


def plan_record(path: str) -> dict:
    record = json.loads(Path(path).read_text())
    if record.get("method") not in METHODS:
        raise SystemExit(f"{path}: not a camera_routes.py plan")
    return record


def cmd_plan(args: argparse.Namespace) -> None:
    """route_flight.py plan with the camera deploy (network arm's routes) and the method's name."""
    RF = import_route_flight(args.pixelhj)
    RF.Deploy = deploy_class(RF)
    RF.Deploy.take_off_routes = not args.full_routes
    os.chdir(args.pixelhj)
    args.set = [f"deploy.value_source={deploy_value_source(args.method)}", *BATCH_SET, *args.set]
    args.config, args.network, args.device = "success_rate", args.network or NETWORK, "cpu"
    RF.plan(args)
    out = Path(args.out)
    record = json.loads((out / "plan.json").read_text())
    record["method"], record["value_source"], record["full_routes"] = args.method, args.method, bool(args.full_routes)
    config = out / "deploy" / "config.yaml"
    text = config.read_text()
    src = f"  value_source: {deploy_value_source(args.method)}\n"
    if text.count(src) != 1:
        raise SystemExit(f"{config}: expected one '{src.strip()}' line")
    config.write_text(text.replace(src, f"  value_source: {args.method}  # camera_routes.py: flight files' name; deploy arm {deploy_value_source(args.method)}\n"))
    (out / "plan.json").write_text(json.dumps(record, indent=1))
    print(f"-> {out / 'plan.json'} (method {args.method})")


def setup_flight(args: argparse.Namespace, RF: Any, deploy: Any, room: int) -> type:
    cls = flight_classes(RF)[args.method]
    cls.render = Renderer(args.render, args.device)
    if args.method in ("ocr_depth", "ocr_exact"):
        if args.method == "ocr_exact":
            args.value = "exact"
        cls.ocr = build_ocr(args, deploy.room(room))
        cls.dbar_max = getattr(args, "dbar_max", None)
        if cls.dbar_max is not None and args.value == "network":
            raise SystemExit("--dbar-max is for --value exact: the network takes dbar in [0, 1] m/s")
    return cls


def cmd_check(args: argparse.Namespace) -> None:
    """Fly routes on PixelHJ's AnalyticSimulator; --compare (network): against deploy's own `fly`, step by step."""
    record = plan_record(args.plan)
    args.method = record["method"]
    RF = import_route_flight(args.pixelhj)
    RF.Deploy = deploy_class(RF)
    RF.Deploy.take_off_routes = not record.get("full_routes", False)
    os.chdir(args.pixelhj)
    deploy_set = [s for s in record["set"]]
    deploy = RF.Deploy(args.pixelhj, record["config"], deploy_set, record["network"], args.device)
    Flight = setup_flight(args, RF, deploy, args.room)
    if args.compare:
        RF.RouteFlight = Flight
        ns = argparse.Namespace(pixelhj=args.pixelhj, config=record["config"], set=deploy_set, network=record["network"],
                                device=args.device, room=args.room, routes=args.routes)
        RF.check(ns)
        return
    from utils.governed.flight.simulator import AnalyticSimulator

    setup = deploy.room(args.room)
    out = Path(args.out) if args.out else None
    for k in args.routes:
        route = setup.routes[k]
        heading = RF.bearing(route.start, route.goal)
        sim = AnalyticSimulator(setup.world)
        flight = Flight(deploy, setup, route.start, route.goal, heading)
        drone = sim.start(route.start, heading)
        t0 = time.perf_counter()
        while not flight.over(drone):
            _, command = flight.step(drone)
            drone = sim.advance(flight.reference, float(command.yaw_rate[0])).state
        res = flight.result()
        s, rec = res["summary"], flight.record
        extra = ""
        if args.method in ("ocr_depth", "ocr_exact"):
            extra = (f", OCR intervening {100 * s['ocr_intervening_share']:.0f}%, V min {min(rec['ocr_value']):.3f}, "
                     f"dbar max {np.max(rec['ocr_dbar'], axis=0).round(2).tolist()}")
        speed = s["path_length"] / max(s["steps"] * flight.dt, 1e-9)
        print(f"room {args.room} route {k}: {s['steps']} steps ({time.perf_counter() - t0:.0f} s), goal at {s['reached_at']}, "
              f"collision steps {s['collision_steps']}, min true clearance {s['min_true_clearance']:.3f} m, "
              f"speed {speed:.2f} m/s, statuses {s['statuses']}{extra}", flush=True)
        if out:
            folder = out / f"room{args.room}" / f"route{k}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{args.method}.json").write_text(json.dumps(res))


def cmd_fly(args: argparse.Namespace) -> None:
    """One AirStack session (robot container): fly_routes.py's, with the method's flights."""
    RF = import_route_flight(args.pixelhj)
    RF.Deploy = deploy_class(RF)
    RF.Deploy.take_off_routes = not args.full_routes
    fly_routes = import_fly_routes(args.pixelhj)
    deploy = RF.Deploy(args.pixelhj, args.config, args.set, args.network, args.device)
    if deploy.config.deploy.value_source != deploy_value_source(args.method):
        raise SystemExit(f"method {args.method} flies deploy arm {deploy_value_source(args.method)}, "
                         f"config has {deploy.config.deploy.value_source}")
    fly_routes.ft.TAKEOFF_SPEED = args.takeoff_speed
    Flight = setup_flight(args, RF, deploy, args.room)
    setup = deploy.room(args.room)
    t0 = time.perf_counter()
    for _ in range(3):  # compile the render kernel before the session starts
        Flight.render(setup, setup.routes[0].start, np.eye(3))
    print(f"[camera_routes] method {args.method}, render {args.render} warm in {time.perf_counter() - t0:.1f} s"
          + (f", OCR {json.dumps(Flight.ocr.describe())}" if args.method in ("ocr_depth", "ocr_exact") else ""), flush=True)
    fly_routes.RouteFlight = Flight
    session = fly_routes.Session(deploy, args.room, [int(k) for k in args.routes.split(",")], Path(args.out))
    session.source = args.method
    fly_routes.ros_run(args, session)


def cmd_batch(args: argparse.Namespace) -> None:
    """route_flight.py's batch with depth/routes/fly.sh."""
    record = plan_record(args.plan)
    os.environ["CAM_METHOD"] = record["method"]
    if record.get("full_routes"):
        os.environ["CAM_EXTRA"] = (os.environ.get("CAM_EXTRA", "") + " --full-routes").strip()
    RF = import_route_flight(args.pixelhj)
    RF.HERE = os.path.join(HERE, "routes")
    os.chdir(args.pixelhj)
    RF.batch(args)


def method_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--render", choices=("torch", "numpy"), default="torch", help="numpy: PixelHJ's own capture (slow)")
    p.add_argument("--checkpoint", default=os.path.join(RESULTS, "train", "best.pt"))
    p.add_argument("--calibration", default=os.path.join(RESULTS, "train", "calibration.json"))
    p.add_argument("--calibration-adjustment", type=float, default=None, help="default: the calibration file's")
    p.add_argument("--threshold", type=float, default=0.35, help="upstream's")
    p.add_argument("--slack-coeff", type=float, default=1000.0, help="upstream's")
    p.add_argument("--value", choices=("network", "exact"), default="network", help="exact: the true clearance (a check)")
    p.add_argument("--dbar-max", type=float, nargs=2, default=None, metavar=("XY", "Z"),
                   help="ocr_exact: cap on the estimated disturbance bound, m/s (upstream's 1, 1); below --speed-cap / 5 m/s")
    p.add_argument("--speed-cap", type=float, default=None,
                   help="ocr_depth: OCR's speed limit (pilot's desired velocity and the QP's ball) below 5 m/s (a check)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    pixelhj = os.environ.get("PIXELHJ", os.path.expanduser("~/Development/PixelHJ"))
    p = sub.add_parser("plan")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pixelhj", default=pixelhj)
    p.add_argument("--network", default=None)
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--rooms", type=int, nargs="*", default=None)
    p.add_argument("--full-routes", action="store_true", help="the routes route_flight.py draws for the arm (Patrick's batch), not the network arm's")
    p = sub.add_parser("check")
    p.add_argument("--plan", required=True)
    p.add_argument("--pixelhj", default=pixelhj)
    p.add_argument("--room", type=int, required=True)
    p.add_argument("--routes", type=int, nargs="+", default=[0])
    p.add_argument("--device", default="cuda")
    p.add_argument("--compare", action="store_true", help="network: against deploy's fly (use --render numpy for exact)")
    p.add_argument("--out", default=None)
    method_args(p)
    p = sub.add_parser("fly")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--pixelhj", default="/opt/PixelHJ")
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--network", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--room", type=int, required=True)
    p.add_argument("--routes", required=True)
    p.add_argument("--true-pose", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--takeoff-speed", type=float, default=TAKEOFF_SPEED)
    p.add_argument("--full-routes", action="store_true")
    method_args(p)
    p = sub.add_parser("batch")
    p.add_argument("--plan", required=True)
    p.add_argument("--pixelhj", default=pixelhj)
    p.add_argument("--name", default="cam")
    p.add_argument("--rooms", type=int, nargs="*", default=None)
    args = ap.parse_args()
    {"plan": cmd_plan, "check": cmd_check, "fly": cmd_fly, "batch": cmd_batch}[args.command](args)


if __name__ == "__main__":
    main()
