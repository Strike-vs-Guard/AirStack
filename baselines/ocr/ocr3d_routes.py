#!/usr/bin/env python3
"""OCR v3D on PixelHJ's success-rate route flights: the same routes, pilot, dynamics, start, time
limit and scoring as PixelHJ's (PixelHJ scripts/airstack/route_flight.py, fly_routes.py), with OCR's
filter in place of PixelHJ's.

What is PixelHJ's, imported from its checkout: the routes (`draw_routes`, deploy's success-rate
config), the path pilot, the governed dynamics and the nominal acceleration (`GovernedFilter.nominal`
of deploy's unfiltered "none" arm, so a flight differs from the no-filter arm's only in OCR's
filter), the speed admissibility, the AirStack session (take-off, scored flight, leg, yaw, settle)
and the flight file (`fly.record_step`, `fly.summary`), so `success_table.py` scores it as deploy's.

What is OCR's: the value and the rule (ocr3d_teleop.py: OCR3DFilter, ocr_rule; threshold 0.35, slack
1e6, calibration margin), queried at OCR's own state [p_ref, u_ref, zeta], zeta carried by the
kernel tube from its floor as in OCR v3D's training labels and its key-script flights.

OCR's scan: rendered each step from the true room's distance field (retrain/build_fields.py) at the
sensor's measured pose and attitude, with the scan model the network was trained on
(retrain/ocr3d_data.Renderer). PixelHJ's arm in these flights, network_full, reads the true room
whole; OCR reads a perfect scan of the true room from where the drone is. (The floor-only scenes
the route flights use show walls and obstacles without colliding them; the rendered scan does not
depend on how the simulator draws them.)

Subcommands:
    check  Fly routes on PixelHJ's AnalyticSimulator (no ROS, no Isaac): a test of the loop.
    plan   Copy a plan.json of the "none" arm (route_flight.py plan --set deploy.value_source=none,
           --network <solve run>) as an OCR v3D plan: same routes, files named ocr3d.json.
    batch  Fly the plan's sessions on AirStack (an OCR plan, or a none plan: deploy's unfiltered arm): route_flight.py's batch with ocr/routes/fly.sh, which
           brings AirStack up as PixelHJ's fly.sh MODE=routes does and runs `fly` in the robot container.
    fly    One AirStack session (in the robot container): fly_routes.py's session with OCR's flights.

    python3 baselines/ocr/ocr3d_routes.py plan --from $PIXELHJ/routes_plan/none_full/plan.json \\
        --out $PIXELHJ/routes_plan/ocr3d_full
    python3 baselines/ocr/ocr3d_routes.py check --plan $PIXELHJ/routes_plan/ocr3d_full/plan.json --room 39 --routes 0 1
    ROUTES_TIMEOUT=7200 python3 baselines/ocr/ocr3d_routes.py batch --plan $PIXELHJ/routes_plan/ocr3d_full/plan.json \\
        --name ocr3d --rooms 55 182 39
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
sys.path[:0] = [HERE, os.path.join(HERE, "retrain")]
SOURCE = "ocr3d"
"""The flight files' name (room<s>/route<k>/ocr3d.json) and the plan's value_source."""
V3D = os.path.join(os.path.dirname(HERE), "results", "ocr_v3d")
METHODS = (SOURCE, "none")
"""ocr3d: OCR's filter. none: deploy's unfiltered arm (fly_routes.py's flight), flown by this runner for its
take-off (TAKEOFF_SPEED)."""
TAKEOFF_SPEED = 0.25
"""m/s, the take-off climb under the first route's start (fly_routes.py's is filtered_teleop.TAKEOFF_SPEED,
1 m/s). At 1 m/s a low start (room 55 route 3, 0.66 m: 0.6 s) is reached before PX4's motors spin up; the
drone still rests on the floor, settles at once, and the start check ends the session (ocr3d_room55_s1,
2026-12-04). Only reached when a session starts at a low route, which only a restart after a crash does."""
SENSOR_OFFSET = (0.0, 0.0, 0.025)
"""The OS0's position in the body frame (m): ocr3d_teleop.py --sensor-offset."""


AIRBORNE_TOL = 0.1
"""m: the take-off waits until the drone is this close below the start height (AIRBORNE_WAIT_S at most)."""
AIRBORNE_WAIT_S = 15.0
TAKEOFF_ANCHOR = """            self.spin_for(self.T)
            self.hold_p, self.mode = self.hold_p + np.array([0.0, 0.0, dz]), "hold"
            return True
"""
TAKEOFF_WAIT = """            self.spin_for(self.T)
            self.hold_p, self.mode = self.hold_p + np.array([0.0, 0.0, dz]), "hold"
            end = self.now() + AIRBORNE_WAIT_S  # ocr3d_routes.py: wait until airborne (PX4's take-off ramp)
            while rclpy.ok() and self.pos[2] < z - AIRBORNE_TOL and self.now() < end:
                time.sleep(0.01)
            if self.pos[2] < z - AIRBORNE_TOL:
                self.get_logger().error(f"take-off: at {self.pos[2]:.3f} m after {AIRBORNE_WAIT_S} s, below {z:.3f} m")
                return False
            self.get_logger().info(f"take-off: airborne at {self.pos[2]:.3f} m")
            return True
"""


def import_fly_routes(pixelhj: str) -> Any:
    """PixelHJ's fly_routes.py with its take-off waiting until the drone is airborne.

    fly_routes.py's take-off climbs to the first route's start at TAKEOFF_SPEED and then settles
    (|v| <= SETTLE_SPEED for SETTLE_S). From a low start PX4's take-off ramp lifts the drone so slowly
    (1 cm in 3 s, none_room55_s1, 2026-12-04) that it settles still on the floor and the start check
    ends the session. Only a session that starts at a low route meets this: a restart after a crash,
    which PixelHJ's own batch (no crash) never needed. The scored flights are unchanged.
    """
    import importlib.util

    path = os.path.join(pixelhj, "scripts", "airstack", "fly_routes.py")
    source = open(path).read()
    if source.count(TAKEOFF_ANCHOR) != 1:
        raise SystemExit(f"{path}: take-off code changed; update ocr3d_routes.TAKEOFF_ANCHOR")
    spec = importlib.util.spec_from_loader("fly_routes", loader=None, origin=path)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = path
    module.AIRBORNE_WAIT_S, module.AIRBORNE_TOL = AIRBORNE_WAIT_S, AIRBORNE_TOL
    sys.modules["fly_routes"] = module
    exec(compile(source.replace(TAKEOFF_ANCHOR, TAKEOFF_WAIT), path, "exec"), module.__dict__)
    return module


def import_route_flight(pixelhj: str) -> Any:
    """PixelHJ's scripts/airstack/route_flight.py (with filtered_teleop's jax stand-ins)."""
    sys.path.insert(0, os.path.join(pixelhj, "scripts", "airstack"))
    import route_flight

    return route_flight


def yaw_of(rotation: np.ndarray) -> float:
    return math.atan2(rotation[1, 0], rotation[0, 0])


def rotz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class ScanOCR:
    """OCR v3D's network and rule on a scan rendered from the true room at the sensor's pose."""

    def __init__(self, checkpoint: str, calibration: str | None, margin: float | None, field_dir: str,
                 device: str | None, governed: Any, threshold: float, slack_coeff: float,
                 candidates: np.ndarray) -> None:
        import ocr3d_data as D
        from ocr3d_teleop import OCR3DFilter

        if margin is None:
            margin = json.load(open(calibration))["margin"] if calibration else 0.0
        self.ocr = OCR3DFilter(checkpoint, device, governed, threshold, margin, slack_coeff, candidates)
        self.torch, self.device = self.ocr.torch, self.ocr.device
        self.room = D.Room(Path(field_dir), self.device, value=False)
        self.renderer = D.Renderer(self.ocr.scan, self.device)
        self.meta = {"checkpoint": checkpoint, "calibration": calibration, "margin": margin,
                     "threshold": threshold, "slack_coeff": slack_coeff, "field": field_dir,
                     "scan": "rendered from the true room's distance field at the measured sensor pose"}

    def filter(self, position: np.ndarray, rotation: np.ndarray, p: np.ndarray, u: np.ndarray, zeta: float,
               a_nom: np.ndarray, dt: float, usable_speed: float) -> dict:
        """OCR's command for the reference (p, u, zeta) from the drone at (position, rotation)."""
        torch = self.torch
        yaw = yaw_of(rotation)
        sensor = position + rotation @ np.asarray(SENSOR_OFFSET)
        tilt = rotz(-yaw) @ rotation  # body -> level (the drone's yaw frame)
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)[None]  # noqa: E731
        with torch.no_grad():
            image = self.renderer.render(self.room, t(sensor), t(yaw), t(tilt))
        self.ocr.encode(image)
        out = self.ocr.filter(p, u, zeta, sensor, yaw, a_nom, dt, usable_speed)
        out["valid_share"] = float((image < self.ocr.scan.max_range).float().mean())
        return out


class ExactOCR:
    """OCR's rule on PixelHJ's exact reference value of the room (central differences; ocr3d_teleop.py
    GTFilter): a check of the rule and of this arm, not a method (`--value exact`)."""

    def __init__(self, reference: str, governed: Any, threshold: float, slack_coeff: float,
                 candidates: np.ndarray) -> None:
        from ocr3d_teleop import GTFilter
        from utils.governed.flight.filter import GridValue

        z = np.load(reference)
        axes = [z[f"axis_{i}"] for i in range(7)]
        self.gt = GTFilter(GridValue(axes, z["value"]), axes, governed, threshold, 0.0, slack_coeff, candidates)
        self.meta = {"value": "exact", "reference": reference, "threshold": threshold, "slack_coeff": slack_coeff}

    def filter(self, position: np.ndarray, rotation: np.ndarray, p: np.ndarray, u: np.ndarray, zeta: float,
               a_nom: np.ndarray, dt: float, usable_speed: float) -> dict:
        out = self.gt.filter(p, u, zeta, position, yaw_of(rotation), a_nom, dt, usable_speed)
        out["valid_share"] = 1.0
        return out


def make_flight_class(RF: Any) -> type:
    """RouteFlight with OCR's filter: `OCRRouteFlight.ocr` (a ScanOCR) is set before flying."""

    class OCRRouteFlight(RF.RouteFlight):
        """`RouteFlight` (route_flight.py, PixelHJ 413702e) on deploy's "none" arm, whose decision
        step is OCR's: `step` is RouteFlight.step with the unfiltered decision replaced by OCR's
        rule on the scan at the measured pose, admissible as deploy's commands are.
        """

        ocr: ScanOCR | None = None

        def step(self, drone: Any) -> tuple[Any, Any]:
            F, world, state, settings, dt = self.F, self.world, self.state, self.settings, self.dt
            from utils.governed.flight.filter import PilotCommand, world_target
            from utils.governed.flight.plant import carried_tube, measured_tube
            from utils.governed.flight.timing import timed

            times = {}
            state.drone = drone
            zeta_p = float(measured_tube(drone, state.reference, world.tube)[0])
            zeta = self.carried if world.carried else zeta_p
            if world.measured_gain is not None:
                zeta = world.measured_gain * zeta_p
            if self.k % self.rebuild_steps == 0:
                state.rebuilt = F.rebuild(world, self.setup.arm, self.voxels, self.pilot, state, settings,
                                          times, self.ego)
            reference = state.reference
            heading_now = F.heading_of(state)
            command = PilotCommand(np.array([heading_now]), np.zeros((1, 3)), np.zeros(1))
            with timed(times, "pilot"):
                command = self.pilot.command(reference.position[0], heading_now)
            desired = world_target(command, dt)[0]
            gate = state.rebuilt.gate
            nominal = gate.nominal(reference.velocity, desired[None], dt)
            zeta_ocr = self.carried  # OCR's state: zeta carried from its floor (its labels' and key-script flights')
            with timed(times, "decision"):
                res = self.ocr.filter(drone.position[0], drone.rotation[0], reference.position[0].copy(),
                                      reference.velocity[0].copy(), zeta_ocr, nominal[0], dt, gate.usable_speed)
                accel = gate.admissible(reference.velocity, np.asarray(res["a"], float)[None], dt)[0]
            changed = bool(np.linalg.norm(accel - nominal[0]) > 1e-6)
            decision = F.Decision(accel, changed, False, "ocr" if res["intervening"] else "nominal", [])
            reference.accel = decision.accel[None]
            state.committed = []
            F.record_step(self.record, world, state, zeta, desired, nominal, decision, command,
                          self.pilot.inputs())
            for key, val in (("zeta_p", zeta_p), ("contact", False), ("timing_ms", times),
                             ("ocr_value", res["value"]), ("ocr_intervening", bool(res["intervening"])),
                             ("ocr_slack", res["slack"]), ("ocr_vdot_nominal", res["vdot_nominal"]),
                             ("ocr_zeta", zeta_ocr), ("ocr_valid_share", res["valid_share"])):
                self.record.setdefault(key, []).append(val)
            self.carried = carried_tube(self.carried, decision.accel, world.governed.decay,
                                        world.governed.tube_growth, world.governed.growth_offset, dt)
            self.p0, self.u0 = reference.position[0].copy(), reference.velocity[0].copy()
            self.k += 1
            return decision, command

        def result(self) -> dict:
            out = super().result()
            out["ocr"] = self.ocr.meta
            rec = self.record
            out["summary"]["ocr_intervening_share"] = float(np.mean(rec["ocr_intervening"])) if rec.get("ocr_intervening") else 0.0
            return out

    return OCRRouteFlight


def plan_record(path: str) -> dict:
    record = json.loads(Path(path).read_text())
    if record["value_source"] not in METHODS:
        raise SystemExit(f"{path}: value_source {record['value_source']}, not one of {METHODS} (make an OCR plan "
                         "with `plan`; a none plan with route_flight.py plan --set deploy.value_source=none)")
    return record


def build_ocr(args: argparse.Namespace, deploy: Any, room: int, field_root: str) -> "ScanOCR | ExactOCR":
    from utils.governed.flight.filter import candidate_lattice

    world = deploy.room(room).world
    candidates = candidate_lattice(world.governed.accel_max, deploy.config.deploy.candidate_levels, 3)
    if getattr(args, "value", "network") == "exact":
        return ExactOCR(os.path.join(field_root, f"room{room}", "reference.npz"), world.governed, args.threshold,
                        args.slack_coeff, candidates)
    return ScanOCR(args.checkpoint, args.calibration, args.margin, os.path.join(field_root, f"room{room}"),
                   args.device, world.governed, args.threshold, args.slack_coeff, candidates)


def cmd_plan(args: argparse.Namespace) -> None:
    """plan.json of the none arm -> plan.json of OCR v3D (same routes; the deploy folder's records)."""
    import shutil

    src = Path(args.src)
    record = json.loads(src.read_text())
    if record["value_source"] != "none":
        raise SystemExit(f"{src}: plan the 'none' arm (route_flight.py plan --set deploy.value_source=none)")
    out = Path(args.out)
    (out / "deploy").mkdir(parents=True, exist_ok=True)
    for f in (src.parent / "deploy").glob("*.*"):
        shutil.copy(f, out / "deploy" / f.name)
    for d in (src.parent / "deploy").glob("room*"):
        (out / "deploy" / d.name).mkdir(exist_ok=True)
        shutil.copy(d / "routes.json", out / "deploy" / d.name / "routes.json")
    # success_table.py reads room*/route*/<deploy.value_source>.json: name OCR's files in the record
    config = out / "deploy" / "config.yaml"
    text = config.read_text()
    if text.count("  value_source: none\n") != 1:
        raise SystemExit(f"{config}: expected one 'value_source: none' line")
    config.write_text(text.replace("  value_source: none\n", f"  value_source: {SOURCE}  # OCR v3D on the none arm's nominal (ocr3d_routes.py)\n"))
    record["value_source"] = SOURCE
    record["from_plan"] = str(src)
    (out / "plan.json").write_text(json.dumps(record, indent=1))
    print(f"-> {out / 'plan.json'} ({sum(len(r['routes']) for r in record['rooms'].values())} routes)")


def cmd_check(args: argparse.Namespace) -> None:
    """Fly routes of the plan on PixelHJ's AnalyticSimulator."""
    record = plan_record(args.plan)
    pixelhj = args.pixelhj
    RF = import_route_flight(pixelhj)
    os.chdir(pixelhj)
    deploy = RF.Deploy(pixelhj, record["config"], record["set"], record["network"], args.device or "cpu")
    from utils.governed.flight.simulator import AnalyticSimulator

    if args.method == SOURCE:
        Flight = make_flight_class(RF)
        Flight.ocr = build_ocr(args, deploy, args.room, args.fields)
    else:
        Flight = RF.RouteFlight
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
        ocr = (f", OCR intervening {100 * s['ocr_intervening_share']:.0f}%, OCR V min {min(rec['ocr_value']):.3f}"
               if args.method == SOURCE else "")
        print(f"room {args.room} route {k}: {len(rec['accel'])} steps ({time.perf_counter() - t0:.0f} s), goal at "
              f"{s['reached_at']}, collision steps {s['collision_steps']}, min true clearance "
              f"{s['min_true_clearance']:.3f} m, final distance {s['final_distance']:.2f} m{ocr}", flush=True)
        if out:
            folder = out / f"room{args.room}" / f"route{k}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{args.method}.json").write_text(json.dumps(res))


def cmd_fly(args: argparse.Namespace) -> None:
    """One AirStack session (robot container): fly_routes.py's, with OCR's flights."""
    RF = import_route_flight(args.pixelhj)
    fly_routes = import_fly_routes(args.pixelhj)

    deploy = RF.Deploy(args.pixelhj, args.config, args.set, args.network, args.device)
    if deploy.config.deploy.value_source != "none":
        raise SystemExit("OCR flies on deploy's 'none' arm (its nominal); plan with deploy.value_source=none")
    fly_routes.ft.TAKEOFF_SPEED = args.takeoff_speed
    if args.method == SOURCE:
        Flight = make_flight_class(RF)
        Flight.ocr = build_ocr(args, deploy, args.room, args.fields)
        print(f"[ocr3d] {json.dumps(Flight.ocr.meta)}", flush=True)
        fly_routes.RouteFlight = Flight  # fly_routes.ros_run builds each scored flight from this name
    print(f"[ocr3d] method {args.method}, take-off climb {args.takeoff_speed} m/s", flush=True)
    session = fly_routes.Session(deploy, args.room, [int(k) for k in args.routes.split(",")], Path(args.out))
    session.source = args.method
    fly_routes.ros_run(args, session)


def cmd_batch(args: argparse.Namespace) -> None:
    """route_flight.py's batch with ocr/routes/fly.sh in place of PixelHJ's fly.sh."""
    os.environ["OCR_METHOD"] = plan_record(args.plan)["value_source"]  # ocr/routes/fly.sh: fly --method
    RF = import_route_flight(args.pixelhj)
    RF.HERE = os.path.join(HERE, "routes")  # batch runs <HERE>/fly.sh
    os.chdir(args.pixelhj)  # plan.json's network path is relative to PixelHJ's root
    RF.batch(args)


def ocr_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--checkpoint", default=os.path.join(V3D, "train", "best.pt"))
    p.add_argument("--calibration", default=os.path.join(V3D, "train", "calibration.json"))
    p.add_argument("--margin", type=float, default=None, help="default: the calibration's")
    p.add_argument("--fields", default=os.path.join(V3D, "reference"), help="folder of room<s>/field.npz")
    p.add_argument("--threshold", type=float, default=0.35, help="ocr3d_teleop.py's")
    p.add_argument("--slack-coeff", type=float, default=1e6, help="ocr3d_teleop.py's")
    p.add_argument("--value", choices=("network", "exact"), default="network",
                   help="exact: OCR's rule on PixelHJ's exact value (<fields>/room<s>/reference.npz), a check")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    default_pixelhj = os.path.expanduser("~/Development/PixelHJ")
    p = sub.add_parser("plan")
    p.add_argument("--from", dest="src", required=True, help="plan.json of the none arm")
    p.add_argument("--out", required=True)
    p = sub.add_parser("check")
    p.add_argument("--plan", required=True)
    p.add_argument("--pixelhj", default=default_pixelhj)
    p.add_argument("--room", type=int, required=True)
    p.add_argument("--routes", type=int, nargs="+", default=[0])
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None, help="write room<s>/route<k>/<method>.json here")
    p.add_argument("--method", choices=METHODS, default=SOURCE)
    ocr_args(p)
    p = sub.add_parser("fly")
    p.add_argument("--pixelhj", default="/opt/PixelHJ")
    p.add_argument("--config", required=True)
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--network", required=True, help="the solve run (deploy's none arm records its value)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--room", type=int, required=True)
    p.add_argument("--routes", required=True)
    p.add_argument("--true-pose", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--method", choices=METHODS, default=SOURCE)
    p.add_argument("--takeoff-speed", type=float, default=TAKEOFF_SPEED)
    ocr_args(p)
    p = sub.add_parser("batch")
    p.add_argument("--plan", required=True)
    p.add_argument("--pixelhj", default=default_pixelhj)
    p.add_argument("--name", default=SOURCE)
    p.add_argument("--rooms", type=int, nargs="*", default=None)
    args = ap.parse_args()
    {"plan": cmd_plan, "check": cmd_check, "fly": cmd_fly, "batch": cmd_batch}[args.command](args)


if __name__ == "__main__":
    main()
