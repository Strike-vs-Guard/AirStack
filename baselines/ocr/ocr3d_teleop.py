#!/usr/bin/env python3
"""OCR v3D in the loop on the AirStack sim drone: OCR's filter on PixelHJ's governed 3D dynamics,
flown the way PixelHJ's scripts/airstack/filtered_teleop.py flies PixelHJ (run by
baselines/fly_ocr3d.sh).

What is PixelHJ's, imported from its checkout: the dynamics and the reference the drone tracks
(state [p, u, zeta], control the reference acceleration a, |a| <= accel_max, kernel tube zeta
carried by the model: GovernedFilter.predict), the pilot (key script -> key_command ->
world_target), the nominal acceleration (GovernedFilter.nominal), the speed admissibility
(GovernedFilter.admissible), the start (reference at rest at the measured position, zeta at its
floor) and the stream to PX4: (p_ref, u, a) on setpoint_raw/local at 50 Hz, interpolated within
the 0.05 s step on the sim clock. The take-over, settle and odometry origin are as phase 1's
ocr_teleop.py (which mirrors filtered_teleop.py).

What is OCR's: the value. The network (baselines/ocr/retrain: upstream's DepthImageValueNN,
trained on PixelHJ's 3D values in its training rooms) maps the lidar's range image, built from
the latest OS0 cloud in the level frame of the drone's yaw, and the query [p_ref - p_sensor, u,
zeta] in that frame to V; V is lowered by the calibration margin. OCR's filter: the nominal when
V > threshold, else upstream's QP, min |a - a_nom|^2 + k s^2 s.t. dV/dt >= -s, with dV/dt =
dV/dp . u + dV/du . a + dV/dzeta (-decay zeta + growth |a| + offset) (dV/dzeta clipped at 0 to
keep the problem convex: conservative), |a| <= accel_max and |u + a dt| <= usable speed.

--dry-run ROOM_DIR flies without ROS or the simulator: the drone tracks the reference exactly and
the clouds are rendered from ROOM_DIR/field.npz (ocr3d_data.Renderer), for testing the loop.
--model none flies the pilot's nominal unfiltered (control flight). --model gt runs OCR's rule on
PixelHJ's exact reference value (central differences): a check of the rule, not a method.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import deque
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "retrain")]
import ocr_core as oc  # noqa: E402

SEND_HZ = 50.0
ODOM_WAIT_S = 10.0
CLOUD_WAIT_S = 20.0
TAKEOVER_S = 2.0
CHECK_S = 1.0
SETTLE_SPEED = 0.040
SETTLE_S = 1.0
SETTLE_TIMEOUT_S = 20.0
POSE_GAP_S = 0.05
CLOUD_STALE_S = 0.5
CLOUDS_MERGED = 2     # the RTX lidar's messages miss an azimuth wedge every other frame (smoke_ocr3d_39):
#                       the image is built from the union of the last two clouds, each placed with its own pose
HOLD_AFTER_S = 5.0
TAKEOFF_SPEED = 1.0     # m/s climb (--takeoff-z): PixelHJ filtered_teleop.py's, the speed AirStack's take-off task flew
TAKEOFF_STREAM_S = 1.0  # sim s of setpoints before OFFBOARD: PX4 drops offboard after COM_OF_LOSS_T (1 s) without them
SERVICE_WAIT_S = 5.0
NS = "/robot_1/interface"
GRAVITY = 9.81


def import_pixelhj(root: str):
    sys.path.insert(0, os.path.join(root, "scripts", "airstack"))
    import filtered_teleop as FT  # PixelHJ's teleop: its import_pixelhj registers jax stand-ins

    F, T, GovernedSettings, TeleopConfig = FT.import_pixelhj(root)
    return FT, F, T, GovernedSettings, TeleopConfig


def solve_ocr_qp(a_nom: np.ndarray, gu: np.ndarray, k: float, c: float, accel_max: float, u: np.ndarray,
                 speed: float, dt: float, candidates: np.ndarray, slack_coeff: float) -> "tuple[np.ndarray, float]":
    """min |a - a_nom|^2 + slack_coeff max(0, -h(a))^2, h(a) = gu.a - k|a| + c (concave, k >= 0),
    s.t. |a| <= accel_max, |u + a dt| <= speed. Convex: a lattice start, then SLSQP.
    Returns (a, slack = max(0, -h(a)))."""
    from scipy.optimize import minimize

    def h(a):
        return a @ gu - k * np.linalg.norm(a, axis=-1) + c

    def f(a):
        return np.sum((a - a_nom) ** 2, axis=-1) + slack_coeff * np.maximum(0.0, -h(a)) ** 2

    def ok(a):
        return (np.linalg.norm(a, axis=-1) <= accel_max + 1e-9) & (np.linalg.norm(u + a * dt, axis=-1) <= speed + 1e-9)

    if ok(a_nom) and h(a_nom) >= 0:
        return a_nom.copy(), 0.0
    pool = np.vstack([candidates, a_nom[None], np.zeros((1, 3))])
    pool = pool[ok(pool)]
    best = pool[np.argmin(f(pool))]

    def grad(a):
        n = np.linalg.norm(a)
        dh = gu - (k * a / n if n > 1e-9 else 0.0)
        return 2 * (a - a_nom) - 2 * slack_coeff * max(0.0, -h(a)) * dh

    cons = [{"type": "ineq", "fun": lambda a: accel_max ** 2 - a @ a, "jac": lambda a: -2 * a},
            {"type": "ineq", "fun": lambda a: speed ** 2 - (u + a * dt) @ (u + a * dt),
             "jac": lambda a: -2 * dt * (u + a * dt)}]
    r = minimize(f, best, jac=grad, constraints=cons, method="SLSQP", options={"maxiter": 100, "ftol": 1e-10})
    a = r.x if (ok(r.x) and f(r.x) <= f(best)) else best
    return a, float(max(0.0, -h(a)))


class OCR3DFilter:
    """The network on the live image and OCR's rule (above)."""

    def __init__(self, checkpoint: str, device: str | None, governed: Any, threshold: float, margin: float,
                 slack_coeff: float, candidates: np.ndarray) -> None:
        import torch

        import ocr3d_data as D
        import ocr3d_model as M

        self.torch, self.D = torch, D
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.meta = M.load_checkpoint(checkpoint, self.device)
        self.scan = D.ScanParams(**self.meta["scan"])
        self.governed, self.threshold, self.margin = governed, threshold, margin
        self.slack_coeff, self.candidates = slack_coeff, candidates
        self.latent = None

    def image(self, world: np.ndarray, sensor: np.ndarray, yaw: float):
        """The level range image [1, rows, cols] of world points seen from `sensor` at `yaw`."""
        torch = self.torch
        rel = torch.as_tensor(world - sensor, dtype=torch.float32, device=self.device)[None]
        valid = torch.linalg.norm(rel, dim=-1) >= self.scan.near_range
        return self.D.level_image(rel, valid, torch.tensor([yaw], dtype=torch.float32, device=self.device), self.scan)

    def encode(self, img) -> None:
        with self.torch.no_grad():
            self.latent = self.model.encode(img)

    def inputs(self, p: np.ndarray, u: np.ndarray, zeta: float, sensor: np.ndarray, yaw: float) -> np.ndarray:
        c, s = math.cos(-yaw), math.sin(-yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return np.concatenate([rot @ (p - sensor), rot @ u, [zeta]])

    def value(self, states: np.ndarray, gradient: bool = False):
        """V - margin at the network inputs [M, 7] (and dV/dinput [M, 7])."""
        torch = self.torch
        x = torch.as_tensor(states, dtype=torch.float32, device=self.device).requires_grad_(gradient)
        with torch.set_grad_enabled(gradient):
            v = self.model.head(self.latent.expand(len(x), -1), x)
            g = torch.autograd.grad(v.sum(), x)[0].cpu().numpy().astype(float) if gradient else None
        return v.detach().cpu().numpy().astype(float) - self.margin, g

    def filter(self, p: np.ndarray, u: np.ndarray, zeta: float, sensor: np.ndarray, yaw: float,
               a_nom: np.ndarray, dt: float, usable_speed: float) -> dict:
        x = self.inputs(p, u, zeta, sensor, yaw)
        (v,), g = self.value(x[None], gradient=True)
        g = g[0]
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])  # yaw frame -> world
        gp, gu, gz = rot @ g[:3], rot @ g[3:6], float(g[6])
        out = dict(value=float(v), grad=np.concatenate([gp, gu, [gz]]), intervening=False, slack=0.0,
                   vdot_nominal=np.nan)
        return ocr_rule(out, gp, gu, gz, u, zeta, a_nom, dt, usable_speed, self.governed, self.threshold,
                        self.candidates, self.slack_coeff)


def ocr_rule(out: dict, gp: np.ndarray, gu: np.ndarray, gz: float, u: np.ndarray, zeta: float, a_nom: np.ndarray,
             dt: float, usable_speed: float, gv: Any, threshold: float, candidates: np.ndarray,
             slack_coeff: float) -> dict:
    """OCR's rule on V (out["value"]) and its world-frame gradient: the nominal above threshold, else the QP."""
    k = gv.tube_growth * max(-gz, 0.0)
    cst = float(gp @ u + gz * (-gv.decay * zeta + gv.growth_offset))
    out["vdot_nominal"] = float(gu @ a_nom - k * np.linalg.norm(a_nom) + cst)
    if out["value"] > threshold:
        out["a"] = a_nom.copy()
        return out
    a, slack = solve_ocr_qp(a_nom, gu, k, cst, gv.accel_max, u, usable_speed, dt, candidates, slack_coeff)
    out.update(a=a, intervening=True, slack=slack)
    return out


class GTFilter:
    """OCR's rule on PixelHJ's exact reference value (central differences, half a grid step): a check of the
    rule and the QP. If this flies safe, a failing ocr flight is the network's fault, not the filter's."""

    def __init__(self, gt_value: Any, axes: list, governed: Any, threshold: float, margin: float,
                 slack_coeff: float, candidates: np.ndarray) -> None:
        self.gt, self.governed, self.threshold, self.margin = gt_value, governed, threshold, margin
        self.slack_coeff, self.candidates = slack_coeff, candidates
        self.h = np.array([(a[1] - a[0]) / 2 for a in axes])
        self.meta = {"model": "gt"}

    def inputs(self, p: np.ndarray, u: np.ndarray, zeta: float, sensor: np.ndarray, yaw: float) -> np.ndarray:
        return np.concatenate([p, u, [zeta]])

    def value(self, states: np.ndarray, gradient: bool = False):
        v = self.gt(states[:, :3], states[:, 3:6], states[:, 6]) - self.margin
        if not gradient:
            return v, None
        g = np.zeros_like(states)
        for i in range(7):
            d = np.zeros(7); d[i] = self.h[i]
            hi, lo = states + d, states - d
            g[:, i] = (self.gt(hi[:, :3], hi[:, 3:6], hi[:, 6]) - self.gt(lo[:, :3], lo[:, 3:6], lo[:, 6])) / (2 * self.h[i])
        return v, g

    def filter(self, p: np.ndarray, u: np.ndarray, zeta: float, sensor: np.ndarray, yaw: float,
               a_nom: np.ndarray, dt: float, usable_speed: float) -> dict:
        (v,), g = self.value(self.inputs(p, u, zeta, sensor, yaw)[None], gradient=True)
        g = g[0]
        out = dict(value=float(v), grad=g.copy(), intervening=False, slack=0.0, vdot_nominal=np.nan)
        return ocr_rule(out, g[:3], g[3:6], float(g[6]), u, zeta, a_nom, dt, usable_speed, self.governed,
                        self.threshold, self.candidates, self.slack_coeff)


class Flight:
    """Per-step logic, no ROS: pilot -> nominal -> OCR (or none) -> reference."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.FT, self.F, self.T, GovernedSettings, TeleopConfig = import_pixelhj(args.pixelhj)
        cfg = json.load(open(args.settings))
        if args.speed_share is not None:
            cfg["speed_share"] = args.speed_share
        self.cfg = cfg
        self.governed = GovernedSettings(**cfg["governed"])
        self.dt = cfg["control_dt"]
        self.teleop = TeleopConfig(cfg["speed_share"], cfg["yaw_share"])
        self.yaw_rate_max = math.radians(cfg["yaw_rate_max_deg"])
        z = np.load(args.reference)
        axes = [z[f"axis_{i}"] for i in range(7)]
        self.gt_value = self.F.GridValue(axes, z["value"])
        self.clearance = self.F.RegularGridInterpolator(tuple(axes[:3]), z["l"].astype(np.float32),
                                                        bounds_error=False, fill_value=-1.0)
        candidates = self.F.candidate_lattice(self.governed.accel_max, cfg["candidate_levels"], 3)
        self.gate = self.F.GovernedFilter(self.governed, self.gt_value, candidates, cfg["segment_points"],
                                          cfg["threshold"], int(cfg.get("argmax_steps", 0)),
                                          park_margin=float(cfg.get("park_margin", 0.0)))
        self.filter = None
        if args.model == "ocr":
            self.filter = OCR3DFilter(args.checkpoint, args.device, self.governed, args.threshold, args.margin,
                                      args.slack_coeff, candidates)
        elif args.model == "gt":
            self.filter = GTFilter(self.gt_value, axes, self.governed, args.threshold, args.margin or 0.0,
                                   args.slack_coeff, candidates)
        self.script = self.T.load_key_script(args.keys)
        self.script_s = float(sum(self.script.seconds))
        self.steps: list[dict] = []
        self.p = self.u = self.a = None
        self.zeta = self.yaw = self.key_t = 0.0
        self.k = 0

    def start(self, position: np.ndarray, yaw: float) -> None:
        self.p, self.u, self.a = np.asarray(position, float).copy(), np.zeros(3), np.zeros(3)
        self.zeta = self.governed.growth_offset / self.governed.decay
        self.yaw, self.key_t, self.k = float(yaw), 0.0, 0

    def done(self) -> bool:
        return self.key_t > self.script_s + HOLD_AFTER_S

    def step(self, t_sim: float, pos: np.ndarray, vel: np.ndarray, yaw: float, quat: tuple,
             cloud: "tuple[float, np.ndarray] | None") -> dict:
        t0 = time.perf_counter()
        F, gv, dt = self.F, self.governed, self.dt
        keys = self.script.keys_at(self.key_t)
        axes = self.T.key_axes(keys)
        command = self.T.key_command(axes, yaw, gv.speed_max, self.yaw_rate_max, self.teleop)
        desired = F.world_target(command, dt)[0]
        a_nom = self.gate.nominal(self.u[None], desired[None], dt)[0]
        sensor = np.asarray(pos, float) + oc.quat_matrix(quat) @ np.asarray(self.args.sensor_offset, float)
        rec = dict(t=self.k * dt, t_sim=t_sim, wall=time.time(), quat=np.asarray(quat, float), keys=keys,
                   axes=np.asarray(axes, float), pilot_velocity=np.asarray(command.velocity[0], float),
                   desired=np.asarray(desired, float), heading=float(yaw), yaw_ref=self.yaw,
                   yaw_rate=float(command.yaw_rate[0]), key_t=self.key_t, p=self.p.copy(), u=self.u.copy(),
                   zeta=self.zeta, nominal=a_nom.copy(), p_meas=np.asarray(pos, float), v_meas=np.asarray(vel, float),
                   sensor=sensor, e_norm=float(np.linalg.norm(np.asarray(pos, float) - self.p)))
        extra = dict(value=np.nan, value_next=np.nan, grad=np.full(7, np.nan), intervening=False, slack=np.nan,
                     vdot_nominal=np.nan, stale=False, cloud_age=np.nan, cloud_points=0,
                     image=np.full((32, 128), np.nan, np.float16))
        if self.filter is None:
            a = a_nom
        else:
            stale = cloud is None or t_sim - cloud[0] > CLOUD_STALE_S
            if stale:  # no scan: brake (upstream: no scan -> stop)
                a = self.gate.nominal(self.u[None], np.zeros((1, 3)), dt)[0]
                extra.update(stale=True)
            else:
                if isinstance(self.filter, OCR3DFilter):
                    img = self.filter.image(cloud[1], sensor, yaw)
                    self.filter.encode(img)
                    extra.update(image=img[0].cpu().numpy().astype(np.float16))
                res = self.filter.filter(self.p, self.u, self.zeta, sensor, yaw, a_nom, dt, self.gate.usable_speed)
                a = res.pop("a")
                extra.update(res)
            extra.update(cloud_age=np.nan if cloud is None else t_sim - cloud[0],
                         cloud_points=0 if cloud is None else len(cloud[1]))
        a = self.gate.admissible(self.u[None], np.asarray(a, float)[None], dt)[0]
        p1, u1, z1 = self.gate.predict(self.p[None], self.u[None], np.array([self.zeta]), a[None], dt)
        if self.filter is not None and not extra["stale"]:
            x1 = self.filter.inputs(p1[0], u1[0], float(z1[0]), sensor, yaw)
            extra["value_next"] = float(self.filter.value(x1[None])[0][0])
        rec.update(extra, a=a.copy(), changed=bool(np.linalg.norm(a - a_nom) > 1e-6),
                   v_gt_now=float(self.gt_value(self.p[None], self.u[None], np.array([self.zeta]))[0]),
                   v_gt_next=float(self.gt_value(p1, u1, z1)[0]), l_ref=float(self.clearance(self.p[None])[0]),
                   zeta_pred=float(z1[0]))
        rec["ms"] = 1e3 * (time.perf_counter() - t0)
        self.steps.append(rec)
        self.a, self.p, self.u, self.zeta = a, p1[0], u1[0], float(z1[0])
        self.yaw += float(command.yaw_rate[0]) * dt
        self.key_t += dt
        self.k += 1
        return rec

    def ref_at(self, tau: float) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
        """(p, u, a) tau s into the step being executed (filtered_teleop.Governor.ref_at)."""
        tau = min(max(tau, 0.0), self.dt)
        p0 = self.p - self.u * self.dt + 0.5 * self.a * self.dt ** 2
        u0 = self.u - self.a * self.dt
        return p0 + u0 * tau + 0.5 * self.a * tau ** 2, u0 + self.a * tau, self.a

    def save(self, path: str, ticks: list[dict]) -> None:
        out = {}
        if self.steps:
            for key in self.steps[0]:
                vals = [s[key] for s in self.steps]
                out[f"step_{key}"] = np.array(vals, dtype=object if key == "keys" else None)
        if ticks:
            out.update({f"tick_{k}": np.array([t[k] for t in ticks]) for k in ticks[0]})
        meta = dict(self.filter.meta) if self.filter else {}
        out.update(settings_json=json.dumps(self.cfg), keys_json=open(self.args.keys).read(),
                   method=("gt3d" if isinstance(self.filter, GTFilter) else "ocr3d") if self.filter else "none3d", args_json=json.dumps(vars(self.args)),
                   network_json=json.dumps(meta, default=str))
        np.savez(path, **out)
        print(f"[ocr3d] saved {len(self.steps)} steps, {len(ticks)} ticks to {path}")


def summary(f: Flight) -> None:
    s = f.steps
    if not s:
        return
    ms = np.array([r["ms"] for r in s])
    vgt = np.array([r["v_gt_now"] for r in s])
    line = (f"[ocr3d] {len(s)} steps, step ms median {np.median(ms):.1f} p90 {np.percentile(ms, 90):.1f} "
            f"max {ms.max():.1f}; reference V (GT) min {vgt.min():.3f}, steps with GT V < 0: {(vgt < 0).sum()}")
    if f.filter is not None:
        inter = np.array([r["intervening"] for r in s])
        val = np.array([r["value"] for r in s], float)
        stale = np.array([r["stale"] for r in s])
        line += f"; intervening {inter.mean():.1%}, network V min {np.nanmin(val):.3f}, stale-cloud steps {stale.sum()}"
    print(line, flush=True)


def dry_run(args: argparse.Namespace) -> None:
    """Exact tracking in a rendered room: the drone is the reference; tilt from the acceleration."""
    import torch

    import ocr3d_data as D

    f = Flight(args)
    dev = getattr(f.filter, "device", None) or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    room = D.Room(__import__("pathlib").Path(args.dry_run), dev, value=False)
    scan = getattr(f.filter, "scan", None) or D.ScanParams()
    full = D.ScanParams(**{**scan.__dict__, "beam_stride": 1})  # the flight sees every beam
    renderer = D.Renderer(full, dev)
    start = np.asarray(args.dry_start, float)
    f.start(start, math.radians(args.dry_yaw_deg))
    pos, vel, yaw = start.copy(), np.zeros(3), f.yaw
    while not f.done():
        bz = np.array([f.a[0], f.a[1], GRAVITY + f.a[2]])
        bz /= np.linalg.norm(bz)
        c, s = math.cos(yaw), math.sin(yaw)
        xb = np.array([c, s, 0.0])
        yb = np.cross(bz, xb); yb /= np.linalg.norm(yb)
        xb = np.cross(yb, bz)
        r = np.stack([xb, yb, bz], 1)  # body -> world
        rel, valid = renderer.hits(room, torch.tensor(pos[None], dtype=torch.float32, device=dev),
                                   torch.tensor([yaw], dtype=torch.float32, device=dev),
                                   torch.tensor((oc.yaw_matrix(-math.degrees(yaw)) @ r)[None], dtype=torch.float32, device=dev))
        pts = (rel[0][valid[0]].cpu().numpy().astype(float)) + pos
        from scipy.spatial.transform import Rotation
        quat = tuple(Rotation.from_matrix(r).as_quat())
        f.step(f.k * f.dt, pos, vel, yaw, quat, (f.k * f.dt, pts))
        pos, vel, yaw = f.p.copy(), f.u.copy(), f.yaw
    summary(f)
    f.save(args.out, [])


def ros_run(args: argparse.Namespace) -> None:  # noqa: C901, PLR0915
    import rclpy
    from geometry_msgs.msg import PoseStamped, TwistStamped
    from mav_msgs.msg import AttitudeThrust, RateThrust, RollPitchYawrateThrust, TorqueThrust
    from mavros_msgs.msg import AttitudeTarget, PositionTarget
    from mavros_msgs.srv import CommandBool, SetMode
    from nav_msgs.msg import Odometry
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2

    sys.path.insert(0, HERE)
    from ocr_teleop import cloud_xyz, read_true_pose, rest_pose

    foreign_topics = [
        (f"{NS}/cmd_attitude_thrust", AttitudeThrust), (f"{NS}/cmd_rate_thrust", RateThrust),
        (f"{NS}/cmd_roll_pitch_yawrate_thrust", RollPitchYawrateThrust),
        (f"{NS}/cmd_torque_thrust", TorqueThrust), (f"{NS}/cmd_velocity", TwistStamped),
        (f"{NS}/velocity_command", TwistStamped), (f"{NS}/cmd_pose", PoseStamped),
        (f"{NS}/mavros/setpoint_raw/attitude", AttitudeTarget),
        (f"{NS}/mavros/setpoint_position/local", PoseStamped)]

    f = Flight(args)
    origin = np.asarray(args.origin, float)
    if args.true_frame:
        # PX4 fuses the true pose (Pegasus PEGASUS_TRUE_ODOMETRY=1): its local frame is the room frame
        origin = np.zeros(3)
        print("[ocr3d] --true-frame: PX4 local frame = room frame (origin 0), odometry = PX4's fusion of the true state")
    elif args.true_pose:
        origin = rest_pose(args.true_pose)
        print(f"[ocr3d] odometry origin = true rest pose {np.round(origin, 4)}")
    offset = np.asarray(args.sensor_offset, float)
    sensor_rotation = oc.yaw_matrix(args.sensor_yaw_deg)

    class Node3D(Node):
        def __init__(self) -> None:
            super().__init__("ocr3d_teleop", parameter_overrides=[Parameter("use_sim_time", value=True)])
            self.pub = self.create_publisher(PositionTarget, f"{NS}/mavros/setpoint_raw/local", 10)
            self.pos, self.vel, self.yaw, self.quat = None, np.zeros(3), 0.0, (0.0, 0.0, 0.0, 1.0)
            self.odom_buffer: deque = deque(maxlen=400)
            self.cloud, self.cloud_frame, self.cloud_gaps, self.clouds = None, None, 0, 0
            self.recent: deque = deque(maxlen=CLOUDS_MERGED)
            self.create_subscription(Odometry, args.odom_topic, self.on_odom, qos_profile_sensor_data)
            if f.filter is not None:
                self.create_subscription(PointCloud2, args.cloud_topic, self.on_cloud, qos_profile_sensor_data)
            self.foreign: dict = {}
            for topic, typ in foreign_topics:
                self.create_subscription(typ, topic, lambda _m, t=topic: self.on_foreign(t), 10)
            self.mode = "idle"
            self.hold_p, self.hold_yaw = None, 0.0
            self.t_step = None
            self.ticks: list[dict] = []
            self.create_timer(1.0 / SEND_HZ, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

        def now(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def on_odom(self, msg: Any) -> None:
            p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
            self.quat = (q.x, q.y, q.z, q.w)
            self.pos = np.array([p.x, p.y, p.z]) + origin
            self.vel = oc.quat_matrix(self.quat) @ np.array([v.x, v.y, v.z])
            x, y, z, w = self.quat
            self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self.odom_buffer.append((msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec, self.pos, self.quat))

        def on_cloud(self, msg: Any) -> None:
            self.cloud_frame = msg.header.frame_id
            t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
            if not self.odom_buffer:
                return
            stamp, pos, quat = min(self.odom_buffer, key=lambda o: abs(o[0] - t))
            if abs(stamp - t) > POSE_GAP_S:
                self.cloud_gaps += 1
                return
            self.recent.append((t, oc.cloud_to_world(cloud_xyz(msg), pos, quat, offset, args.self_range, sensor_rotation)))
            fresh = [c for s_, c in self.recent if t - s_ <= CLOUD_STALE_S]
            self.cloud = (t, np.vstack(fresh))  # stamped with the newest
            self.clouds += 1

        def on_foreign(self, topic: str) -> None:
            self.foreign[topic] = self.foreign.get(topic, 0) + 1

        def send(self, p: np.ndarray, u: np.ndarray, a: np.ndarray, yaw: float) -> None:
            m = PositionTarget()
            m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
            m.coordinate_frame = PositionTarget.FRAME_LOCAL_NED  # ENU in, MAVROS converts
            m.type_mask = PositionTarget.IGNORE_YAW_RATE
            m.position.x, m.position.y, m.position.z = (float(c) for c in np.asarray(p) - origin)
            m.velocity.x, m.velocity.y, m.velocity.z = (float(c) for c in u)
            m.acceleration_or_force.x, m.acceleration_or_force.y, m.acceleration_or_force.z = (float(c) for c in a)
            m.yaw = float(yaw)
            self.pub.publish(m)

        def tick(self) -> None:
            if self.mode == "idle":
                return
            now = self.now()
            if self.mode == "hold":
                p, u, a, yaw = self.hold_p, np.zeros(3), np.zeros(3), self.hold_yaw
            elif self.mode == "climb":  # straight up from hold_p at TAKEOFF_SPEED for climb_T, x, y and yaw held
                s_ = min(now - self.t_climb, self.climb_T)
                p = self.hold_p + np.array([0.0, 0.0, TAKEOFF_SPEED * s_])
                u = np.array([0.0, 0.0, TAKEOFF_SPEED if s_ < self.climb_T else 0.0])
                a, yaw = np.zeros(3), self.hold_yaw
            else:
                while now >= self.t_step + f.dt and not f.done():
                    self.t_step += f.dt
                    rec = f.step(self.t_step, self.pos, self.vel, self.yaw, self.quat, self.cloud)
                    if rec["stale"]:
                        self.get_logger().warn(f"t {rec['t']:.2f}: no cloud within {CLOUD_STALE_S} s: brake")
                if f.done():
                    p, u, a = f.p, np.zeros(3), np.zeros(3)
                    self.mode, self.hold_p, self.hold_yaw = "hold", f.p.copy(), f.yaw
                    self.get_logger().info("key script done: holding the last reference until exit")
                else:
                    p, u, a = f.ref_at(now - self.t_step)
                yaw = f.yaw
            self.send(p, u, a, yaw)
            self.ticks.append(dict(t=now, p_ref=np.asarray(p, float), u_ref=np.asarray(u, float),
                                   a_ref=np.asarray(a, float), yaw_ref=float(yaw), p_meas=np.asarray(self.pos, float),
                                   v_meas=np.asarray(self.vel, float), yaw_meas=self.yaw, step=f.k,
                                   phase={"hold": 0, "fly": 2, "climb": 3}[self.mode]))

        def spin_for(self, seconds: float) -> None:
            end = self.now() + seconds
            while rclpy.ok() and self.now() < end:
                rclpy.spin_once(self, timeout_sec=0.01)

        def mavros_call(self, typ: Any, name: str, request: Any) -> Any:
            client = self.create_client(typ, f"{NS}/mavros/{name}")
            if not client.wait_for_service(timeout_sec=SERVICE_WAIT_S):
                return None
            future = client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=SERVICE_WAIT_S)
            return future.result()

        def takeoff(self, z: float) -> bool:
            """PixelHJ filtered_teleop.py's take-off: stop pid_controller, stream a hold at the rest pose,
            OFFBOARD, arm, climb straight to room height z and hold there. False (logged) if a step fails."""
            r = subprocess.run(["pkill", "-x", "pid_controller"], check=False)
            self.get_logger().info(f"take-off: pkill pid_controller -> exit {r.returncode} (1 = no such process)")
            self.hold_p, self.hold_yaw, self.mode = np.array(self.pos), self.yaw, "hold"
            dz = z - self.hold_p[2]
            if dz <= 0:
                self.get_logger().error(f"take-off height {z} m is not above the rest pose {self.hold_p}")
                return False
            self.spin_for(TAKEOFF_STREAM_S)
            res = self.mavros_call(SetMode, "set_mode", SetMode.Request(custom_mode="OFFBOARD"))
            if res is None or not res.mode_sent:
                self.get_logger().error(f"take-off: set_mode OFFBOARD failed ({res})")
                return False
            res = self.mavros_call(CommandBool, "cmd/arming", CommandBool.Request(value=True))
            if res is None or not res.success:
                self.get_logger().error(f"take-off: arming failed ({res})")
                return False
            self.climb_T, self.t_climb, self.mode = dz / TAKEOFF_SPEED, self.now(), "climb"
            self.get_logger().info(f"take-off: armed, climbing {dz:.2f} m at {TAKEOFF_SPEED} m/s from "
                                   f"{np.round(self.hold_p, 3)}, yaw {math.degrees(self.hold_yaw):.1f} deg")
            self.spin_for(self.climb_T)
            self.hold_p, self.mode = self.hold_p + np.array([0.0, 0.0, dz]), "hold"
            self.get_logger().info(f"take-off: at {np.round(self.pos, 3)} (target {np.round(self.hold_p, 3)}), holding")
            return True

        def settle(self) -> bool:
            begin, calm = self.now(), None
            while rclpy.ok() and self.now() - begin < SETTLE_TIMEOUT_S:
                rclpy.spin_once(self, timeout_sec=0.01)
                if np.linalg.norm(self.vel) > SETTLE_SPEED:
                    calm = None
                elif calm is None:
                    calm = self.now()
                elif self.now() - calm >= SETTLE_S:
                    return True
            return False

    rclpy.init()
    n = Node3D()
    try:
        end = time.monotonic() + ODOM_WAIT_S
        while (n.pos is None or n.now() == 0.0) and time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.1)
        if n.pos is None or n.now() == 0.0:
            n.get_logger().error("no odometry or no /clock; exiting without sending anything")
            return
        if args.takeoff_z is not None:
            if not n.takeoff(args.takeoff_z):
                n.spin_for(1.0)
                return
            if not n.settle():
                n.get_logger().error(f"take-off: |v| did not settle below {SETTLE_SPEED} m/s at the top; holding 1 s, exiting")
                n.spin_for(1.0)
                return
            n.get_logger().info(f"take-off: settled at {np.round(n.pos, 3)}")
        if f.filter is not None:
            end = time.monotonic() + CLOUD_WAIT_S
            while n.cloud is None and time.monotonic() < end:
                rclpy.spin_once(n, timeout_sec=0.1)
            if n.cloud is None:
                n.get_logger().error(f"no cloud on {args.cloud_topic} (pose gaps {n.cloud_gaps}); exiting")
                return
            pts = n.cloud[1]
            sensor = n.pos + oc.quat_matrix(n.quat) @ offset
            r = np.linalg.norm(pts - sensor, axis=1)
            img = f.filter.image(pts, sensor, n.yaw) if isinstance(f.filter, OCR3DFilter) else None
            if img is not None:
                n.get_logger().info(
                    f"cloud frame {n.cloud_frame}: {len(pts)} points, range min {r.min():.2f} p1 {np.percentile(r, 1):.2f} "
                    f"max {r.max():.2f}; z {pts[:, 2].min():.2f}..{pts[:, 2].max():.2f}; image empty "
                    f"{float((img >= f.filter.scan.max_range).float().mean()):.1%}")
        n.get_logger().info(f"start {np.round(n.pos, 3)}, yaw {math.degrees(n.yaw):.1f} deg, model {args.model}")
        if args.true_pose:
            _, xyz = read_true_pose(args.true_pose)
            n.get_logger().info(f"hover check: |odometry - true| {np.linalg.norm(n.pos - xyz[-1]) * 1e3:.1f} mm")
        n.hold_p, n.hold_yaw, n.mode = np.array(n.pos), n.yaw, "hold"
        n.spin_for(TAKEOVER_S)
        r = subprocess.run(["pkill", "-x", "pid_controller"], check=False)
        n.get_logger().info(f"pkill pid_controller -> exit {r.returncode} (1 = no such process)")
        n.spin_for(0.5)
        n.foreign.clear()
        n.spin_for(CHECK_S)
        if n.foreign:
            n.get_logger().error(f"other command sources still active {n.foreign}; holding 1 s, exiting")
            n.spin_for(1.0)
            return
        if not n.settle():
            n.get_logger().error(f"|v| did not settle below {SETTLE_SPEED} m/s; holding 1 s, exiting")
            n.spin_for(1.0)
            return
        f.start(np.array(n.pos), n.yaw)
        n.t_step, n.mode = n.now(), "fly"
        n.get_logger().info(f"flying the key script ({f.script_s:.0f} s + {HOLD_AFTER_S:.0f} s), zeta {f.zeta:.3f}")
        while rclpy.ok() and not (f.done() and n.mode == "hold"):
            rclpy.spin_once(n, timeout_sec=0.01)
        n.spin_for(1.0)
        n.get_logger().info(f"done: clouds {n.clouds}, pose gaps {n.cloud_gaps}; saving and exiting")
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        summary(f)
        f.save(args.out, n.ticks)
        if rclpy.ok():
            if n.mode == "fly":
                n.mode, n.hold_p, n.hold_yaw = "hold", np.array(n.pos), f.yaw
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                rclpy.spin_once(n, timeout_sec=0.01)
            n.destroy_node()
            rclpy.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=("ocr", "gt", "none"), required=True,
                    help="gt: OCR's rule on the exact reference value (a check of the filter, not a method)")
    ap.add_argument("--checkpoint", default=None, help="train_ocr3d.py best.pt")
    ap.add_argument("--calibration", default=None, help="calibrate_ocr3d.py JSON: its margin (unless --margin)")
    ap.add_argument("--margin", type=float, default=None, help="subtracted from the network's V (m)")
    ap.add_argument("--threshold", type=float, default=0.35,
                    help="OCR engages at V <= this: upstream's filter_threshold (run_sims.py). 0.08 (PixelHJ's "
                         "flight threshold) is below the one-step drop of V at |a| = 6 (about 0.15), so the "
                         "nominal crosses V = 0 before the QP engages. The network margin is in --margin")
    ap.add_argument("--slack-coeff", type=float, default=1e6,
                    help="slack weight. Upstream's 1e3 was sized for controls in [0,2]x[-2,2]; against |a| <= 6 "
                         "it lets the QP trade a 0.1 m/s violation of dV/dt >= 0 for the pilot's command, and "
                         "OCR's rule drives into walls even on the exact value (--model gt). 1e6 is the smallest "
                         "weight with no obstacle entry on the exact value at every threshold tried (README)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--pixelhj", default=os.path.expanduser("~/Development/PixelHJ"))
    ap.add_argument("--settings", required=True, help="PixelHJ settings JSON (kernel_z3hyb2_settings.json)")
    ap.add_argument("--reference", required=True, help="PixelHJ reference.npz of the flown room (GT value, logged)")
    ap.add_argument("--keys", required=True)
    ap.add_argument("--speed-share", type=float, default=None)
    ap.add_argument("--true-pose", default=None)
    ap.add_argument("--origin", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--true-frame", action="store_true",
                    help="PX4 fuses the true pose (PEGASUS_TRUE_ODOMETRY=1): its local frame is the room frame, origin 0")
    ap.add_argument("--takeoff-z", type=float, default=None,
                    help="take off to this room height (m) as PixelHJ's filtered_teleop.py does (OFFBOARD, arm, "
                         "climb at 1 m/s), in place of AirStack's take-off task, which cannot arm under true odometry")
    ap.add_argument("--odom-topic", default="/robot_1/odometry_conversion/odometry")
    ap.add_argument("--cloud-topic", default="/robot_1/sensors/ouster/point_cloud_raw")
    ap.add_argument("--sensor-offset", type=float, nargs=3, default=[0.0, 0.0, 0.025])
    ap.add_argument("--sensor-yaw-deg", type=float, default=90.0, help="as ocr_teleop.py")
    ap.add_argument("--self-range", type=float, default=0.3, help="sensor-frame returns nearer than this are dropped")
    ap.add_argument("--dry-run", default=None, help="room folder (field.npz): fly without ROS, exact tracking")
    ap.add_argument("--dry-start", type=float, nargs=3, default=[0.0, 0.0, 2.0])
    ap.add_argument("--dry-yaw-deg", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.model == "ocr":
        if not args.checkpoint:
            ap.error("--model ocr needs --checkpoint")
        if args.margin is None:
            args.margin = json.load(open(args.calibration))["margin"] if args.calibration else 0.0
        print(f"[ocr3d] threshold {args.threshold}, margin {args.margin}", flush=True)
    (dry_run if args.dry_run else ros_run)(args)


if __name__ == "__main__":
    main()
