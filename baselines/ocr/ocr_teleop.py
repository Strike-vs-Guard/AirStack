#!/usr/bin/env python3
"""The OCR safety filter (or no filter) in the loop on the AirStack sim drone, flown the way
PixelHJ's scripts/airstack/filtered_teleop.py flies its filter (run by baselines/fly_baseline.sh).

Same pilot (key script, PixelHJ settings JSON: speed_max, speed_share, yaw), same take-over (hold,
pkill pid_controller, no other command source), same settle, same 0.05 s control step on the sim
clock and 50 Hz setpoint stream on setpoint_raw/local, same odometry origin (the simulator's true
rest pose) and the same .npz field names where they mean the same thing (step_t_sim, step_p_meas,
step_v_meas, step_desired, step_keys, ...), so one script compares the flights.

What differs is the filter and what it commands. OCR filters a unicycle command (v, w) with its
LiDAR value network (ocr_core.py: planar scan from the Ouster cloud, virtual heading phi, the exact
QP, upstream's disturbance estimator); PX4 gets the filtered world velocity v [cos phi, sin phi] in
x, y (velocity setpoint, as OCR commands its robot's velocity tracker) and the hover height in z.
--model none sends the pilot's world velocity unfiltered (the control flight); --model stub flies a
distance-based stand-in for the network (plumbing tests only, no checkpoint).

Inside the robot container:
    export ROS_DOMAIN_ID=1
    python3 /opt/ocr/ocr_teleop.py --model ocr --checkpoint /opt/ocr/model/checkpoint.pth \\
        --options /opt/ocr/model/options.pickle --settings /opt/ocr/settings.json \\
        --keys /opt/ocr/keys.json --speed-share 0.4 --true-pose /root/AirStack/robot/ros_ws/scratch/true_pose.csv \\
        --out /bags/ocr.npz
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ocr_core as oc  # noqa: E402

SEND_HZ = 50.0
ODOM_WAIT_S = 10.0
CLOUD_WAIT_S = 20.0
TAKEOVER_S = 2.0
CHECK_S = 1.0
SETTLE_SPEED = 0.040
SETTLE_S = 1.0
SETTLE_TIMEOUT_S = 20.0
POSE_GAP_S = 0.05     # sim s: largest |cloud stamp - odometry stamp| a cloud is placed with
CLOUD_STALE_S = 0.5   # sim s: an older cloud stops the drone (upstream: no scan -> zero velocity)
NS = "/robot_1/interface"


def read_true_pose(path: str) -> tuple[np.ndarray, np.ndarray]:
    """TruePoseLogger CSV -> (ros_t, xyz), as filtered_teleop.py."""
    z = np.genfromtxt(path, delimiter=",", names=True)
    return z["ros_t"], np.stack([z["x"], z["y"], z["z"]], 1)


def rest_pose(path: str, after_s: float = 1.0, still_m: float = 1e-3, min_s: float = 1.0) -> np.ndarray:
    """The room-frame rest position before take-off = PX4's odometry origin (filtered_teleop.py)."""
    t, xyz = read_true_pose(path)
    i = int(np.searchsorted(t, after_s))
    still = np.linalg.norm(xyz[i:] - xyz[i], axis=1) <= still_m
    n = int(np.argmin(still)) if not still.all() else len(still)
    if n < 2 or t[i + n - 1] - t[i] < min_s:
        raise SystemExit(f"{path}: no {min_s} s rest before take-off")
    return xyz[i:i + n].mean(0)


def cloud_xyz(msg: Any) -> np.ndarray:
    """[N, 3] float x, y, z of a PointCloud2 (float32 fields)."""
    offsets = {f.name: f.offset for f in msg.fields}
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3,
                      "offsets": [offsets["x"], offsets["y"], offsets["z"]], "itemsize": msg.point_step})
    a = np.frombuffer(bytes(msg.data), dtype=dtype, count=msg.width * msg.height)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(float)


class Flight:
    """The filter's per-step logic (no ROS): pilot -> nominal (v, w) -> scan -> OCR -> world velocity."""

    def __init__(self, args: argparse.Namespace, cfg: oc.OCRConfig) -> None:
        self.args, self.cfg = args, cfg
        self.script = oc.load_key_script(args.keys)
        self.pilot = oc.Pilot.from_settings(args.settings, self.script, args.speed_share)
        self.dt = self.pilot.dt
        self.filter = None
        if args.model != "none":
            import torch

            if args.model == "ocr":
                model, options, device = oc.load_value_network(args.checkpoint, args.options, args.device)
                if options["num_rays"] != cfg.scan.num_rays or list(options["rel_lidar_position"]) != list(cfg.scan.rel_position):
                    raise SystemExit(f"network options num_rays {options['num_rays']} rel_lidar_position "
                                     f"{options['rel_lidar_position']} differ from the scan {cfg.scan}")
            else:
                model, device = oc.StubValue(cfg.scan.num_rays, cfg.scan.rel_position), torch.device("cpu")
            self.filter = oc.OCRFilter(model, device, [cfg.v_min, cfg.w_min], [cfg.v_max, cfg.w_max],
                                       cfg.threshold, cfg.calibration_adjustment, cfg.slack_coeff)
        self.steps: list[dict] = []
        self.unicycle = self.dist = None
        self.phi_cont = 0.0
        self.prev = None  # (world control [vx, vy, dphi/dt] to store, phi_cont) of the last step

    def start(self, position: np.ndarray, yaw: float) -> None:
        self.pilot.start(yaw)
        self.unicycle = oc.VirtualUnicycle(yaw, self.cfg.w_min, self.cfg.w_max, self.cfg.adapter)
        self.phi_cont = yaw
        self.dist = oc.Disturbance(np.array([position[0], position[1], self.phi_cont]), self.dt, self.cfg.disturbance)
        self.prev = None

    def done(self) -> bool:
        return self.pilot.done()

    def step(self, t_sim: float, pos: np.ndarray, vel: np.ndarray, yaw: float, quat: tuple,
             cloud: tuple[float, np.ndarray] | None) -> dict:
        """One control step at sim time t_sim; `cloud` = (stamp, world points) or None."""
        t0 = time.perf_counter()
        ps = self.pilot.step(yaw)
        rec = dict(t=len(self.steps) * self.dt, t_sim=t_sim, wall=time.time(), quat=np.asarray(quat, float),
                   keys=ps.keys, axes=ps.axes, pilot_velocity=ps.body_velocity, desired=ps.desired,
                   heading=ps.heading, yaw_ref=ps.yaw_ref, yaw_rate=ps.yaw_rate, key_t=ps.key_t,
                   p_meas=np.asarray(pos, float), v_meas=np.asarray(vel, float))
        nan2, nan3 = np.full(2, np.nan), np.full(3, np.nan)
        extra = dict(phi=np.nan, nom_v=np.nan, nom_w=np.nan, v=np.nan, w=np.nan, value=np.nan, grad=nan3,
                     intervening=False, slack=np.nan, dst=nan2, lidar=np.full(self.cfg.scan.num_rays, np.nan),
                     snapped=False, cloud_age=np.nan, cloud_points=0, stale=False)
        if self.filter is None:
            u = ps.desired[:2].copy()
        else:
            # disturbance: the last step's world command over the interval up to this measurement
            if self.prev is not None:
                self.dist.store(self.prev, self.dt, np.array([pos[0], pos[1], self.phi_cont]))
            phi_before = self.unicycle.phi
            nom_v, nom_w, snapped = self.unicycle.nominal(ps.desired[:2])
            stale = cloud is None or t_sim - cloud[0] > CLOUD_STALE_S
            dst = self.dist.bounds()
            if stale:
                v, w, res, scan = 0.0, 0.0, None, extra["lidar"]
            else:
                scan = oc.planar_scan(cloud[1], np.asarray(pos, float), self.unicycle.phi, self.cfg.scan)
                res = self.filter.filter(scan, dst, nom_v, nom_w)
                v, w = float(res.control[0]), float(res.control[1])
            u = self.unicycle.advance(v, w, self.dt)
            # snap + turn; whatever branch the wrap picks, the stored state and rate use the same dphi
            dphi = oc.wrap_angle(self.unicycle.phi - phi_before)
            self.prev = np.array([u[0], u[1], dphi / self.dt])
            self.phi_cont += dphi
            extra.update(phi=self.unicycle.phi, nom_v=nom_v, nom_w=nom_w, v=v, w=w, dst=dst, lidar=scan,
                         snapped=snapped, stale=stale,
                         cloud_age=np.nan if cloud is None else t_sim - cloud[0],
                         cloud_points=0 if cloud is None else len(cloud[1]))
            if res is not None:
                extra.update(value=res.value, grad=res.grad, intervening=res.intervening, slack=res.slack)
        rec.update(extra, u=np.array([u[0], u[1], 0.0]), ms=1e3 * (time.perf_counter() - t0))
        self.steps.append(rec)
        return rec

    def save(self, path: str, ticks: list[dict]) -> None:
        out = {f"step_{k}": np.array([s[k] for s in self.steps]) for k in self.steps[0]} if self.steps else {}
        if ticks:
            out.update({f"tick_{k}": np.array([t[k] for t in ticks]) for k in ticks[0]})
        settings = json.loads(open(self.args.settings).read())
        if self.args.speed_share is not None:
            settings["speed_share"] = self.args.speed_share
        out.update(settings_json=json.dumps(settings), keys_json=open(self.args.keys).read(),
                   ocr_json=self.cfg.to_json(), method=self.args.model, args_json=json.dumps(vars(self.args)))
        np.savez(path, **out)
        print(f"[ocr] saved {len(self.steps)} steps, {len(ticks)} ticks to {path}")


def summary(f: Flight) -> None:
    s = f.steps
    if not s:
        return
    ms = np.array([r["ms"] for r in s])
    line = f"[ocr] {len(s)} steps, step ms median {np.median(ms):.1f} p90 {np.percentile(ms, 90):.1f} max {ms.max():.1f}"
    if f.filter is not None:
        inter = np.array([r["intervening"] for r in s])
        val = np.array([r["value"] for r in s], float)
        stale = np.array([r["stale"] for r in s])
        snaps = np.array([r["snapped"] for r in s])
        line += (f"; intervening {inter.mean():.1%}, V min {np.nanmin(val):.3f}, stale-cloud steps {stale.sum()}, "
                 f"snaps {snaps.sum()}, dst last {np.round(s[-1]['dst'], 3)}")
    print(line)


def ros_run(args: argparse.Namespace, cfg: oc.OCRConfig) -> None:  # noqa: C901, PLR0915
    import rclpy
    from geometry_msgs.msg import PoseStamped, TwistStamped
    from mav_msgs.msg import AttitudeThrust, RateThrust, RollPitchYawrateThrust, TorqueThrust
    from mavros_msgs.msg import AttitudeTarget, PositionTarget
    from nav_msgs.msg import Odometry
    from rclpy.clock import Clock, ClockType
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2

    foreign_topics = [
        (f"{NS}/cmd_attitude_thrust", AttitudeThrust), (f"{NS}/cmd_rate_thrust", RateThrust),
        (f"{NS}/cmd_roll_pitch_yawrate_thrust", RollPitchYawrateThrust),
        (f"{NS}/cmd_torque_thrust", TorqueThrust), (f"{NS}/cmd_velocity", TwistStamped),
        (f"{NS}/velocity_command", TwistStamped), (f"{NS}/cmd_pose", PoseStamped),
        (f"{NS}/mavros/setpoint_raw/attitude", AttitudeTarget),
        (f"{NS}/mavros/setpoint_position/local", PoseStamped)]

    f = Flight(args, cfg)
    origin = np.asarray(args.origin, float)
    if args.true_pose:
        origin = rest_pose(args.true_pose)
        print(f"[ocr] odometry origin = true rest pose {np.round(origin, 4)}")
    offset = np.asarray(args.sensor_offset, float)
    sensor_rotation = oc.yaw_matrix(args.sensor_yaw_deg)

    class OCRNode(Node):
        def __init__(self) -> None:
            super().__init__("ocr_teleop", parameter_overrides=[Parameter("use_sim_time", value=True)])
            self.pub = self.create_publisher(PositionTarget, f"{NS}/mavros/setpoint_raw/local", 10)
            self.pos, self.vel, self.yaw, self.quat = None, np.zeros(3), 0.0, (0.0, 0.0, 0.0, 1.0)
            self.odom_buffer: deque = deque(maxlen=400)
            self.cloud, self.cloud_frame, self.cloud_gaps, self.clouds = None, None, 0, 0
            self.create_subscription(Odometry, args.odom_topic, self.on_odom, qos_profile_sensor_data)
            if f.filter is not None:
                self.create_subscription(PointCloud2, args.cloud_topic, self.on_cloud, qos_profile_sensor_data)
            self.foreign: dict = {}
            for topic, typ in foreign_topics:
                self.create_subscription(typ, topic, lambda _m, t=topic: self.on_foreign(t), 10)
            self.mode = "idle"  # idle | hold | fly
            self.hold_p, self.hold_yaw, self.z_hold = None, 0.0, None
            self.t_step, self.u = None, np.zeros(3)
            self.ticks: list[dict] = []
            self.create_timer(1.0 / SEND_HZ, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

        def now(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def on_odom(self, msg: Any) -> None:
            p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
            self.quat = (q.x, q.y, q.z, q.w)
            r = oc.quat_matrix(self.quat)
            self.pos = np.array([p.x, p.y, p.z]) + origin
            self.vel = r @ np.array([v.x, v.y, v.z])  # twist is in the body frame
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
            self.cloud = (t, oc.cloud_to_world(cloud_xyz(msg), pos, quat, offset, cfg.scan.self_range, sensor_rotation))
            self.clouds += 1

        def on_foreign(self, topic: str) -> None:
            self.foreign[topic] = self.foreign.get(topic, 0) + 1

        def send_hold(self, p: np.ndarray, yaw: float) -> None:
            m = PositionTarget()
            m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
            m.coordinate_frame = PositionTarget.FRAME_LOCAL_NED  # ENU in, MAVROS converts
            m.type_mask = PositionTarget.IGNORE_YAW_RATE
            m.position.x, m.position.y, m.position.z = (float(c) for c in np.asarray(p) - origin)
            m.yaw = float(yaw)
            self.pub.publish(m)

        def send_velocity(self, u: np.ndarray, z: float, yaw: float) -> None:
            """World velocity in x, y; position (hover height) in z; yaw."""
            m = PositionTarget()
            m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), "map"
            m.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
            m.type_mask = (PositionTarget.IGNORE_PX | PositionTarget.IGNORE_PY | PositionTarget.IGNORE_AFX
                           | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ | PositionTarget.IGNORE_YAW_RATE)
            m.position.z = float(z - origin[2])
            m.velocity.x, m.velocity.y, m.velocity.z = float(u[0]), float(u[1]), 0.0
            m.yaw = float(yaw)
            self.pub.publish(m)

        def tick(self) -> None:
            if self.mode == "idle":
                return
            now = self.now()
            if self.mode == "hold":
                self.send_hold(self.hold_p, self.hold_yaw)
                u, p_ref, yaw = np.zeros(3), self.hold_p, self.hold_yaw
            else:
                while now >= self.t_step + f.dt and not f.done():
                    self.t_step += f.dt
                    rec = f.step(self.t_step, self.pos, self.vel, self.yaw, self.quat, self.cloud)
                    self.u = rec["u"]
                    if rec.get("stale"):
                        self.get_logger().warn(f"t {rec['t']:.2f}: no cloud within {CLOUD_STALE_S} s: stop")
                if f.done():
                    self.mode, self.hold_p, self.hold_yaw = "hold", np.array(self.pos), f.pilot.yaw
                    self.get_logger().info("key script done: holding the current position until exit")
                    self.send_hold(self.hold_p, self.hold_yaw)
                    u, p_ref, yaw = np.zeros(3), self.hold_p, self.hold_yaw
                else:
                    u, yaw = self.u, f.pilot.yaw
                    p_ref = np.array([np.nan, np.nan, self.z_hold])
                    self.send_velocity(u, self.z_hold, yaw)
            self.ticks.append(dict(t=now, u_ref=np.asarray(u, float), p_ref=np.asarray(p_ref, float),
                                   yaw_ref=float(yaw), p_meas=np.asarray(self.pos, float),
                                   v_meas=np.asarray(self.vel, float), yaw_meas=self.yaw, step=len(f.steps),
                                   phase={"hold": 0, "fly": 2}[self.mode]))

        def spin_for(self, seconds: float) -> None:
            end = self.now() + seconds
            while rclpy.ok() and self.now() < end:
                rclpy.spin_once(self, timeout_sec=0.01)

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
    n = OCRNode()
    try:
        end = time.monotonic() + ODOM_WAIT_S
        while (n.pos is None or n.now() == 0.0) and time.monotonic() < end:
            rclpy.spin_once(n, timeout_sec=0.1)
        if n.pos is None or n.now() == 0.0:
            n.get_logger().error("no odometry or no /clock; exiting without sending anything")
            return
        if f.filter is not None:
            end = time.monotonic() + CLOUD_WAIT_S
            while n.cloud is None and time.monotonic() < end:
                rclpy.spin_once(n, timeout_sec=0.1)
            if n.cloud is None:
                n.get_logger().error(f"no cloud on {args.cloud_topic} (pose gaps {n.cloud_gaps}); exiting")
                return
            pts = n.cloud[1]
            band = pts[np.abs(pts[:, 2] - n.pos[2]) <= cfg.scan.band]
            scan = oc.planar_scan(pts, n.pos, n.yaw, cfg.scan)
            n.get_logger().info(
                f"cloud frame {n.cloud_frame}: {len(pts)} points, {len(band)} in the band; world x "
                f"{pts[:, 0].min():.2f}..{pts[:, 0].max():.2f} y {pts[:, 1].min():.2f}..{pts[:, 1].max():.2f} "
                f"z {pts[:, 2].min():.2f}..{pts[:, 2].max():.2f}; scan min {scan.min():.2f} m")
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
        n.z_hold = float(n.pos[2])
        n.t_step, n.mode = n.now(), "fly"
        n.get_logger().info(f"flying the key script ({f.script.duration:.0f} s + {oc.HOLD_AFTER_S:.0f} s) at z {n.z_hold:.2f}")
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
                n.mode, n.hold_p, n.hold_yaw = "hold", np.array(n.pos), f.pilot.yaw
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                rclpy.spin_once(n, timeout_sec=0.01)
            n.destroy_node()
            rclpy.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=("ocr", "stub", "none"), required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--options", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--settings", required=True, help="PixelHJ settings JSON (the pilot's speed and yaw limits)")
    ap.add_argument("--keys", required=True, help="key script JSON")
    ap.add_argument("--speed-share", type=float, default=None, help="overrides the settings' speed_share")
    ap.add_argument("--true-pose", default=None, help="TruePoseLogger CSV: its rest pose is the odometry origin")
    ap.add_argument("--origin", type=float, nargs=3, default=[0.0, 0.0, 0.0])
    ap.add_argument("--odom-topic", default="/robot_1/odometry_conversion/odometry")
    ap.add_argument("--cloud-topic", default="/robot_1/sensors/ouster/point_cloud_raw")
    ap.add_argument("--sensor-offset", type=float, nargs=3, default=[0.0, 0.0, 0.025],
                    help="lidar in base_link (launch script lidar_offset)")
    ap.add_argument("--sensor-yaw-deg", type=float, default=90.0,
                    help="lidar frame yaw in base_link: Pegasus' spawn_rtx_lidar.py adds a corrective 90 deg yaw "
                         "to the OmniLidar prim and the cloud is published in that frame (fitted on smoke_stub_39: "
                         "90 deg puts the scan on room 39's surfaces, 0/180/270 do not)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--calibration", type=float, default=None, help="calibration_adjustment")
    ap.add_argument("--focus-radius", type=float, default=None)
    ap.add_argument("--band", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.model == "ocr" and not (args.checkpoint and args.options):
        ap.error("--model ocr needs --checkpoint and --options")
    cfg = oc.OCRConfig()
    if args.threshold is not None:
        cfg.threshold = args.threshold
    if args.calibration is not None:
        cfg.calibration_adjustment = args.calibration
    if args.focus_radius is not None:
        cfg.scan.focus_radius = args.focus_radius
    if args.band is not None:
        cfg.scan.band = args.band
    ros_run(args, cfg)


if __name__ == "__main__":
    main()
