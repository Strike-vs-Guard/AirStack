"""The OCR baseline's pieces that need no ROS: the key-script pilot, the planar LiDAR scan, the
two-variable safety QP, the value network wrapper and the holonomic adapter.

OCR (Lin, Peng, Bansal, "One Filter to Deploy Them All", arXiv:2412.09989; code in
./observation-conditioned-reachability) filters a quadruped's (v, w) command with a value network
V(x, y, th, d_xy, d_th, lidar[100]) trained on planar Dubins dynamics. On the drone:

- The pilot is PixelHJ's teleop pilot, step for step (`Pilot` reproduces `filtered_teleop.py`):
  the same key script gives the same world velocity sequence whatever the filter does, because the
  pilot's heading integrates the pilot's own yaw rate only.
- The scan is the Ouster cloud's points within `band` of the drone's height, projected to the
  plane and binned into OCR's 100 rays (min range per ray), then OCR's own preprocessing.
- The drone is holonomic, so OCR's heading th is a virtual heading `phi`: the direction the filter
  moves the drone in (`VirtualUnicycle`). The nominal (v, w) steers phi to the pilot's direction;
  while the commanded speed is ~0 phi snaps to it (a hovering drone has no heading to turn).
- The QP is upstream's (hardware/filter.py, utils/safety_filter.py) solved exactly in closed form,
  as the robot image has no cvxpy.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

UPSTREAM = os.environ.get("OCR_UPSTREAM") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "observation-conditioned-reachability")
HOLD_AFTER_S = 5.0  # sim s the filter keeps running with no keys after the script (as filtered_teleop.py)


def import_upstream(root: str | None = None) -> None:
    """Put the OCR checkout on sys.path (its modules import each other as `utils.*`)."""
    root = root or UPSTREAM
    if not os.path.isdir(os.path.join(root, "utils")):
        raise FileNotFoundError(f"no OCR checkout at {root} (git submodule update --init baselines/ocr)")
    if root not in sys.path:
        sys.path.insert(0, root)


def wrap_angle(a: float) -> float:
    """Angle in [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ----------------------------------------------------------------------------------------------
# Pilot: PixelHJ's key-script teleop pilot (utils/governed/flight/teleop.py + filtered_teleop.py)
# ----------------------------------------------------------------------------------------------

KEY_AXES = {"w": (0, 1.0), "s": (0, -1.0), "a": (1, 1.0), "d": (1, -1.0),
            "r": (2, 1.0), "f": (2, -1.0), "q": (3, 1.0), "e": (3, -1.0)}
"""Each key's axis (forward, left, up, yaw counterclockwise) and sign; opposite keys cancel."""


def key_axes(keys: str) -> np.ndarray:
    """[4] forward, left, up, yaw in {-1, 0, 1} for the pressed keys; unknown keys are ignored."""
    axes = np.zeros(4)
    for key in set(keys.lower()):
        if key in KEY_AXES:
            index, sign = KEY_AXES[key]
            axes[index] += sign
    return axes


@dataclass(frozen=True)
class KeyScript:
    """Keys held for given times, in turn; no keys after the last segment."""

    keys: tuple
    seconds: tuple

    def keys_at(self, time: float) -> str:
        ends = np.cumsum(self.seconds)
        index = int(np.searchsorted(ends, time, side="right"))
        return self.keys[index] if index < len(self.keys) else ""

    @property
    def duration(self) -> float:
        return float(sum(self.seconds))


def load_key_script(path: str | Path) -> KeyScript:
    """Read a JSON list of {"keys": str, "seconds": float}."""
    segments = json.loads(Path(path).read_text())
    if any(s["seconds"] <= 0 for s in segments):
        raise ValueError(f"{path}: every segment needs seconds > 0")
    return KeyScript(tuple(s["keys"] for s in segments), tuple(float(s["seconds"]) for s in segments))


@dataclass
class PilotStep:
    keys: str
    axes: np.ndarray          # [4]
    body_velocity: np.ndarray  # [3] forward, left, up (m/s)
    yaw_rate: float           # rad/s
    heading: float            # pilot yaw at the start of the step (rad)
    desired: np.ndarray       # [3] world velocity at the end of the step: R_z(heading + r dt) v
    key_t: float
    yaw_ref: float            # yaw reference (sent to PX4) at the start of the step (rad)


class Pilot:
    """The teleop pilot of filtered_teleop.py, without the filter: velocity
    `speed_share * speed_max * axes[:3]` (length clipped to speed_max) in the yaw frame of a heading
    that integrates the pilot's yaw rate `yaw_share * yaw_rate_max * axes[3]`.
    """

    def __init__(self, script: KeyScript, speed_max: float, speed_share: float, yaw_rate_max: float,
                 yaw_share: float, dt: float) -> None:
        self.script, self.speed_max, self.speed_share = script, speed_max, speed_share
        self.yaw_rate_max, self.yaw_share, self.dt = yaw_rate_max, yaw_share, dt
        self.yaw, self.key_t = 0.0, 0.0

    @classmethod
    def from_settings(cls, settings_path: str | Path, script: KeyScript,
                      speed_share: float | None = None) -> Pilot:
        """From a PixelHJ settings JSON (governed.speed_max, speed_share, yaw_share,
        yaw_rate_max_deg, control_dt); `speed_share` overrides the file's.
        """
        cfg = json.loads(Path(settings_path).read_text())
        return cls(script, float(cfg["governed"]["speed_max"]),
                   float(cfg["speed_share"] if speed_share is None else speed_share),
                   math.radians(cfg["yaw_rate_max_deg"]), float(cfg["yaw_share"]), float(cfg["control_dt"]))

    def start(self, yaw: float) -> None:
        self.yaw, self.key_t = float(yaw), 0.0

    def done(self) -> bool:
        return self.key_t > self.script.duration + HOLD_AFTER_S

    def step(self, heading: float | None = None) -> PilotStep:
        """One control step. `heading` is the drone's measured yaw, which filtered_teleop.py's ROS
        loop passes (the body frame of the sticks); None uses the pilot's own yaw reference (its
        dry run). `self.yaw`, the yaw reference sent to PX4, integrates the pilot's yaw rate.
        """
        keys = self.script.keys_at(self.key_t)
        axes = key_axes(keys)
        velocity = self.speed_share * self.speed_max * axes[:3]
        length = float(np.linalg.norm(velocity))
        if length > self.speed_max:
            velocity *= self.speed_max / length
        yaw_rate = self.yaw_share * self.yaw_rate_max * axes[3]
        heading = self.yaw if heading is None else float(heading)
        angle = heading + yaw_rate * self.dt
        c, s = math.cos(angle), math.sin(angle)
        desired = np.array([c * velocity[0] - s * velocity[1], s * velocity[0] + c * velocity[1], velocity[2]])
        out = PilotStep(keys, axes, velocity, float(yaw_rate), heading, desired, self.key_t, self.yaw)
        self.yaw += yaw_rate * self.dt
        self.key_t += self.dt
        return out


# ----------------------------------------------------------------------------------------------
# Planar scan from the 3D cloud
# ----------------------------------------------------------------------------------------------

@dataclass
class ScanParams:
    """OCR's input LiDAR (hardware/configs/default.yaml) and the drone's projection."""

    num_rays: int = 100
    rel_position: tuple = (0.2, 0.0)  # lidar in the (virtual) body frame during training (options)
    min_range: float = 0.2
    max_range: float = 10.0
    focus_radius: float = 2.0         # hardware default (run_sims.py uses 4)
    focus_fov: float = math.inf
    band: float = 0.35                # m: points within this height of the drone are obstacles in the plane
    self_range: float = 0.3           # m: sensor-frame returns closer than this are the drone itself


def quat_matrix(q: tuple | np.ndarray) -> np.ndarray:
    """Rotation matrix of a quaternion (x, y, z, w)."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_matrix(deg: float) -> np.ndarray:
    """Rotation about z by `deg` degrees."""
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def cloud_to_world(points: np.ndarray, position: np.ndarray, quat: tuple, sensor_offset: np.ndarray,
                   self_range: float, sensor_rotation: np.ndarray | None = None) -> np.ndarray:
    """[N, 3] sensor-frame points -> world: p_world = R_body (R_sensor p + offset) + position, dropping
    non-finite points and the drone's own returns. R_sensor is the sensor's rotation in base_link
    (Pegasus' RTX lidar: yaw 90 deg, `yaw_matrix(90)`; see ocr_teleop.py --sensor-yaw-deg).
    """
    pts = np.asarray(points, float)
    keep = np.isfinite(pts).all(1) & (np.linalg.norm(pts, axis=1) >= self_range)
    pts = pts[keep]
    if sensor_rotation is not None:
        pts = pts @ np.asarray(sensor_rotation, float).T
    return (pts + np.asarray(sensor_offset, float)) @ quat_matrix(quat).T + np.asarray(position, float)


def planar_scan(points_world: np.ndarray, position: np.ndarray, heading: float, p: ScanParams) -> np.ndarray:
    """OCR's input scan [num_rays] at `position` facing `heading`: the world points within `band` of
    the drone's height, as seen from the lidar at `rel_position` in the heading frame, min range per
    ray (rays at linspace(-pi, pi, num_rays, endpoint=False), nearest-angle binning as upstream's
    nearest interpolation), then upstream's preprocessing: clip to [min_range, max_range] (empty
    rays = max_range), rays outside focus_fov and beyond min + focus_radius set to max_range.
    """
    pts = np.asarray(points_world, float)
    pts = pts[np.abs(pts[:, 2] - position[2]) <= p.band]
    c, s = math.cos(heading), math.sin(heading)
    lidar = np.asarray(position[:2], float) + np.array([c * p.rel_position[0] - s * p.rel_position[1],
                                                        s * p.rel_position[0] + c * p.rel_position[1]])
    ranges = np.full(p.num_rays, np.inf)
    if len(pts):
        d = pts[:, :2] - lidar
        r = np.hypot(d[:, 0], d[:, 1])
        angle = (np.arctan2(d[:, 1], d[:, 0]) - heading + math.pi) % (2 * math.pi)  # [0, 2pi) from -pi
        index = np.rint(angle / (2 * math.pi / p.num_rays)).astype(int) % p.num_rays
        np.minimum.at(ranges, index, r)
    scan = np.clip(ranges, p.min_range, p.max_range)
    thetas = np.linspace(-math.pi, math.pi, p.num_rays, endpoint=False)
    scan[np.abs(thetas) > p.focus_fov] = p.max_range
    scan[scan > scan.min() + p.focus_radius] = p.max_range
    return scan


# ----------------------------------------------------------------------------------------------
# The safety QP, exactly
# ----------------------------------------------------------------------------------------------

def _box_qp(h: np.ndarray, g: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """argmin 0.5 u^T h u + g^T u over the box lo <= u <= hi, h [2, 2] positive definite."""
    u = np.linalg.solve(h, -g)
    if np.all(u >= lo) and np.all(u <= hi):
        return u
    best, best_f = None, math.inf
    for i in range(2):  # edges: u_i fixed at a bound, the other coordinate minimised and clipped
        j = 1 - i
        for bound in (lo[i], hi[i]):
            uj = float(np.clip(-(g[j] + h[j, i] * bound) / h[j, j], lo[j], hi[j]))
            cand = np.empty(2)
            cand[i], cand[j] = bound, uj
            f = 0.5 * cand @ h @ cand + g @ cand
            if f < best_f:
                best, best_f = cand, f
    return best


def solve_filter_qp(nominal: np.ndarray, a: np.ndarray, b: float, lo: np.ndarray, hi: np.ndarray,
                    slack_coeff: float) -> tuple[np.ndarray, float]:
    """Upstream's QP  min ||u - n||^2 + k s^2  s.t.  a.u >= b - s, s >= 0, lo <= u <= hi  in closed form.

    With s eliminated the objective is f(u) = ||u - n||^2 + k max(0, b - a.u)^2, convex and C1.
    If clip(n) satisfies a.u >= b it is optimal. Otherwise the optimum lies where a.u <= b, on which
    f is the strictly convex q(u) = ||u - n||^2 + k (b - a.u)^2: take q's minimiser over the box; if
    it crosses to a.u > b, the optimum is on the line a.u = b, where f = ||u - n||^2: the nearest
    point to n on the line's segment inside the box.

    Returns:
        (u [2], slack).
    """
    n, a = np.asarray(nominal, float), np.asarray(a, float)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    u = np.clip(n, lo, hi)
    if a @ u >= b:
        return u, 0.0
    h = 2.0 * (np.eye(2) + slack_coeff * np.outer(a, a))
    g = -2.0 * (n + slack_coeff * b * a)
    u = _box_qp(h, g, lo, hi)
    if a @ u > b:  # optimum on a.u = b: project n onto the line, restricted to the box
        aa = a @ a
        p0 = n + (b - a @ n) * a / aa
        d = np.array([-a[1], a[0]]) / math.sqrt(aa)
        t_lo, t_hi = -math.inf, math.inf
        for k in range(2):
            if abs(d[k]) > 1e-12:
                t1, t2 = (lo[k] - p0[k]) / d[k], (hi[k] - p0[k]) / d[k]
                t_lo, t_hi = max(t_lo, min(t1, t2)), min(t_hi, max(t1, t2))
        u = p0 + float(np.clip(0.0, t_lo, t_hi)) * d
    return u, max(0.0, float(b - a @ u))


# ----------------------------------------------------------------------------------------------
# Value network and filter
# ----------------------------------------------------------------------------------------------

def load_options(options_path: str) -> dict:
    """Upstream's options.pickle (a dict of settings and normalisation tensors), unpickled allowing only
    the globals a pickled dict of tensors needs; the nested tensor bytes go through
    torch.load(weights_only=True) rather than torch.storage._load_from_bytes's unrestricted load.
    """
    import io
    import pickle
    from collections import OrderedDict

    import torch
    from torch._utils import _rebuild_tensor_v2

    allowed = {("torch._utils", "_rebuild_tensor_v2"): _rebuild_tensor_v2,
               ("collections", "OrderedDict"): OrderedDict,
               ("torch.storage", "_load_from_bytes"):
                   lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)}

    class Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"{options_path}: {module}.{name} not allowed")
            return allowed[(module, name)]

    with open(options_path, "rb") as f:
        return Restricted(f).load()


def load_value_network(checkpoint: str, options_path: str, device: str | None = None):
    """Upstream's LiDARValueNN as hardware/filter.py loads it. Returns (model, options, device)."""
    import torch

    import_upstream()
    from utils.value_network.models import LiDARValueNN

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    options = load_options(options_path)

    def to_dev(x):
        return x.to(dev) if isinstance(x, torch.Tensor) else x

    model = LiDARValueNN(to_dev(options["input_means"]), to_dev(options["input_stds"]),
                         to_dev(options["output_mean"]), to_dev(options["output_std"]),
                         input_dim=5 + options["num_rays"])
    model.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True))
    model = model.to(dev).eval()
    for param in model.parameters():
        param.requires_grad = False
    return model, options, dev


class StubValue:
    """Plumbing stand-in for the OCR network (no checkpoint needed): V = (min distance from (x, y)
    to the scan's hits - radius) / speed, a time-to-reach over a wall of the nearest hit; dV/dth = 0.
    Same call signature as LiDARValueNN.forward. NOT a baseline: only to test the flight loop.
    """

    def __init__(self, num_rays: int, rel_position: tuple, radius: float = 0.35, speed: float = 2.0) -> None:
        import torch

        self.thetas = torch.linspace(-math.pi, math.pi, num_rays + 1)[:-1].double()
        self.rel = torch.tensor(rel_position, dtype=torch.float64)
        self.radius, self.speed = radius, speed

    def forward(self, inputs):
        import torch

        x = inputs.double()
        state, lidar = x[:, :3], x[:, 5:]
        hits = torch.stack([self.rel[0] + lidar * torch.cos(self.thetas), self.rel[1] + lidar * torch.sin(self.thetas)], -1)
        dist = torch.linalg.norm(hits - state[:, None, :2], dim=-1)
        soft = -0.05 * torch.logsumexp(-dist / 0.05, dim=-1)  # smooth min
        return ((soft - self.radius) / self.speed + 0.0 * state[:, 2]).to(inputs.dtype)

    __call__ = forward


@dataclass
class FilterResult:
    value: float
    grad: np.ndarray       # [3] dV/d(x, y, th) in the heading frame
    control: np.ndarray    # [2] v, w
    intervening: bool
    slack: float


class OCRFilter:
    """Upstream's SafetyFilter (utils/safety_filter.py) with the exact QP. The scan is built in the
    current (virtual) pose every step, so the network is queried at the ego origin (x, y, th) = 0
    and the QP is posed in the heading frame (th = 0).
    """

    def __init__(self, model, device, control_min, control_max, threshold: float = 0.35,
                 calibration_adjustment: float = -0.5, slack_coeff: float = 1e3) -> None:
        self.model, self.device = model, device
        self.control_min, self.control_max = np.asarray(control_min, float), np.asarray(control_max, float)
        self.threshold, self.adjustment, self.slack_coeff = threshold, calibration_adjustment, slack_coeff

    def value_and_gradient(self, lidar: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray]:
        import torch

        inputs = torch.as_tensor(np.concatenate((np.zeros(3), dst, lidar))[None], dtype=torch.float32,
                                 device=self.device)
        states = inputs[:, :3].detach().clone().requires_grad_(True)
        with torch.enable_grad():
            values = self.model.forward(torch.cat([states, inputs[:, 3:]], dim=1)) + self.adjustment
            grad = torch.autograd.grad(values.sum(), states)[0][0]
        return float(values.item()), grad.detach().cpu().numpy().astype(float)

    def filter(self, lidar: np.ndarray, dst: np.ndarray, nom_v: float, nom_w: float) -> FilterResult:
        value, grad = self.value_and_gradient(lidar, dst)
        nominal = np.array([nom_v, nom_w], float)
        if value > self.threshold:
            return FilterResult(value, grad, nominal, False, 0.0)
        dvdx, dvdy, dvdth = grad
        a = np.array([dvdx, dvdth])  # th = 0: [dvdx cos th + dvdy sin th, dvdth]
        b = float(dst[0] * math.hypot(dvdx, dvdy) + dst[1] * abs(dvdth))
        u, slack = solve_filter_qp(nominal, a, b, self.control_min, self.control_max, self.slack_coeff)
        return FilterResult(value, grad, u, True, slack)


# ----------------------------------------------------------------------------------------------
# Holonomic adapter and the disturbance estimator's model
# ----------------------------------------------------------------------------------------------

@dataclass
class AdapterParams:
    snap_speed: float = 0.1   # m/s: below this commanded speed phi snaps to the pilot's direction
    heading_gain: float = 20.0  # 1/s: nominal w = gain * heading error (1/dt: one step), clipped
    still_speed: float = 1e-3  # m/s: pilot speeds below this are "no command"


class VirtualUnicycle:
    """OCR's heading th on a holonomic drone: phi, the direction the filtered command moves in."""

    def __init__(self, phi: float, w_min: float, w_max: float, p: AdapterParams) -> None:
        self.phi, self.w_min, self.w_max, self.p = float(phi), w_min, w_max, p
        self.v_last = 0.0

    def nominal(self, desired_xy: np.ndarray) -> tuple[float, float, bool]:
        """(nominal v, nominal w, snapped) for the pilot's world velocity; may snap phi first."""
        speed = float(np.hypot(*desired_xy))
        if speed < self.p.still_speed:
            return 0.0, 0.0, False
        psi = math.atan2(desired_xy[1], desired_xy[0])
        snapped = self.v_last < self.p.snap_speed and abs(wrap_angle(psi - self.phi)) > 1e-9
        if snapped:
            self.phi = psi
        err = wrap_angle(psi - self.phi)
        w = float(np.clip(self.p.heading_gain * err, self.w_min, self.w_max))
        return speed * max(0.0, math.cos(err)), w, snapped

    def advance(self, v: float, w: float, dt: float) -> np.ndarray:
        """Turn phi by w dt; the world xy velocity v along the new phi."""
        self.phi = wrap_angle(self.phi + w * dt)
        self.v_last = float(v)
        return float(v) * np.array([math.cos(self.phi), math.sin(self.phi)])


def world_velocity_dynamics():
    """Upstream Dynamics over [x, y, phi] with control [vx, vy, dphi/dt]: the model the
    DisturbanceEstimator propagates commands with. phi is ours (virtual), stored unwrapped (not
    periodic: a snap can be exactly pi, where wrapping is ambiguous) and its rate includes the
    snaps, so the heading disturbance is 0 and the xy disturbance is the drone's tracking error.
    """
    import_upstream()
    from utils.dynamics import Dynamics

    class WorldVelocity(Dynamics):
        def __init__(self) -> None:
            super().__init__(periodic_dims=None, state_min=[None, None, None], state_max=[None, None, None])

        def dynamics(self, states, controls):
            return np.asarray(controls, float).copy()

    return WorldVelocity()


@dataclass
class DisturbanceParams:
    """hardware/configs/default.yaml `disturbance`."""

    prediction_horizon: float = 2.0
    window_horizon: float = 10.0
    coverage: float = 0.8
    std_width: float = 2.0
    max_dxdy: float = 1.0
    max_dth: float = 2.0


class Disturbance:
    """Upstream's DisturbanceEstimator and hardware/filter.py's use of it: max/2 until the
    prediction horizon is filled, then the norm bound capped at the network's input range.
    """

    def __init__(self, initial_state: np.ndarray, dt: float, p: DisturbanceParams) -> None:
        import_upstream()
        from utils.disturbance_estimator import DisturbanceEstimator

        self.max_dst = np.array([p.max_dxdy, p.max_dth])
        self.est = DisturbanceEstimator(np.asarray(initial_state, float), int(round(p.prediction_horizon / dt)),
                                        int(round(p.window_horizon / dt)), p.coverage, p.std_width,
                                        world_velocity_dynamics())

    def store(self, control: np.ndarray, dt: float, state: np.ndarray) -> None:
        self.est.store_observation(np.asarray(control, float), float(dt), np.asarray(state, float))

    def bounds(self) -> np.ndarray:
        if len(self.est.controls) < self.est.prediction_steps:
            return self.max_dst / 2
        norm = np.max(np.abs(self.est.estimate_disturbance_bounds()), axis=0)
        return np.minimum(np.array([np.linalg.norm(norm[:2]), norm[2]]), self.max_dst)


@dataclass
class OCRConfig:
    """Everything that defines an OCR flight; saved with it."""

    threshold: float = 0.35
    calibration_adjustment: float = -0.5
    slack_coeff: float = 1000.0
    v_min: float = 0.0
    v_max: float = 2.0
    w_min: float = -2.0
    w_max: float = 2.0
    scan: ScanParams = field(default_factory=ScanParams)
    adapter: AdapterParams = field(default_factory=AdapterParams)
    disturbance: DisturbanceParams = field(default_factory=DisturbanceParams)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=float)
