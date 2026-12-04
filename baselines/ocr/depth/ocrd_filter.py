"""OCR-depth, filter: upstream's least-restrictive QP on the velocity, with the value network on the
depth image and upstream's online disturbance estimator (see ocrd.py for the formulation).

No ROS, no PixelHJ imports: the route runner (camera_routes.py) feeds it the drone's measured pose,
the depth image and the pilot's desired velocity, and turns its velocity into the governed reference's
acceleration.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import asdict, dataclass

import numpy as np
import torch

import ocrd as O
from scene import network_image, tilt_of


def upstream_modules(*names: str) -> list:
    """Import upstream OCR modules (package `utils`, as PixelHJ's) with any loaded `utils` set aside."""
    root = os.environ.get("OCR_UPSTREAM") or str(O.HERE.parent / "observation-conditioned-reachability")
    ours = lambda k: k == "utils" or k.startswith("utils.")  # noqa: E731
    saved = {k: v for k, v in sys.modules.items() if ours(k)}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, root)
    try:
        import importlib

        return [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(root)
        for k in [k for k in sys.modules if ours(k)]:
            del sys.modules[k]
        sys.modules.update(saved)


@dataclass
class DisturbanceParams:
    """Upstream hardware/configs/default.yaml `disturbance`, with z in place of heading."""

    prediction_horizon: float = 2.0
    window_horizon: float = 10.0
    coverage: float = 0.8
    std_width: float = 2.0
    max_dxy: float = O.DBAR_MAX[0]
    max_dz: float = O.DBAR_MAX[1]


class Disturbance3D:
    """Upstream's DisturbanceEstimator on p' = v (state [x, y, z], control [vx, vy, vz]) and
    hardware/filter.py's use of it: max/2 until the prediction horizon is filled, then the bound
    (norm over xy, |z|) capped at the network's input range."""

    def __init__(self, initial_position: np.ndarray, dt: float, p: DisturbanceParams) -> None:
        dyn_mod, est_mod = upstream_modules("utils.dynamics", "utils.disturbance_estimator")

        class Velocity(dyn_mod.Dynamics):
            def __init__(self) -> None:
                super().__init__(periodic_dims=None, state_min=[None] * 3, state_max=[None] * 3)

            def dynamics(self, states, controls):
                return np.asarray(controls, float).copy()

        self.max = np.array([p.max_dxy, p.max_dz])
        self.est = est_mod.DisturbanceEstimator(np.asarray(initial_position, float), int(round(p.prediction_horizon / dt)),
                                                int(round(p.window_horizon / dt)), p.coverage, p.std_width, Velocity())

    def store(self, control: np.ndarray, dt: float, position: np.ndarray) -> None:
        self.est.store_observation(np.asarray(control, float), float(dt), np.asarray(position, float))

    def bounds(self) -> np.ndarray:
        if len(self.est.controls) < self.est.prediction_steps:
            return self.max / 2
        b = np.max(np.abs(self.est.estimate_disturbance_bounds()), axis=0)
        return np.minimum(np.array([np.linalg.norm(b[:2]), b[2]]), self.max)


def solve_ball_qp(nominal: np.ndarray, a: np.ndarray, b: float, slack_coeff: float, v_max: float) -> "tuple[np.ndarray, float]":
    """argmin |v - n|^2 + k s^2  s.t.  a.v >= b - s, s >= 0, |v| <= v_max  (upstream's QP with the
    speed ball in place of its control box), exactly.

    Eliminating s, f(v) = |v - n|^2 + k max(0, b - a.v)^2 is convex and invariant under rotations
    fixing n and a, so the optimum lies in their plane. In the plane's basis (e1 along a), f separates:
    (x - n1)^2 + k max(0, b - |a| x)^2 + (y - n2)^2. Its free minimum is taken if inside the ball;
    otherwise the optimum is on the circle |v| = v_max, found by a dense search refined by golden section.

    Returns:
        (v [3], slack).
    """
    n, a = np.asarray(nominal, float), np.asarray(a, float)
    na = float(np.linalg.norm(a))
    if na < 1e-12:  # no gradient: the constraint reads 0 >= b - s
        v = n if np.linalg.norm(n) <= v_max else n * v_max / np.linalg.norm(n)
        return v, max(0.0, b)
    e1 = a / na
    rest = n - (n @ e1) * e1
    nr = float(np.linalg.norm(rest))
    if nr > 1e-12:
        e2 = rest / nr
    else:  # n along a: any orthogonal direction
        e2 = np.cross(e1, [1.0, 0.0, 0.0] if abs(e1[0]) < 0.9 else [0.0, 1.0, 0.0])
        e2 /= np.linalg.norm(e2)
    n1, n2 = float(n @ e1), float(n @ e2)

    def f(x, y):
        return (x - n1) ** 2 + slack_coeff * np.maximum(0.0, b - na * x) ** 2 + (y - n2) ** 2

    x = n1 if na * n1 >= b else (n1 + slack_coeff * na * b) / (1 + slack_coeff * na * na)
    y = n2
    if x * x + y * y > v_max * v_max:
        th = np.linspace(-math.pi, math.pi, 1441)
        k = int(np.argmin(f(v_max * np.cos(th), v_max * np.sin(th))))
        lo, hi = th[k] - 2 * math.pi / 1440, th[k] + 2 * math.pi / 1440
        g = (math.sqrt(5) - 1) / 2
        for _ in range(60):
            m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
            if f(v_max * math.cos(m1), v_max * math.sin(m1)) < f(v_max * math.cos(m2), v_max * math.sin(m2)):
                hi = m2
            else:
                lo = m1
        t = (lo + hi) / 2
        x, y = v_max * math.cos(t), v_max * math.sin(t)
    v = x * e1 + y * e2
    return v, max(0.0, float(b - na * x))


@dataclass
class FilterConfig:
    """Upstream hardware/configs/default.yaml `filter` (threshold, slack) and the calibration."""

    threshold: float = 0.35
    calibration_adjustment: float = 0.0
    slack_coeff: float = 1000.0
    v_max: float = O.V_MAX


class DepthOCR:
    """The value network on one depth image and upstream's QP on the velocity."""

    def __init__(self, checkpoint: str, config: FilterConfig, device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.meta = O.load_checkpoint(checkpoint, self.device)
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.config = config
        self.far = float(self.meta["camera"]["far"])

    def value(self, depth: np.ndarray, position: np.ndarray, rotation: np.ndarray, dbar: np.ndarray) -> "tuple[float, np.ndarray]":
        """The network's value at the body (offset 0: the image is taken this step) plus the
        calibration adjustment, and its gradient in the world frame [3]."""
        yaw, pitch, roll = tilt_of(rotation)
        img = network_image(torch.as_tensor(depth, dtype=torch.float32, device=self.device), self.far)[None]
        st = torch.tensor([[0.0, 0.0, 0.0, roll, pitch, float(dbar[0]), float(dbar[1])]], device=self.device,
                          requires_grad=True)
        with torch.enable_grad():
            lat = self.model.encode(img)
            v = self.model.head(lat, st)
            (g,) = torch.autograd.grad(v.sum(), st)
        g = g[0, :3].double().cpu().numpy()
        c, s = math.cos(yaw), math.sin(yaw)
        g_world = np.array([c * g[0] - s * g[1], s * g[0] + c * g[1], g[2]])
        return float(v.item()) + self.config.calibration_adjustment, g_world

    def filter(self, depth: np.ndarray, position: np.ndarray, rotation: np.ndarray, v_nom: np.ndarray, dbar: np.ndarray) -> dict:
        """Upstream's SafetyFilter.filter on the velocity: the nominal above the threshold, else the QP
        with the disturbance margin dbar_xy |grad_xy V| + dbar_z |d_z V|."""
        c = self.config
        value, g = self.value(depth, position, rotation, dbar)
        v_nom = np.asarray(v_nom, float)
        margin = float(dbar[0] * np.linalg.norm(g[:2]) + dbar[1] * abs(g[2]))
        out = {"value": value, "grad": g.tolist(), "margin": margin, "vdot_nominal": float(g @ v_nom) - margin}
        if value > c.threshold:
            return {**out, "v": v_nom, "intervening": False, "slack": 0.0}
        v, slack = solve_ball_qp(v_nom, g, margin, c.slack_coeff, c.v_max)
        return {**out, "v": v, "intervening": True, "slack": slack}

    def describe(self) -> dict:
        return {"filter": asdict(self.config), "train": {k: self.meta[k] for k in ("latent", "head", "latent_squash", "train_rooms", "val_rooms")}}


class ExactDepthOCR(DepthOCR):
    """The same rule on the exact value (the room's clearance at the body and its gradient), no image:
    a check of the rule, the threshold and the runner, not a method (`--value exact`)."""

    def __init__(self, room, config: FilterConfig) -> None:  # room: scene.TorchRoom
        self.room, self.config, self.device, self.meta = room, config, room.device, {}

    def value(self, depth, position, rotation, dbar):
        p = torch.tensor(np.asarray(position, float)[None], dtype=torch.float32, device=self.device, requires_grad=True)
        with torch.enable_grad():
            v = self.room.clearance(p)
            (g,) = torch.autograd.grad(v.sum(), p)
        return float(v.item()) + self.config.calibration_adjustment, g[0].double().cpu().numpy()

    def describe(self) -> dict:
        return {"filter": asdict(self.config), "value": "exact clearance"}
