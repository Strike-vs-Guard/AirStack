"""OCR-depth: OCR (observation-conditioned reachability) on PixelHJ's limited-field-of-view depth
camera, faithful to upstream's formulation.

Model. The robot is a single integrator, p' = v + d, |v| <= V_MAX (PixelHJ's speed limit), |d_xy| <=
dbar_xy, |d_z| <= dbar_z: upstream's "constant velocity" model, the velocity-tracking error of the real
drone carried in the disturbance d, whose bound dbar is estimated online (upstream's
DisturbanceEstimator, `Disturbance3D`). The failure set is the room's obstacles grown by the body
(PixelHJ's 0.1 m sphere). With dbar < V_MAX the avoid value is exactly the clearance,
V(p) = SDF(p) - agent radius, for every dbar (moving along grad SDF keeps the clearance from
falling); the labels are this exact value and its gradient, computed from PixelHJ's room (`TorchRoom`).

Network. Upstream's DepthImageValueNN (ResNet encoder of the depth image + SIREN head, 512 x 3)
with state inputs [dx, dy, dz, roll, pitch, dbar_xy, dbar_z]: the query position relative to the
body when the image was taken, in the body's yaw frame (upstream: relative to the sensor pose, in
its heading frame), the body's roll and pitch (the camera tilts with the body), and the disturbance
bounds (upstream's inputs; the labels here do not depend on them). The image is PixelHJ's camera
model rendered from the true room at the body's pose (`scene.DepthCamera`): no map, one image.

Filter. Upstream's least-restrictive QP (utils/safety_filter.py) on the velocity:
    min |v - v_nom|^2 + k s^2  s.t.  grad V . v >= dbar_xy |grad_xy V| + dbar_z |d_z V| - s,  |v| <= V_MAX
applied only when V - calibration <= threshold. Upstream's calibration: the conformal bound on the
network's over-prediction near the sensor (calibrate_ocrd.py).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "retrain")]
from ocr3d_model import upstream_network_class  # noqa: E402

TRAIN = [677, 149, 156, 825, 206, 179, 746, 780, 882, 47, 12, 139, 154, 398, 638, 981, 23]
"""OCR v3D's 17 training rooms."""
CALIBRATION = [566, 514, 1001, 1002, 1003]
"""Held-out rooms for validation and calibration: neither training rooms nor the test rooms."""
TEST = [182, 39, 55]
STATE_DIM = 7
V_MAX = 5.0
"""m/s: PixelHJ's speed limit (governed speed_max)."""
DBAR_MAX = (1.0, 1.0)
"""(xy, z) m/s: the disturbance bounds' range (upstream hardware's max_dxdy is 1.0)."""


@dataclass
class PoseParams:
    """Training poses (OCR v3D's): free with `clearance`, z mostly in [z_low, z_high], tilt up to tilt_max_deg."""

    clearance: float = 0.15
    z_low: float = 0.5
    z_high: float = 3.5
    z_low_share: float = 0.7
    tilt_max_deg: float = 30.0


@dataclass
class QueryParams:
    """Query positions relative to the body, in its yaw frame: uniform in a box (upstream samples the
    relative state uniformly in a box, rel_radius), plus `near_share` within `near_radius` (the
    filter queries at the body; upstream calibrates there, rel_radius 0.1)."""

    half_xy: float = 3.0
    half_z: float = 1.5
    near_share: float = 0.2
    near_radius: float = 0.3


def rotz(v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Rotate [..., 3] about z by a [...]."""
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def sample_poses(room, n: int, p: PoseParams, gen: torch.Generator) -> "tuple[torch.Tensor, ...]":
    """n free body poses in a TorchRoom: position [n, 3], yaw, pitch, roll [n]."""
    dev = room.device
    out = torch.zeros(n, 3, device=dev)
    todo = torch.ones(n, dtype=torch.bool, device=dev)
    hw = room.half_width - p.clearance
    for _ in range(200):
        k = int(todo.sum())
        if k == 0:
            break
        r = torch.rand(k, 4, generator=gen, device=dev)
        xy = (r[:, :2] * 2 - 1) * hw
        low = r[:, 3] < p.z_low_share
        z = torch.where(low, p.z_low + r[:, 2] * (p.z_high - p.z_low), p.clearance + r[:, 2] * (room.height - 2 * p.clearance))
        cand = torch.cat([xy, z[:, None]], -1)
        ok = room.distance(cand) >= p.clearance
        rows = torch.nonzero(todo)[:, 0]
        out[rows[ok]] = cand[ok]
        todo[rows[ok]] = False
    r = torch.rand(n, 3, generator=gen, device=dev)
    yaw = (r[:, 0] * 2 - 1) * math.pi
    mag = math.radians(p.tilt_max_deg) * torch.sqrt(r[:, 1])
    ang = r[:, 2] * 2 * math.pi
    return out, yaw, mag * torch.cos(ang), mag * torch.sin(ang)


def sample_offsets(n: int, m: int, q: QueryParams, gen: torch.Generator, device) -> torch.Tensor:
    """[n, m, 3] query offsets in the yaw frame."""
    r = torch.rand(n, m, 3, generator=gen, device=device) * 2 - 1
    box = r * torch.tensor([q.half_xy, q.half_xy, q.half_z], device=device)
    d = torch.randn(n, m, 3, generator=gen, device=device)
    d = d / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    rad = q.near_radius * torch.rand(n, m, 1, generator=gen, device=device) ** (1 / 3)
    near = torch.rand(n, m, 1, generator=gen, device=device) < q.near_share
    return torch.where(near, d * rad, box)


def labels(room, position: torch.Tensor, yaw: torch.Tensor, offsets: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
    """Exact value V = clearance and its gradient in the yaw frame at offsets [n, m, 3] from bodies
    at position [n, 3] with yaw [n]: ([n, m], [n, m, 3])."""
    off = offsets.detach().clone().requires_grad_(True)
    world = position[:, None] + rotz(off, yaw[:, None])
    v = room.clearance(world)
    (g,) = torch.autograd.grad(v.sum(), off)
    return v.detach(), g


def state_inputs(offsets: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor, dbar: torch.Tensor) -> torch.Tensor:
    """[n, m, 7] network states from offsets [n, m, 3], pitch, roll [n], dbar [n, 2]."""
    n, m, _ = offsets.shape
    rest = torch.cat([roll[:, None], pitch[:, None], dbar], -1)[:, None].expand(n, m, 4)
    return torch.cat([offsets, rest], -1)


class OCRDepth(nn.Module):
    """Upstream's DepthImageValueNN (state_dim 7) with input and output normalization (buffers).

    head "siren" is upstream's; latent_squash "tanh" bounds the image latent to the SIREN head's input
    range (OCR v3D found an unbounded latent let the SIREN head collapse to a constant)."""

    def __init__(self, latent: int, norms: dict, head: str = "siren", latent_squash: str = "none") -> None:
        super().__init__()
        self.net = upstream_network_class()(latent, STATE_DIM)
        self.head_kind, self.latent_squash = head, latent_squash
        if head == "relu":
            self.net.mlp = nn.Sequential(nn.Linear(latent + STATE_DIM, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                         nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        for k, v in norms.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        lat = self.net.encoder(((images.float() - self.img_mean) / self.img_std).unsqueeze(1))
        return torch.tanh(lat) if self.latent_squash == "tanh" else lat

    def head(self, latents: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """latents [K, L], states [K, 7] -> [K]."""
        x = torch.cat([latents, (states - self.state_mean) / self.state_std], -1)
        return self.net.mlp(x).squeeze(-1) * self.out_std + self.out_mean

    def forward(self, images: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """images [N, H, W], states [N, M, 7] -> values [N, M] (upstream's interface)."""
        n, m, _ = states.shape
        lat = self.encode(images)
        return self.head(lat[:, None].expand(n, m, -1).reshape(n * m, -1), states.reshape(n * m, -1)).view(n, m)


NORM_KEYS = ("img_mean", "img_std", "state_mean", "state_std", "out_mean", "out_std")


def load_checkpoint(path: str, device: torch.device) -> "tuple[OCRDepth, dict]":
    c = torch.load(path, map_location=device, weights_only=False)  # our own checkpoint
    norms = {k: c["model"][k].cpu() for k in NORM_KEYS}
    meta = c["meta"]
    model = OCRDepth(int(meta["latent"]), norms, meta.get("head", "siren"), meta.get("latent_squash", "none")).to(device)
    model.load_state_dict(c["model"])
    model.eval()
    return model, meta


def pixelhj_setup(pixelhj: str, config: str = "success_rate"):
    """(config, camera) from PixelHJ (adds it to sys.path)."""
    if pixelhj not in sys.path:
        sys.path.insert(0, pixelhj)
    from utils.config import load_config
    from utils.experiment_config import ExperimentConfig
    from utils.hj_reachability_utils.camera import camera_from_config

    cfg = load_config(ExperimentConfig, config, [])
    return cfg, camera_from_config(cfg.camera)


def torch_rooms(cfg, seeds: "list[int]", device) -> list:
    from scene import TorchRoom
    from utils.governed.room import flown_rooms, sample_room

    return [TorchRoom(sample_room(*flown_rooms(cfg), s), device) for s in seeds]


def default_pixelhj() -> str:
    return os.environ.get("PIXELHJ", os.path.expanduser("~/Development/PixelHJ"))
