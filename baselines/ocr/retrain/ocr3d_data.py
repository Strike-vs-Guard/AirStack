"""OCR v3D data: lidar range images rendered in PixelHJ's rooms, and labels from PixelHJ's 3D solves.

Labels. PixelHJ's fully observed reference value V(p, u, zeta) on its grid (41^3 positions x 11^3
velocities x 3 zeta, `reference.npz`, the solve the flights compare against) and the gradient of
its multilinear interpolant. The governed dynamics, tube and failure set are PixelHJ's.

Scans. The drone carries an Ouster OS0 (Isaac's OS0_REV7_128ch10hz512res: 128 beams evenly
spaced over +-44.5 deg, 512 azimuth steps) at the body origin; on the sim's Iris the airframe blocks
every beam below -20 deg in the body frame (`occluded_below_deg`, measured from the sim's clouds:
those returns fall inside the near range and are dropped). A scan is rendered by
sphere-tracing the sensor's unblocked beams (every `beam_stride`-th beam and azimuth step) in the room's
distance field (build_fields.py) from a drone pose with yaw and a random tilt, dropping returns
nearer than `near_range`. The image is what the flight builds from the cloud (`level_image`): the
returns rotated into the level frame of the drone's yaw, binned to `rows` x `cols` cells over
elevation [-elev_max, elev_max] and azimuth [-pi, pi), the nearest range per cell, empty cells at
`max_range`. Tilt leaves cells near the top or bottom edge empty, as it does in flight.

Samples. Per drone pose, queries [p, u, zeta]: `at_ego_share` at the drone's own position (what
the filter evaluates), the rest uniform in a ball of `query_radius` around it, inside the room
and within the image's range in their direction (observable); u uniform in the ball
|u| <= speed_max, zeta uniform on [0, tube_max]. Network state inputs are relative to the drone
and rotated into its yaw frame: [px, py, pz, ux, uy, uz, zeta].
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class ScanParams:
    beams: int = 128
    elev_top_deg: float = 44.5
    elev_bottom_deg: float = -44.5
    azimuth_steps: int = 512
    beam_stride: int = 2
    occluded_below_deg: float = -20.0  # body-frame beams below this hit the airframe (inside the near range):
    #                                    the sim's OS0 on the Iris returns nothing below -20.0 deg (profile: -44.5)
    near_range: float = 0.3
    max_range: float = 12.0
    rows: int = 32
    cols: int = 128
    elev_max_deg: float = 45.0
    trace_steps: int = 96
    hit_eps: float = 0.02


@dataclass
class PoseParams:
    clearance: float = 0.15
    z_low: float = 0.5
    z_high: float = 3.5
    z_low_share: float = 0.7
    tilt_max_deg: float = 30.0


@dataclass
class QueryParams:
    query_radius: float = 3.0
    at_ego_share: float = 0.3


def rotz(v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Rotate [..., 3] (or [..., 2]) about z by a [...]."""
    c, s = torch.cos(a), torch.sin(a)
    x, y = c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]
    return torch.stack([x, y, *([v[..., 2]] if v.shape[-1] == 3 else [])], -1)


def tilt_matrix(roll: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
    """[N, 3, 3] R_y(pitch) R_x(roll)."""
    cr, sr, cp, sp = torch.cos(roll), torch.sin(roll), torch.cos(pitch), torch.sin(pitch)
    o, z = torch.ones_like(roll), torch.zeros_like(roll)
    rx = torch.stack([o, z, z, z, cr, -sr, z, sr, cr], -1).reshape(-1, 3, 3)
    ry = torch.stack([cp, z, sp, z, o, z, -sp, z, cp], -1).reshape(-1, 3, 3)
    return ry @ rx


def level_image(rel: torch.Tensor, valid: torch.Tensor, yaw: torch.Tensor, p: ScanParams) -> torch.Tensor:
    """The flight's range image from returns rel [N, R, 3] (world frame, from the sensor), valid
    [N, R]: rotated by -yaw, binned by elevation and azimuth, nearest range per cell, empty = max."""
    n = rel.shape[0]
    lv = rotz(rel, -yaw[:, None])
    r = torch.linalg.norm(lv, dim=-1)
    az = torch.atan2(lv[..., 1], lv[..., 0])
    el = torch.asin(torch.clamp(lv[..., 2] / r.clamp(min=1e-6), -1, 1))
    emax = math.radians(p.elev_max_deg)
    col = torch.clamp(((az + math.pi) / (2 * math.pi) * p.cols).long(), 0, p.cols - 1)
    row = ((emax - el) / (2 * emax) * p.rows).floor().long()  # row 0 = top
    ok = valid & (row >= 0) & (row < p.rows) & (r <= p.max_range)
    flat = torch.where(ok, row.clamp(0, p.rows - 1) * p.cols + col, torch.full_like(col, p.rows * p.cols))
    img = torch.full((n, p.rows * p.cols + 1), p.max_range, device=rel.device)
    img.scatter_reduce_(1, flat, torch.where(ok, r, torch.full_like(r, p.max_range)), reduce="amin")
    return img[:, :-1].reshape(n, p.rows, p.cols)


class Room:
    """One room on the device: its reference value and distance field."""

    def __init__(self, folder: Path, device: torch.device, value: bool = True) -> None:
        self.name = folder.name
        ref = np.load(folder / "reference.npz") if value else None
        if ref is not None:
            self.axes = [ref[f"axis_{k}"].astype(np.float64) for k in range(7)]
            self.value = torch.as_tensor(ref["value"], device=device)  # float16 [41,41,41,11,11,11,3]
        f = np.load(folder / "field.npz")
        self.field = torch.as_tensor(f["dist"].astype(np.float32), device=device)[None, None]  # [1,1,X,Y,Z]
        self.origin = torch.as_tensor(f["origin"], device=device, dtype=torch.float32)
        self.res = float(f["res"])
        self.device = device

    def dist(self, pts: torch.Tensor) -> torch.Tensor:
        """Trilinear field at pts [..., 3]; beyond the box: border value."""
        shape = pts.shape[:-1]
        n = torch.tensor(self.field.shape[2:], device=self.device, dtype=torch.float32)
        norm = 2 * (pts.reshape(-1, 3) - self.origin) / self.res / (n - 1) - 1
        grid = norm[:, [2, 1, 0]].reshape(1, -1, 1, 1, 3)  # grid_sample: (W=z, H=y, D=x)
        out = F.grid_sample(self.field, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out.reshape(shape)


class Renderer:
    def __init__(self, p: ScanParams, device: torch.device) -> None:
        self.p = p
        el = torch.linspace(math.radians(p.elev_top_deg), math.radians(p.elev_bottom_deg), p.beams, device=device)
        az = torch.arange(p.azimuth_steps, device=device) * (2 * math.pi / p.azimuth_steps) - math.pi
        el, az = el[:: p.beam_stride], az[:: p.beam_stride]
        el = el[el >= math.radians(p.occluded_below_deg) - 1e-3]
        E, A = torch.meshgrid(el, az, indexing="ij")
        self.dirs = torch.stack([torch.cos(E) * torch.cos(A), torch.cos(E) * torch.sin(A), torch.sin(E)], -1).reshape(-1, 3)

    def hits(self, room: Room, pos: torch.Tensor, yaw: torch.Tensor, tilt: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
        """Returns from the sensor at pos [N, 3], yaw [N], tilt [N, 3, 3] (body -> level): the
        offsets [N, R, 3] (world frame) and whether each is a return [N, R] (hit, past near_range)."""
        p = self.p
        d = torch.einsum("nij,rj->nri", tilt, self.dirs)  # body beams -> level
        d = rotz(d, yaw[:, None])  # -> world
        t = torch.zeros(d.shape[:2], device=pos.device)
        for _ in range(p.trace_steps):
            dd = room.dist(pos[:, None] + t[..., None] * d)
            t = torch.clamp(t + torch.clamp(dd, min=0.0), max=p.max_range)
        hit = room.dist(pos[:, None] + t[..., None] * d) <= 4 * p.hit_eps
        return t[..., None] * d, hit & (t >= p.near_range)

    def render(self, room: Room, pos: torch.Tensor, yaw: torch.Tensor, tilt: torch.Tensor) -> torch.Tensor:
        """Range images [N, rows, cols] at pos [N, 3], yaw [N], tilt [N, 3, 3] (body -> level)."""
        rel, valid = self.hits(room, pos, yaw, tilt)
        return level_image(rel, valid, yaw, self.p)


def sample_poses(room: Room, n: int, p: PoseParams, gen: torch.Generator, half_width: float = 4.0,
                 height: float = 8.0) -> "tuple[torch.Tensor, torch.Tensor, torch.Tensor]":
    """n free drone poses: position, yaw, tilt matrix."""
    dev = room.device
    out = torch.zeros(n, 3, device=dev)
    todo = torch.ones(n, dtype=torch.bool, device=dev)
    for _ in range(100):
        k = int(todo.sum())
        if k == 0:
            break
        r = torch.rand(k, 4, generator=gen, device=dev)
        xy = (r[:, :2] * 2 - 1) * (half_width - p.clearance)
        low = r[:, 3] < p.z_low_share
        z = torch.where(low, p.z_low + r[:, 2] * (p.z_high - p.z_low),
                        p.clearance + r[:, 2] * (height - 2 * p.clearance))
        cand = torch.cat([xy, z[:, None]], -1)
        ok = room.dist(cand) >= p.clearance
        rows = torch.nonzero(todo)[:, 0]
        out[rows[ok]] = cand[ok]
        todo[rows[ok]] = False
    r = torch.rand(n, 3, generator=gen, device=dev)
    yaw = (r[:, 0] * 2 - 1) * math.pi
    mag = math.radians(p.tilt_max_deg) * torch.sqrt(r[:, 1])
    ang = r[:, 2] * 2 * math.pi
    tilt = tilt_matrix(mag * torch.sin(ang), mag * torch.cos(ang))
    return out, yaw, tilt


class Labels:
    """PixelHJ's reference values of several rooms, interpolated multilinearly with gradients."""

    def __init__(self, rooms: "list[Room]") -> None:
        dev = rooms[0].device
        self.device = dev
        self.value = torch.stack([r.value for r in rooms])  # [S, 41,41,41,11,11,11,3] float16
        axes = rooms[0].axes
        self.lo = torch.tensor([a[0] for a in axes], device=dev, dtype=torch.float32)
        self.step = torch.tensor([a[1] - a[0] for a in axes], device=dev, dtype=torch.float32)
        self.shape = torch.tensor(self.value.shape[1:], device=dev)
        self.strides = torch.tensor(self.value.stride()[1:], device=dev)
        self.bits = torch.tensor([[(c >> k) & 1 for k in range(7)] for c in range(128)], device=dev)
        self.settings = None

    def __call__(self, room_idx: torch.Tensor, states: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
        idx = (states - self.lo) / self.step
        hi = (self.shape - 1).float()
        idx = torch.minimum(torch.clamp(idx, min=0.0), hi)
        i0 = torch.minimum(idx.floor(), hi - 1).long()
        t = idx - i0
        base = room_idx * self.value.stride(0) + (i0 * self.strides).sum(-1)
        flat = self.value.reshape(-1)
        v = torch.zeros(len(states), device=self.device)
        g = torch.zeros(len(states), 7, device=self.device)
        for c in range(128):
            b = self.bits[c]
            w = torch.where(b.bool(), t, 1 - t)  # [N, 7]
            val = flat[base + (b * self.strides).sum()].float()
            v += torch.prod(w, -1) * val
            sign = b.float() * 2 - 1
            for d in range(7):
                others = torch.prod(torch.cat([w[:, :d], w[:, d + 1:]], -1), -1)
                g[:, d] += others * sign[d] * val
        return v, g / self.step


class Bank:
    """Rendered drone poses and images of the rooms (render_bank.py)."""

    def __init__(self, files: "list[Path]", device: torch.device) -> None:
        imgs, pos, yaw, room = [], [], [], []
        for k, f in enumerate(files):
            d = np.load(f)
            imgs.append(torch.as_tensor(d["images"]))
            pos.append(torch.as_tensor(d["pos"]))
            yaw.append(torch.as_tensor(d["yaw"]))
            room.append(torch.full((len(d["yaw"]),), k))
        self.images = torch.cat(imgs).to(device)  # float16 [N, rows, cols]
        self.pos = torch.cat(pos).float().to(device)
        self.yaw = torch.cat(yaw).float().to(device)
        self.room = torch.cat(room).to(device)
        self.device = device


def queries(bank: Bank, ego: torch.Tensor, m: int, q: QueryParams, settings: dict, scan: ScanParams,
            gen: torch.Generator, half_width: float = 4.0, height: float = 8.0):
    """m queries per bank entry in ego [E]: (ego index, world state [., 7], input state [., 7])."""
    dev = bank.device
    e = ego.repeat_interleave(m)
    n = len(e)
    r = torch.rand(n, 8, generator=gen, device=dev)
    direction = F.normalize(torch.randn(n, 3, generator=gen, device=dev), dim=-1)
    rel = direction * (q.query_radius * r[:, 0:1] ** (1 / 3))
    at_ego = r[:, 1] < q.at_ego_share
    rel[at_ego] = 0.0
    pos = bank.pos[e] + rel
    # observable: within the image's range in the query's direction
    lv = rotz(rel, -bank.yaw[e])
    dist = torch.linalg.norm(lv, dim=-1)
    az = torch.atan2(lv[:, 1], lv[:, 0])
    el = torch.asin(torch.clamp(lv[:, 2] / dist.clamp(min=1e-6), -1, 1))
    emax = math.radians(scan.elev_max_deg)
    col = torch.clamp(((az + math.pi) / (2 * math.pi) * scan.cols).long(), 0, scan.cols - 1)
    row = torch.clamp(((emax - el) / (2 * emax) * scan.rows).floor().long(), 0, scan.rows - 1)
    seen = bank.images[e, row, col].float()
    outside_fov = el.abs() > emax  # above or below the image: not observed
    visible = (dist <= seen) & ~outside_fov
    inside = (pos[:, :2].abs() <= half_width).all(-1) & (pos[:, 2] >= 0) & (pos[:, 2] <= height)
    keep = (visible & inside) | at_ego
    vdir = F.normalize(torch.randn(n, 3, generator=gen, device=dev), dim=-1)
    vel = vdir * (settings["speed_max"] * r[:, 2:3] ** (1 / 3))
    zeta = r[:, 3:4] * settings["tube_max"]
    world = torch.cat([pos, vel, zeta], -1)[keep]
    e, lv = e[keep], lv[keep]
    inp = torch.cat([lv, rotz(world[:, 3:6], -bank.yaw[e]), world[:, 6:7]], -1)
    return e, world, inp


def value_resample(values: torch.Tensor, count: int, gen: torch.Generator, threshold: float = 0.02,
                   bin_width: float = 0.05) -> torch.Tensor:
    """Indices (with replacement) into a candidate pool whose drawn values follow PixelHJ's training
    density (utils/governed/sampling.py NodeSampler): a value bin `bin_width` wide (one map cell)
    with probability proportional to 1 / (1 + (V_centre / threshold)^2) (the solve's threshold),
    then a member of the bin uniformly."""
    bins = torch.floor(values / bin_width).long()
    present, inverse, counts = torch.unique(bins, return_inverse=True, return_counts=True)
    density = 1.0 / (1.0 + (((present.double() + 0.5) * bin_width) / threshold) ** 2)
    weight = (density / density.sum())[inverse] / counts[inverse]
    return torch.multinomial(weight.float(), count, replacement=True, generator=gen)


def rotate_grad(g: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World-frame gradient [N, 7] into the yaw frame of the inputs."""
    return torch.cat([rotz(g[:, 0:3], -yaw), rotz(g[:, 3:6], -yaw), g[:, 6:7]], -1)


def params_json(**kw) -> str:
    return json.dumps({k: asdict(v) for k, v in kw.items()}, indent=1)
