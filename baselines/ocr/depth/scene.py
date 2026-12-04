"""OCR-depth, scene: PixelHJ's rooms and depth camera on the GPU.

`TorchRoom` is PixelHJ's `Room.surface_distance` (utils/governed/room.py: walls, floor, ceiling,
pillar and beam capsules, spheres) in torch, exact up to float32. `DepthCamera.render` is PixelHJ's
`camera.render_depth` (sphere tracing every pixel's ray until the distance is below HIT_DISTANCE,
depth along the optical axis, the far plane where a ray passes it, NaN where MAX_STEPS run out) for a
batch of poses, with PixelHJ's pinhole camera (`world.camera`: 192 x 108, 87 deg horizontal field
of view, 15 m far plane, mounted at offset_body). It renders OCR's training images, OCR's image in
flight, and the image PixelHJ's camera map is built from in the route flights (the image PixelHJ's
own `capture` renders on the CPU in about 0.5 s; here a few ms).

Needs PixelHJ importable only for `from_pixelhj` constructors (they read a PixelHJ Room and
PinholeCamera); the classes themselves are plain torch.
"""

from __future__ import annotations

import math

import numpy as np
import torch

HIT_DISTANCE = 1e-4
"""PixelHJ camera.HIT_DISTANCE (m)."""
MAX_STEPS = 400
"""PixelHJ camera.MAX_STEPS."""


try:  # one fused kernel per render (thousands of small launches otherwise: ~0.2 s per image on a shared GPU)
    import triton
    import triton.language as tl

    @triton.jit
    def _trace_kernel(origin_ptr, rot_ptr, unit_ptr, pil_ptr, n_pil, beam_ptr, n_beam, sph_ptr, n_sph,
                      out_ptr, n_rays, n_pix, half_width, height, far, hit_distance, max_steps,
                      BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < n_rays
        n = idx // n_pix
        p = idx % n_pix
        ux = tl.load(unit_ptr + p * 3 + 0, mask=valid, other=1.0)
        uy = tl.load(unit_ptr + p * 3 + 1, mask=valid, other=0.0)
        uz = tl.load(unit_ptr + p * 3 + 2, mask=valid, other=0.0)
        r = rot_ptr + n * 9
        rx = tl.load(r + 0, mask=valid) * ux + tl.load(r + 1, mask=valid) * uy + tl.load(r + 2, mask=valid) * uz
        ry = tl.load(r + 3, mask=valid) * ux + tl.load(r + 4, mask=valid) * uy + tl.load(r + 5, mask=valid) * uz
        rz = tl.load(r + 6, mask=valid) * ux + tl.load(r + 7, mask=valid) * uy + tl.load(r + 8, mask=valid) * uz
        ox = tl.load(origin_ptr + n * 3 + 0, mask=valid)
        oy = tl.load(origin_ptr + n * 3 + 1, mask=valid)
        oz = tl.load(origin_ptr + n * 3 + 2, mask=valid)
        limit = far / ux
        t = tl.zeros([BLOCK], dtype=tl.float32)
        active = valid
        hit = valid & False
        for _ in range(max_steps):
            x = ox + t * rx
            y = oy + t * ry
            z = oz + t * rz
            d = tl.minimum(half_width - tl.maximum(tl.abs(x), tl.abs(y)), tl.minimum(z, height - z))
            for i in range(n_pil):
                px = tl.load(pil_ptr + i * 5 + 0)
                py = tl.load(pil_ptr + i * 5 + 1)
                zl = tl.load(pil_ptr + i * 5 + 2)
                zh = tl.load(pil_ptr + i * 5 + 3)
                pr = tl.load(pil_ptr + i * 5 + 4)
                ac = tl.sqrt((x - px) * (x - px) + (y - py) * (y - py))
                dz = z - tl.maximum(tl.minimum(z, zh), zl)
                d = tl.minimum(d, tl.sqrt(dz * dz + ac * ac) - pr)
            for i in range(n_beam):
                axis = tl.load(beam_ptr + i * 6 + 0)
                off = tl.load(beam_ptr + i * 6 + 1)
                bz = tl.load(beam_ptr + i * 6 + 2)
                lo = tl.load(beam_ptr + i * 6 + 3)
                hi = tl.load(beam_ptr + i * 6 + 4)
                br = tl.load(beam_ptr + i * 6 + 5)
                along = tl.where(axis == 0.0, x, y)
                side = tl.where(axis == 0.0, y, x)
                ac = tl.sqrt((side - off) * (side - off) + (z - bz) * (z - bz))
                da = along - tl.maximum(tl.minimum(along, hi), lo)
                d = tl.minimum(d, tl.sqrt(da * da + ac * ac) - br)
            for i in range(n_sph):
                sx = tl.load(sph_ptr + i * 4 + 0)
                sy = tl.load(sph_ptr + i * 4 + 1)
                sz = tl.load(sph_ptr + i * 4 + 2)
                sr = tl.load(sph_ptr + i * 4 + 3)
                d = tl.minimum(d, tl.sqrt((x - sx) * (x - sx) + (y - sy) * (y - sy) + (z - sz) * (z - sz)) - sr)
            landed = active & (d < hit_distance)
            hit = hit | landed
            move = active & (d >= hit_distance)
            t = tl.where(move, t + d, t)
            active = move & (t <= limit)
        depth = t * ux
        depth = tl.where(hit | active, depth, far)
        depth = tl.where(active, float("nan"), depth)
        tl.store(out_ptr + idx, depth, mask=valid)

    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


class TorchRoom:
    """PixelHJ's room as tensors; `distance(points [..., 3]) -> [...]`, positive in free space."""

    def __init__(self, room, device: torch.device) -> None:
        t = lambda x, k: torch.as_tensor(np.asarray(x, float).reshape(-1, k), dtype=torch.float32, device=device)  # noqa: E731
        self.half_width, self.height = float(room.half_width), float(room.height)
        self.agent_radius = float(room.agent_radius)
        self.pillars = t(room.pillars, 5)
        self.beams = t(room.beams, 6)
        self.spheres = t(room.spheres, 4)
        self.device = device

    def distance(self, points: torch.Tensor) -> torch.Tensor:
        """Room.surface_distance (all primitives of a kind at once)."""
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        d = torch.minimum(self.half_width - torch.maximum(x.abs(), y.abs()), torch.minimum(z, self.height - z))
        if len(self.pillars):
            pl = self.pillars
            across = torch.hypot(x[..., None] - pl[:, 0], y[..., None] - pl[:, 1])
            zc = torch.maximum(torch.minimum(z[..., None], pl[:, 3]), pl[:, 2])
            d = torch.minimum(d, (torch.hypot(z[..., None] - zc, across) - pl[:, 4]).amin(-1))
        if len(self.beams):
            bm = self.beams
            ax = bm[:, 0] == 0  # along x
            along = torch.where(ax, x[..., None], y[..., None])
            side = torch.where(ax, y[..., None], x[..., None])
            across = torch.hypot(side - bm[:, 1], z[..., None] - bm[:, 2])
            ac = torch.maximum(torch.minimum(along, bm[:, 4]), bm[:, 3])
            d = torch.minimum(d, (torch.hypot(along - ac, across) - bm[:, 5]).amin(-1))
        if len(self.spheres):
            sp = self.spheres
            d = torch.minimum(d, (torch.linalg.norm(points[..., None, :] - sp[:, :3], dim=-1) - sp[:, 3]).amin(-1))
        return d

    def clearance(self, points: torch.Tensor) -> torch.Tensor:
        """Room.clearance: the surface distance less the agent radius."""
        return self.distance(points) - self.agent_radius


class DepthCamera:
    """PixelHJ's pinhole depth camera (camera.py), batched on the GPU."""

    def __init__(self, camera, device: torch.device, fused: bool = True) -> None:
        self.fused = fused
        directions = camera.pixel_directions()
        unit = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
        self.unit = torch.as_tensor(unit.reshape(-1, 3), dtype=torch.float32, device=device)  # [P, 3] camera frame
        self.width, self.height = int(camera.width), int(camera.height)
        self.far = float(camera.far_plane_m)
        self.offset = torch.as_tensor(np.asarray(camera.offset_body, float), dtype=torch.float32, device=device)
        self.device = device

    def pose(self, position: torch.Tensor, rotation: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
        """camera.camera_pose: (origin [N, 3], camera-to-world rotation [N, 3, 3]) of bodies at
        position [N, 3] with body-to-world rotation [N, 3, 3]."""
        return position + torch.einsum("nij,j->ni", rotation, self.offset), rotation

    @torch.no_grad()
    def render(self, room: TorchRoom, origin: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        """camera.render_depth for N poses: [N, height, width] depth (m), far plane where a ray
        reaches it unhit, NaN where MAX_STEPS ran out."""
        n = origin.shape[0]
        if HAVE_TRITON and self.device.type == "cuda" and self.fused:
            out = torch.empty(n * len(self.unit), device=self.device)
            empty = torch.zeros(1, device=self.device)
            arg = lambda a: (a if len(a) else empty, len(a))  # noqa: E731
            block = 256
            _trace_kernel[(triton.cdiv(len(out), block),)](
                origin.contiguous().float(), rotation.contiguous().float(), self.unit, *arg(room.pillars),
                *arg(room.beams), *arg(room.spheres), out, len(out), len(self.unit), room.half_width, room.height,
                self.far, HIT_DISTANCE, MAX_STEPS, BLOCK=block)
            return out.reshape(n, self.height, self.width)
        rays = torch.einsum("nij,pj->npi", rotation, self.unit)  # [N, P, 3] world
        limit = (self.far / self.unit[:, 0])[None].expand(n, -1)
        travelled = torch.zeros(rays.shape[:2], device=self.device)
        active = torch.ones_like(travelled, dtype=torch.bool)
        hit = torch.zeros_like(active)
        for k in range(MAX_STEPS):
            step = room.distance(origin[:, None] + travelled[..., None] * rays)
            landed = active & (step < HIT_DISTANCE)
            hit |= landed
            move = active & ~landed
            travelled = torch.where(move, travelled + step, travelled)
            active = move & (travelled <= limit)
            if k % 16 == 15 and not bool(active.any()):
                break
        depth = travelled * self.unit[:, 0]
        depth = torch.where(~hit & ~active, torch.full_like(depth, self.far), depth)
        depth = torch.where(active, torch.full_like(depth, math.nan), depth)
        return depth.reshape(n, self.height, self.width)

    def capture(self, room: TorchRoom, position: np.ndarray, rotation: np.ndarray) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
        """camera.capture for one body pose: (depth [H, W] float64, origin [3], camera rotation [3, 3])."""
        t = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float32, device=self.device)[None]  # noqa: E731
        origin, rot = self.pose(t(position), t(rotation))
        depth = self.render(room, origin, rot)[0]
        return depth.double().cpu().numpy(), origin[0].double().cpu().numpy(), np.asarray(rotation, float)


def network_image(depth: torch.Tensor, far: float) -> torch.Tensor:
    """OCR's network input from depth images: NaN (no hit within MAX_STEPS) as the far plane, clipped
    to [0, far]."""
    return torch.nan_to_num(depth, nan=far).clamp(0.0, far)


def euler_rotation(yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """[N, 3, 3] body-to-world R_z(yaw) R_y(pitch) R_x(roll) (pitch positive nose down, as
    camera.attitude)."""
    cy, sy, cp, sp, cr, sr = (torch.cos(yaw), torch.sin(yaw), torch.cos(pitch), torch.sin(pitch),
                              torch.cos(roll), torch.sin(roll))
    o, z = torch.ones_like(yaw), torch.zeros_like(yaw)
    rz = torch.stack([cy, -sy, z, sy, cy, z, z, z, o], -1).reshape(-1, 3, 3)
    ry = torch.stack([cp, z, sp, z, o, z, -sp, z, cp], -1).reshape(-1, 3, 3)
    rx = torch.stack([o, z, z, z, cr, -sr, z, sr, cr], -1).reshape(-1, 3, 3)
    return rz @ ry @ rx


def tilt_of(rotation: np.ndarray) -> "tuple[float, float, float]":
    """(yaw, pitch, roll) of a body-to-world rotation, inverse of euler_rotation."""
    r = np.asarray(rotation, float)
    yaw = math.atan2(r[1, 0], r[0, 0])
    pitch = math.asin(float(np.clip(-r[2, 0], -1.0, 1.0)))
    roll = math.atan2(r[2, 1], r[2, 2])
    return yaw, pitch, roll
