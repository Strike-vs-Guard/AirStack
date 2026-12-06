#!/usr/bin/env python3
"""A drawn 3-D view of an ADS-B replay run, for when there is no Isaac footage.

`make_wellclear_video.py <bag>` (no frames directory) uses it: the airport's
aerial photograph laid on the ground and seen from the same kind of raised
camera as the Isaac viewport, the helicopter with its well-clear cylinder
(wire cage + ring on the ground), the drones as coloured balls, everyone with
a line down to the ground so HEIGHT can be read. It is drawn from the bag
alone -- the same positions the Isaac render shows -- by a small pinhole
projection, so it needs no GPU and no simulator.

Geometry is in SIMULATED metres (the replay scale), like the Isaac stage.
"""

from __future__ import annotations

import json
import os

import numpy as np

SURROUND = (84, 87, 74)          # ground beyond the photograph (RGB)
INTRUDER = (235, 104, 52)
AVOIDERS = ((42, 120, 214), (27, 175, 122), (98, 80, 214), (232, 123, 164))


class Camera:
    """Pinhole camera looking from ``eye`` at ``target`` (z up)."""

    def __init__(self, eye, target, width: int, height: int, hfov_deg: float = 60.0):
        self.eye = np.asarray(eye, dtype=float)
        forward = np.asarray(target, dtype=float) - self.eye
        self.forward = forward / np.linalg.norm(forward)
        right = np.cross(self.forward, [0.0, 0.0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)
        self.width, self.height = int(width), int(height)
        self.focal = 0.5 * width / np.tan(np.radians(0.5 * hfov_deg))

    def project(self, points):
        """(…, 3) world points -> ((…, 2) pixels, (…,) depth along the view)."""
        rel = np.asarray(points, dtype=float) - self.eye
        depth = rel @ self.forward
        safe = np.maximum(depth, 1e-3)
        u = 0.5 * self.width + self.focal * (rel @ self.right) / safe
        v = 0.5 * self.height - self.focal * (rel @ self.up) / safe
        return np.stack([u, v], axis=-1), depth

    def pixels_per_metre(self, point) -> float:
        return float(self.focal / max((np.asarray(point) - self.eye) @ self.forward, 1e-3))


def default_camera(run: dict, width: int, height: int,
                   window=(0.02, 0.24, 0.615, 0.97), elevation_deg: float = 50.0) -> Camera:
    """A raised view from the south that fits everything that was flown --
    the helicopter's track with its keep-out, and the drones -- into
    ``window`` (left, top, right, bottom as fractions of the frame; the
    default leaves the right for the dashboard and the top-left for the
    caption)."""
    intruder = run['intruder']
    heli = run['xyz'][:, intruder]
    reach = run['radius'] + 0.5
    low = np.minimum(heli[:, :2].min(axis=0) - reach,
                     run['xyz'][:, :, :2].reshape(-1, 2).min(axis=0) - 1.5)
    high = np.maximum(heli[:, :2].max(axis=0) + reach,
                      run['xyz'][:, :, :2].reshape(-1, 2).max(axis=0) + 1.5)
    top = float(heli[:, 2].max()) + run['half_height']
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1])
                        for z in (0.0, top)])
    elevation = np.radians(elevation_deg)
    back = np.array([0.0, -np.cos(elevation), np.sin(elevation)])   # target -> eye
    target = np.array([*(0.5 * (low + high)), 0.0])
    distance = float(np.linalg.norm(high - low))
    box_low = np.array([window[0] * width, window[1] * height])
    box_high = np.array([window[2] * width, window[3] * height])
    camera = None
    for _ in range(40):
        camera = Camera(target + distance * back, target, width, height)
        px, _ = camera.project(corners)
        lo, hi = px.min(axis=0), px.max(axis=0)
        distance *= float(np.max((hi - lo) / (box_high - box_low))) ** 0.7
        offset = 0.5 * (lo + hi) - 0.5 * (box_low + box_high)
        per_px = distance / camera.focal
        target = target + 0.7 * per_px * np.array(
            [offset[0], -offset[1] / np.sin(elevation), 0.0])
    return camera


class SceneView:
    """The static ground once, then ``frame(k)`` for any sample of the run."""

    def __init__(self, run: dict, track_path, width: int = 1920, height: int = 1080,
                 camera: Camera = None, tail_s: float = 12.0, lookahead=None):
        import cv2
        self.cv2 = cv2
        self.run = run
        # f(run, k) -> (M, 2) outline of the look-ahead keep-out, or None.
        self.lookahead = lookahead
        self.width, self.height = width, height
        self.camera = camera or default_camera(run, width, height)
        self.tail_s = tail_s
        self.intruder = run['intruder']
        self.avoid = [i for i in range(len(run['names'])) if i != self.intruder]
        self.colours = {self.intruder: INTRUDER}
        for slot, i in enumerate(self.avoid):
            self.colours[i] = AVOIDERS[slot % len(AVOIDERS)]
        self.scale_px = height / 1080.0
        self.ground = np.empty((height, width, 3), dtype=np.uint8)
        self.ground[:] = SURROUND
        if track_path and os.path.isfile(track_path):
            with open(track_path) as f:
                track = json.load(f)
            image = track.get('imagery')
            if image:
                picture = cv2.imread(os.path.join(os.path.dirname(track_path), image['file']))
                if picture is not None:
                    self._lay_photo(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), image)
        # Soften the far ground a little, like haze: depth cue for free.
        rows = np.linspace(0.82, 1.0, height)[:, None, None]
        self.ground = (self.ground * rows + np.array(SURROUND) * (1.0 - rows)).astype(np.uint8)
        # The helicopter's whole track on the ground, faint.
        self._polyline(self.ground, self._on_ground(run['xyz'][:, self.intruder]),
                       INTRUDER, 1.2, alpha=0.55)
        heli = _helicopter_parts()
        self.heli_parts = heli

    # ---- helpers
    def _lay_photo(self, picture, image):
        cv2 = self.cv2
        scale = self.run['scale']
        origin = np.asarray(self.run['origin'], dtype=float)
        west, east = image['west_m'] / scale + origin[0], image['east_m'] / scale + origin[0]
        south, north = image['south_m'] / scale + origin[1], image['north_m'] / scale + origin[1]
        h, w = picture.shape[:2]
        corners_world = np.array([[west, north, 0.0], [east, north, 0.0],
                                  [east, south, 0.0], [west, south, 0.0]])
        corners_px, depth = self.camera.project(corners_world)
        if np.any(depth <= 0.1):
            return                           # the camera is inside the photograph
        source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        matrix = cv2.getPerspectiveTransform(source, np.float32(corners_px))
        warped = cv2.warpPerspective(picture, matrix, (self.width, self.height),
                                     flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), matrix,
                                   (self.width, self.height))
        self.ground = np.where(mask[:, :, None] > 127, warped, self.ground)

    @staticmethod
    def _on_ground(points):
        flat = np.array(points, dtype=float)
        flat[..., 2] = 0.02
        return flat

    def _polyline(self, canvas, points, colour, width, alpha=1.0, closed=False):
        cv2 = self.cv2
        px, depth = self.camera.project(points)
        if np.any(depth <= 0.1) or len(px) < 2:
            return
        pts = np.round(px * 8).astype(np.int32).reshape(-1, 1, 2)
        thickness = max(1, int(round(width * self.scale_px)))
        if alpha >= 0.999:
            cv2.polylines(canvas, [pts], closed, colour, thickness, cv2.LINE_AA, shift=3)
            return
        layer = canvas.copy()
        cv2.polylines(layer, [pts], closed, colour, thickness, cv2.LINE_AA, shift=3)
        cv2.addWeighted(layer, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)

    def _disc(self, canvas, centre, radius_m, colour, edge=(255, 255, 255)):
        cv2 = self.cv2
        px, depth = self.camera.project(centre)
        if depth <= 0.1:
            return
        radius = max(3.0 * self.scale_px, radius_m * self.camera.pixels_per_metre(centre))
        c = (int(round(px[0] * 8)), int(round(px[1] * 8)))
        cv2.circle(canvas, c, int(round(radius * 8)), colour, -1, cv2.LINE_AA, shift=3)
        cv2.circle(canvas, c, int(round(radius * 8)), edge,
                   max(1, int(round(1.6 * self.scale_px))), cv2.LINE_AA, shift=3)

    def _helicopter(self, canvas, position, yaw, size):
        """Flat-shaded helicopter mesh, far faces first."""
        cv2 = self.cv2
        cos, sin = np.cos(yaw), np.sin(yaw)
        turn = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
        light = np.array([0.35, -0.45, 0.82])
        faces = []
        for vertices, triangles, rgb in self.heli_parts:
            world = (vertices * size) @ turn.T + position
            px, depth = self.camera.project(world)
            for tri in triangles:
                a, b, c = world[tri]
                normal = np.cross(b - a, c - a)
                norm = np.linalg.norm(normal)
                if norm < 1e-12:
                    continue
                shade = 0.45 + 0.55 * abs(float(normal @ light) / norm)
                faces.append((float(depth[tri].mean()), px[tri],
                              tuple(int(min(255, v * 255 * shade)) for v in rgb)))
        for _, pts, colour in sorted(faces, key=lambda f: -f[0]):
            cv2.fillConvexPoly(canvas, np.round(pts * 8).astype(np.int32), colour,
                               cv2.LINE_AA, shift=3)

    # ---- one frame
    def frame(self, k: int) -> np.ndarray:
        run = self.run
        xyz = run['xyz']
        k = int(np.clip(k, 0, len(xyz) - 1))
        canvas = self.ground.copy()
        wall = run['wall']
        first = int(np.searchsorted(wall, wall[k] - self.tail_s))
        radius, half = run['radius'], run['half_height']
        heli = xyz[k, self.intruder]
        angle = np.linspace(0.0, 2.0 * np.pi, 97)
        circle = np.stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)], axis=1)

        # On the ground: trails' shadows, the well-clear footprint.
        for i in [self.intruder] + self.avoid:
            self._polyline(canvas, self._on_ground(xyz[:k + 1, i]), self.colours[i], 1.6,
                           alpha=0.55)
        footprint = self._on_ground(heli + radius * circle)
        shapes = [footprint]
        # The look-ahead keep-out: where the helicopter is about to be.
        ahead = self.lookahead(run, k) if self.lookahead else None
        if ahead is not None:
            strip = np.column_stack([ahead, np.full(len(ahead), 0.02)])
            shapes.append(strip)
            self._polyline(canvas, strip, INTRUDER, 1.2, alpha=0.7, closed=True)
        layer = canvas.copy()
        for shape in shapes:
            px, depth = self.camera.project(shape)
            if np.all(depth > 0.1):
                self.cv2.fillPoly(layer, [np.round(px * 8).astype(np.int32)], INTRUDER,
                                  self.cv2.LINE_AA, shift=3)
        self.cv2.addWeighted(layer, 0.17, canvas, 0.83, 0.0, dst=canvas)
        self._polyline(canvas, footprint, INTRUDER, 3.0, closed=True)

        # In the air, far things first.
        order = sorted(range(xyz.shape[1]),
                       key=lambda i: -float((xyz[k, i] - self.camera.eye) @ self.camera.forward))
        for i in order:
            p = xyz[k, i]
            colour = self.colours[i]
            foot = np.array([p[0], p[1], 0.02])
            self._polyline(canvas, np.stack([foot, p]), colour, 2.2)
            self._disc(canvas, foot, 0.22, colour)
            self._polyline(canvas, xyz[first:k + 1, i], colour, 3.2)
            if i == self.intruder:
                # The cage: bottom, middle and top rings and the struts.
                rings = {z: heli + radius * circle + [0.0, 0.0, z] for z in (-half, 0.0, half)}
                rings[-half][:, 2] = np.maximum(rings[-half][:, 2], 0.02)
                for strut in range(0, 96, 6):
                    self._polyline(canvas, np.stack([rings[-half][strut], rings[half][strut]]),
                                   INTRUDER, 1.2, alpha=0.75)
                self._polyline(canvas, rings[0.0], INTRUDER, 1.2, alpha=0.75, closed=True)
                self._polyline(canvas, rings[-half], INTRUDER, 2.4, closed=True)
                self._polyline(canvas, rings[half], INTRUDER, 2.4, closed=True)
                step = xyz[min(k + 3, len(xyz) - 1), i] - xyz[max(k - 3, 0), i]
                yaw = float(np.arctan2(step[1], step[0])) if np.hypot(step[0], step[1]) > 1e-3 \
                    else getattr(self, '_yaw', 0.0)
                self._yaw = yaw
                self._helicopter(canvas, p, yaw, 3.0)
            else:
                self._disc(canvas, p, 0.55, colour)
        return canvas


def _helicopter_parts():
    """[(vertices, triangles, rgb)] of the package's helicopter mesh."""
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        from svg_ground_control import helicopter_mesh
    except ImportError:
        return []
    parts = []
    for name, (vertices, faces, rgb) in helicopter_mesh.parts().items():
        vertices = np.asarray(vertices, dtype=float)
        if name == 'rotor':
            vertices = vertices + np.asarray(helicopter_mesh.ROTOR_HUB)
        parts.append((vertices, np.asarray(faces, dtype=int), tuple(rgb)))
    return parts
