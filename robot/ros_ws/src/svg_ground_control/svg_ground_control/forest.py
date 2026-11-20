"""A procedural forest backdrop: tree layout and low-poly meshes.

Scenery for the patrol demo, shared by the two views so they show the same
trees in the same places: the ``forest_scenery`` node publishes it as markers
on ``/svg/viz/scenery`` (RViz / Foxglove) and the Isaac launcher
(``svg_multi_drone_single_domain.py`` with ``SVG_SCENERY=forest``) builds the
same meshes in the viewport. Pure NumPy, no ROS: the Isaac launcher imports
this file by path.

The trees are VISUAL ONLY -- no collision, nothing the CBF or the geofence
knows about -- and they stand outside a clearing (``clear_low``..
``clear_high``, by default the flight volume's footprint plus a margin), so a
drone never flies through one. That is also what keeps this usable around real
drones: the backdrop is drawn around the mocap room, not inside it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Defaults = the lab geofence footprint (configs: fence_min/max x -4.5..5.5,
# y -5.2..5.0) grown by the margin below.
DEFAULT_CLEAR_LOW = (-4.5, -5.2)
DEFAULT_CLEAR_HIGH = (5.5, 5.0)
DEFAULT_MARGIN = 1.2
DEFAULT_EXTENT = 22.0
DEFAULT_COUNT = 150
DEFAULT_SEED = 11

GROUND = (0.23, 0.36, 0.17)
TRUNK = (0.36, 0.25, 0.15)
CONIFER = ((0.10, 0.33, 0.17), (0.13, 0.40, 0.20), (0.08, 0.28, 0.16))
BROADLEAF = ((0.24, 0.47, 0.16), (0.30, 0.52, 0.18), (0.20, 0.41, 0.13))


@dataclass(frozen=True)
class Tree:
    x: float
    y: float
    height: float        # total height (m)
    radius: float        # crown radius (m)
    kind: int            # 0 = conifer, 1 = broadleaf
    shade: int           # index into the kind's palette


def forest_layout(seed: int = DEFAULT_SEED, clear_low=DEFAULT_CLEAR_LOW,
                  clear_high=DEFAULT_CLEAR_HIGH, margin: float = DEFAULT_MARGIN,
                  extent: float = DEFAULT_EXTENT, count: int = DEFAULT_COUNT,
                  min_spacing: float = 1.6) -> list:
    """``count`` trees in the square of half-size ``extent`` around the
    clearing's centre, none inside the clearing grown by ``margin`` (plus the
    tree's own crown) and none closer than ``min_spacing`` to another."""
    rng = np.random.default_rng(int(seed))
    low = np.asarray(clear_low, dtype=float)[:2] - margin
    high = np.asarray(clear_high, dtype=float)[:2] + margin
    center = 0.5 * (low + high)
    trees = []
    placed = np.zeros((0, 2))
    for _ in range(40 * int(count)):
        if len(trees) >= count:
            break
        xy = center + rng.uniform(-extent, extent, size=2)
        kind = int(rng.random() < 0.35)
        height = float(rng.uniform(4.0, 8.5) if kind == 0 else rng.uniform(3.5, 6.5))
        radius = float(height * (rng.uniform(0.16, 0.22) if kind == 0
                                 else rng.uniform(0.26, 0.36)))
        if np.all(xy > low - radius) and np.all(xy < high + radius):
            continue
        if len(placed) and np.min(np.linalg.norm(placed - xy, axis=1)) < min_spacing:
            continue
        trees.append(Tree(float(xy[0]), float(xy[1]), height, radius, kind,
                          int(rng.integers(0, 3))))
        placed = np.vstack([placed, xy])
    return trees


def _cone(base, radius: float, height: float, sectors: int):
    verts = [[base[0] + radius * np.cos(2 * np.pi * j / sectors),
              base[1] + radius * np.sin(2 * np.pi * j / sectors), base[2]]
             for j in range(sectors)]
    verts.append([base[0], base[1], base[2] + height])
    verts.append([base[0], base[1], base[2]])
    apex, centre = sectors, sectors + 1
    faces = []
    for j in range(sectors):
        k = (j + 1) % sectors
        faces.append([j, k, apex])
        faces.append([k, j, centre])
    return np.array(verts), np.array(faces)


def _prism(base, radius: float, height: float, sectors: int):
    verts = []
    for z in (base[2], base[2] + height):
        for j in range(sectors):
            t = 2 * np.pi * j / sectors
            verts.append([base[0] + radius * np.cos(t), base[1] + radius * np.sin(t), z])
    faces = []
    for j in range(sectors):
        k = (j + 1) % sectors
        faces.append([j, k, sectors + k])
        faces.append([j, sectors + k, sectors + j])
    return np.array(verts), np.array(faces)


def _blob(center, radii, rings: int = 5, sectors: int = 8):
    """Low-poly ellipsoid, poles on Z (a broadleaf crown)."""
    verts = [[center[0], center[1], center[2] + radii[2]]]
    for i in range(1, rings):
        phi = np.pi * i / rings
        for j in range(sectors):
            t = 2 * np.pi * j / sectors
            verts.append([center[0] + radii[0] * np.sin(phi) * np.cos(t),
                          center[1] + radii[1] * np.sin(phi) * np.sin(t),
                          center[2] + radii[2] * np.cos(phi)])
    verts.append([center[0], center[1], center[2] - radii[2]])
    last = len(verts) - 1
    faces = []
    for j in range(sectors):
        k = (j + 1) % sectors
        faces.append([0, 1 + j, 1 + k])
        base = 1 + (rings - 2) * sectors
        faces.append([last, base + k, base + j])
    for i in range(rings - 2):
        a, b = 1 + i * sectors, 1 + (i + 1) * sectors
        for j in range(sectors):
            k = (j + 1) % sectors
            faces.append([a + j, b + j, b + k])
            faces.append([a + j, b + k, a + k])
    return np.array(verts), np.array(faces)


def tree_meshes(tree: Tree) -> list:
    """One tree as ``[(vertices, faces, rgb), ...]`` (trunk, then crown)."""
    base = (tree.x, tree.y, 0.0)
    out = []
    if tree.kind == 0:
        trunk_h = 0.22 * tree.height
        out.append((*_prism(base, 0.045 * tree.height, trunk_h + 0.3, 6), TRUNK))
        colour = CONIFER[tree.shade % len(CONIFER)]
        crown_h = tree.height - trunk_h
        for tier, (start, scale) in enumerate(((0.0, 1.0), (0.3, 0.76), (0.58, 0.5))):
            z0 = trunk_h + start * crown_h
            top = trunk_h + crown_h if tier == 2 else z0 + 0.52 * crown_h
            out.append((*_cone((tree.x, tree.y, z0), tree.radius * scale,
                               top - z0, 8), colour))
    else:
        trunk_h = 0.45 * tree.height
        out.append((*_prism(base, 0.04 * tree.height, trunk_h + 0.4, 6), TRUNK))
        colour = BROADLEAF[tree.shade % len(BROADLEAF)]
        crown_rz = 0.5 * (tree.height - trunk_h)
        out.append((*_blob((tree.x, tree.y, trunk_h + crown_rz),
                           (tree.radius, tree.radius, crown_rz * 1.1)), colour))
    return out


def forest_mesh(trees) -> tuple:
    """All trees as one mesh: vertices (V, 3), faces (F, 3) and one RGB row
    per FACE (F, 3)."""
    verts, faces, colours, offset = [], [], [], 0
    for tree in trees:
        for v, f, rgb in tree_meshes(tree):
            verts.append(v)
            faces.append(f + offset)
            colours.append(np.tile(np.asarray(rgb, dtype=float), (len(f), 1)))
            offset += len(v)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int), np.zeros((0, 3))
    return np.vstack(verts), np.vstack(faces), np.vstack(colours)


def ground_quad(clear_low=DEFAULT_CLEAR_LOW, clear_high=DEFAULT_CLEAR_HIGH,
                margin: float = DEFAULT_MARGIN, extent: float = DEFAULT_EXTENT,
                z: float = -0.03, pad: float = 3.0) -> np.ndarray:
    """Corners (4, 3) of the forest floor, ``pad`` m larger than the forest."""
    low = np.asarray(clear_low, dtype=float)[:2] - margin
    high = np.asarray(clear_high, dtype=float)[:2] + margin
    cx, cy = 0.5 * (low + high)
    half = extent + pad
    return np.array([[cx - half, cy - half, z], [cx + half, cy - half, z],
                     [cx + half, cy + half, z], [cx - half, cy + half, z]])
