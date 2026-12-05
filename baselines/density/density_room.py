"""Rooms whose obstacle density varies along x: bands of floor-to-ceiling pillars between an open
start zone and an open goal zone, for showing a filter speeding up and slowing down.

The room is PixelHJ's `Room` (utils/governed/room.py), a 16 m cube (deploy flies only cubic boxes), flown with `deploy.room`,
whose value is built on an 8 m ego cube of the training grid around the drone. Everything inside a
cube stays within the training rooms' distribution:
- pillars only, radii 0.12-0.3 m (room.pillar_radius), floor to ceiling (a cube crop sees a pillar
  through its whole height, as a full-height pillar of a training room);
- per band, at most the training rooms' largest density, 6 pillars per 16 m^2 (room.pillars 24 in
  an 8 x 8 m floor);
- walls never closer than the cube's own blocked faces.
Pillars keep a least surface gap (`min_gap`) so a path exists through every band.

Four bands of 2.5 m (x from -5 to 5) between the open start zone (x < -5) and goal zone (x > 5):
- open: no pillars;
- sparse: a quarter of the training maximum (1.5 per 16 m^2);
- dense: the training maximum (6 per 16 m^2);
- gate: a row of pillars across the room at the band's middle, one gap (`gate_gap` m between
  surfaces) at a random y.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HALF_WIDTH = 8.0
HEIGHT = 16.0
AGENT_RADIUS = 0.1
RADIUS = (0.12, 0.3)
FULL_PER_M2 = 6.0 / 16.0
"""The training rooms' largest pillar density (room.pillars 24 over the 8 x 8 m floor)."""
BAND_EDGES = (-5.0, -2.5, 0.0, 2.5, 5.0)
"""Four bands of 2.5 m between the open start zone (x < -5) and the open goal zone (x > 5)."""
DENSITY = {"open": 0.0, "sparse": 0.25, "dense": 1.0}
"""Share of the training maximum per band kind (the gate is a row, not a density)."""


@dataclass
class Layout:
    """A room's bands, in order along +x."""

    kinds: "list[str]"
    edges: "tuple[float, ...]" = BAND_EDGES
    min_gap: float = 0.9
    gate_gap: float = 1.0
    wall_keep: float = 0.4
    extras: dict = field(default_factory=dict)

    def bands(self) -> "list[tuple[str, float, float]]":
        return [(k, self.edges[i], self.edges[i + 1]) for i, k in enumerate(self.kinds)]


FIXED = Layout(["sparse", "dense", "open", "gate"])
"""The figure room: open start, sparse, dense, open, gate, open goal."""


def shuffled(seed: int) -> Layout:
    """A layout with the four bands in a random order (the statistics rooms)."""
    rng = np.random.default_rng([7, seed])
    return Layout([str(k) for k in rng.permutation(["sparse", "dense", "open", "gate"])])


def _place(rng, pillars: list, x0: float, x1: float, count: int, min_gap: float, keep: float) -> None:
    """Up to `count` pillars uniform in the band x0..x1, |y| <= HALF_WIDTH - keep, each at least
    min_gap from every other pillar's surface (rejection sampling)."""
    tries = 0
    placed = 0
    while placed < count and tries < 20000:
        tries += 1
        x = rng.uniform(x0, x1)
        y = rng.uniform(-HALF_WIDTH + keep, HALF_WIDTH - keep)
        r = rng.uniform(*RADIUS)
        if all(np.hypot(x - p[0], y - p[1]) - r - p[4] >= min_gap for p in pillars):
            pillars.append((x, y, -0.35, HEIGHT + 0.35, r))
            placed += 1


def make_room(seed: int, layout: Layout):
    """The room for `seed` and `layout`, as PixelHJ's Room (needs PixelHJ on sys.path)."""
    from utils.governed.room import Room

    rng = np.random.default_rng([11, seed])
    pillars: list = []
    width = 2 * (HALF_WIDTH - layout.wall_keep)
    for kind, x0, x1 in layout.bands():
        if kind == "gate":
            xm = 0.5 * (x0 + x1)
            r = 0.2
            gap_y = rng.uniform(-HALF_WIDTH + 2.0, HALF_WIDTH - 2.0)
            pitch = 2 * r + 0.25  # 0.25 m between neighbouring surfaces: closed to the drone (0.2 m body)
            ys = np.arange(-HALF_WIDTH + r, HALF_WIDTH - r + 1e-9, pitch)
            for y in ys:
                if abs(y - gap_y) - r >= layout.gate_gap / 2:
                    pillars.append((xm, float(y), -0.35, HEIGHT + 0.35, r))
            layout.extras.setdefault("gate_y", {})[f"{x0:g}"] = float(gap_y)
            continue
        count = int(round(DENSITY[kind] * FULL_PER_M2 * (x1 - x0) * width))
        _place(rng, pillars, x0, x1, count, layout.min_gap, layout.wall_keep)
    return Room(HALF_WIDTH, HEIGHT, AGENT_RADIUS, np.array([0.0, 0.0, HEIGHT / 2]),
                np.array(pillars, float).reshape(-1, 5), np.zeros((0, 6)), np.zeros((0, 4)))


def band_of(x: float, layout: Layout) -> str:
    if x < layout.edges[0]:
        return "start"
    if x >= layout.edges[-1]:
        return "goal"
    for kind, x0, x1 in layout.bands():
        if x0 <= x < x1:
            return kind
    return "goal"


def routes(seed: int, count: int, z: float = 2.0) -> "list[tuple[np.ndarray, np.ndarray]]":
    """`count` start-goal pairs crossing every band: start at x = -7, goal at x = +7, y uniform in
    [-5, 5] at each end, level at height z."""
    rng = np.random.default_rng([13, seed])
    out = []
    for _ in range(count):
        y0, y1 = rng.uniform(-5.0, 5.0, 2)
        out.append((np.array([-7.0, y0, z]), np.array([7.0, y1, z])))
    return out
