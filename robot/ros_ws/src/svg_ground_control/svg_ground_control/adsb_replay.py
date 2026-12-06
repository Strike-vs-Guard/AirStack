"""Replay of a real helicopter ADS-B track, with drones shot across its path.

``adsb_replay`` scenario. The LAST drone is the intruder: it flies a recorded
helicopter trajectory (tracks/<name>.json, made by scripts/adsb_to_track.py
from a real ADS-B trace) and never yields. Every other drone is an avoider.
Each avoider is repeatedly "shot" across the helicopter's path: a straight
lane through a point the helicopter is about to cross, from a randomly drawn
direction, timed so that the two would arrive there together. Nothing in an
avoider's own plan avoids the helicopter -- staying well clear is entirely
the CBF's work (wellclear.py) -- and after each encounter it carries on to
the far end of its lane and is shot again from there.

SCALE. A track file is in real units (metres, seconds). The replay shrinks
it: ``scale`` real metres per simulated metre and ``time_scale`` real seconds
per simulated second. Speeds therefore shrink by scale / time_scale (1:50 at
5x time = 1:10: an 80 kt helicopter flies 4.1 m/s). Everything a reader sees
(status, plots, video) is converted back with the same two numbers, so the
captions carry the helicopter's ACTUAL speed and height.

SPEED. The avoiders fly at 1 / ``speed_ratio`` of the helicopter's median
speed over the track (5 = the helicopter is five times faster than a drone).
"""

from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from svg_ground_control.scenarios import DEFAULT_DT, Scenario

FT = 0.3048
KT = 0.514444


class ReplayTrack:
    """A recorded trajectory, scaled into the simulation.

    Attributes:
        meta: the track file without its sample arrays.
        scale: real metres per simulated metre.
        time_scale: real seconds per simulated second.
        duration: length of the replay in simulated seconds.
    """

    def __init__(self, data: dict, scale: float = 50.0, time_scale: float = 5.0,
                 origin=(0.0, 0.0, 0.0), min_height: float = 0.0) -> None:
        if scale <= 0.0 or time_scale <= 0.0:
            raise ValueError('track scale and time_scale must be > 0')
        self.scale = float(scale)
        self.time_scale = float(time_scale)
        self.origin = np.asarray(origin, dtype=float).reshape(3)
        t = np.asarray(data['t_s'], dtype=float)
        real = np.stack([np.asarray(data['east_m'], dtype=float),
                         np.asarray(data['north_m'], dtype=float),
                         np.asarray(data['agl_m'], dtype=float)], axis=1)
        if len(t) < 4 or real.shape[0] != len(t):
            raise ValueError('track needs >= 4 samples of t_s/east_m/north_m/agl_m')
        steps = np.diff(t)
        if np.any(steps <= 0.0) or np.ptp(steps) > 1e-3 * steps.mean():
            raise ValueError('track samples must be on a uniform time grid')
        self.dt = float(steps.mean()) / self.time_scale
        self.duration = float(t[-1] - t[0]) / self.time_scale
        points = real / self.scale + self.origin
        # A touchdown is replayed as a low pass: the simulated intruder must
        # not sit on the ground (PX4 would call it landed and disarm).
        self.min_height = float(min_height)
        points[:, 2] = np.maximum(points[:, 2], self.origin[2] + self.min_height)
        self._p = points
        self._v = np.gradient(points, self.dt, axis=0)
        self.meta = {k: v for k, v in data.items()
                     if k not in ('t_s', 'east_m', 'north_m', 'agl_m', 'reported_gs_kt')}
        speeds = np.linalg.norm(self._v[:, :2], axis=1)
        self.median_speed = float(np.median(speeds))
        self.max_speed = float(speeds.max())

    @classmethod
    def load(cls, path: str, **kwargs) -> 'ReplayTrack':
        with open(path) as f:
            return cls(json.load(f), **kwargs)

    # ---- units
    def real_speed_kt(self, sim_speed: float) -> float:
        return float(sim_speed) * self.scale / self.time_scale / KT

    def real_feet(self, sim_length: float) -> float:
        return float(sim_length) * self.scale / FT

    def real_seconds(self, sim_seconds: float) -> float:
        return float(sim_seconds) * self.time_scale

    # ---- the curve: cubic Hermite through the samples
    def state(self, t: float):
        """Position, velocity and acceleration ``t`` simulated seconds in.

        Before the start and after the end the helicopter stands at the
        first / last sample.
        """
        if t <= 0.0:
            return self._p[0].copy(), np.zeros(3), np.zeros(3)
        if t >= self.duration:
            return self._p[-1].copy(), np.zeros(3), np.zeros(3)
        k = min(int(t / self.dt), len(self._p) - 2)
        u = t / self.dt - k
        h = self.dt
        p0, p1, v0, v1 = self._p[k], self._p[k + 1], self._v[k], self._v[k + 1]
        pos = ((2 * u ** 3 - 3 * u ** 2 + 1) * p0 + (u ** 3 - 2 * u ** 2 + u) * h * v0
               + (-2 * u ** 3 + 3 * u ** 2) * p1 + (u ** 3 - u ** 2) * h * v1)
        vel = ((6 * u ** 2 - 6 * u) * p0 / h + (3 * u ** 2 - 4 * u + 1) * v0
               + (-6 * u ** 2 + 6 * u) * p1 / h + (3 * u ** 2 - 2 * u) * v1)
        acc = ((12 * u - 6) * p0 / h ** 2 + (6 * u - 4) * v0 / h
               + (-12 * u + 6) * p1 / h ** 2 + (6 * u - 2) * v1 / h)
        return pos, vel, acc

    def position(self, t: float) -> np.ndarray:
        return self.state(t)[0]

    def states(self, times):
        """Positions and velocities at several times: ((M, 3), (M, 3))."""
        out = [self.state(float(t)) for t in np.asarray(times, dtype=float).reshape(-1)]
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    def polyline(self, step: int = 2) -> np.ndarray:
        """The whole track as (M, 3) points (every ``step``-th sample)."""
        pts = self._p[::max(int(step), 1)]
        if not np.array_equal(pts[-1], self._p[-1]):
            pts = np.vstack([pts, self._p[-1:]])
        return pts.copy()

    @property
    def low(self) -> np.ndarray:
        return self._p.min(axis=0)

    @property
    def high(self) -> np.ndarray:
        return self._p.max(axis=0)


def resolve_track_file(name: str, search_dirs) -> str:
    """Find a track file: a path as given, or ``name[.json]`` in a tracks dir."""
    candidates = [name]
    for folder in search_dirs:
        candidates += [os.path.join(folder, name), os.path.join(folder, name + '.json')]
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    raise FileNotFoundError(
        f'ADS-B track "{name}" not found (looked in: {", ".join(search_dirs)})')


class AdsbReplayScenario(Scenario):
    """Intruder replaying a real helicopter track; avoiders shot across it.

    Drone order: [avoider, ..., avoider, intruder].

    A SHOT is a straight lane A -> B through a crossing point C on the
    helicopter's track: the avoider leaves A at the moment that brings it to
    C when the helicopter is there (plus a drawn offset of a few seconds
    either way), flies on to B, and from wherever it ends up is given its
    next shot. The direction of the lane relative to the helicopter's heading
    is drawn at random on either side, between ``bearing_deg[0]`` and
    ``bearing_deg[1]`` away from the helicopter's own direction (90 = square
    across its path), so the avoiders come at it from different directions.
    The first shot of every avoider is fixed by the seed alone: its start
    point is that avoider's takeoff point.

    WHERE the shots cross the track (``spread``):

    - ``'uniform'`` (default): evenly along the WHOLE recording. The usable
      part of the replay is cut into ``shots_per_run`` x (number of
      avoiders) equal time slots, dealt to the avoiders in turn, and each
      shot is aimed at the helicopter's position at its slot's time; the
      slots are shifted by one random phase per seed, so a batch of seeds
      covers the track evenly. An avoider that cannot make a slot in time
      (it is five times slower than the helicopter) takes the nearest
      crossing time it can. Shots land wherever the helicopter was --
      including where it is so high that a drone under its ceiling is clear
      by height alone and simply flies through underneath.
    - ``'earliest'``: each avoider is shot again as soon as it can be,
      preferring crossing points where the helicopter is below
      ``conflict_height``. More encounters per run, but they bunch up
      around the low parts of the track (an approach, a touch-and-go).

    Args:
        track: the scaled track.
        keepout_m: horizontal size of the protected volume (simulated
            metres); lanes start and end outside it.
        speed_ratio: helicopter median speed / avoider speed; <= 0 uses the
            scenario's nominal speed for the avoiders instead.
        dodge_speed_factor: the avoiders' speed cap while dodging, as a
            multiple of their cruise speed (see ``speed_cap``).
        lane_before, lane_after: lane length before / beyond the crossing
            point, as multiples of ``keepout_m`` (before: a [low, high]
            range to draw from).
        altitude: [low, high] cruise height of the avoiders (simulated m).
        arrival_offset_s: [low, high] the avoider is timed to reach the
            crossing point this long after the helicopter (negative: before).
        area_margin: lanes stay within the track's footprint grown by this
            much (simulated m) and inside the arena.
        conflict_height: with ``spread='earliest'``, only crossing points
            where the helicopter is below this height are chosen while there
            are any (above it a drone under its ceiling is clear of the
            helicopter by height alone, and nothing happens); <= 0 = any
            height. Unused by ``'uniform'``.
        spread: ``'uniform'`` or ``'earliest'`` (above).
        shots_per_run: time slots per avoider with ``spread='uniform'``.
        slot_phase: where in [0, 1) the slots sit within their spacing;
            None draws it from the seed. The commander passes the seed times
            the golden ratio (mod 1), so that CONSECUTIVE seeds -- a batch
            of runs -- fill the track evenly instead of at random.
    """

    _PLAN_STEP_S = 1.0
    _PLAN_HORIZON_S = 80.0
    _REPLAN_S = 1.0

    def __init__(self, *args, track: ReplayTrack, keepout_m: float,
                 speed_ratio: float = 5.0, dodge_speed_factor: float = 1.0,
                 track_gain: float = 1.0, face_path: bool = True,
                 lane_before=(1.5, 2.1), lane_after: float = 1.6,
                 bearing_deg=(50.0, 130.0), altitude=(1.5, 2.3),
                 arrival_offset_s=(-2.0, 2.0), area_margin: float = 12.0,
                 conflict_height: float = 0.0, arrival_m: float = 0.4,
                 response_lag_s: float = 0.5, patience_s: float = 30.0,
                 spread: str = 'uniform', shots_per_run: int = 2,
                 slot_phase: Optional[float] = None, intruder_cbf_exempt: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.num_drones < 2:
            raise ValueError(
                f'adsb_replay needs at least 2 drones, got {self.num_drones}')
        self.track = track
        self._n_avoid = self.num_drones - 1
        self._keepout = max(float(keepout_m), 1e-3)
        self._ratio = float(speed_ratio)
        if self._ratio > 0.0:
            self.nominal_speed = track.median_speed / self._ratio
        self._dodge = max(float(dodge_speed_factor), 1.0)
        self._track_gain = max(0.0, float(track_gain))
        self._face_path = bool(face_path)
        before = np.sort(np.abs(np.asarray(lane_before, dtype=float).reshape(-1)))
        self._before = (float(before[0]), float(before[-1]))
        self._after = abs(float(lane_after))
        bearing = np.sort(np.clip(np.asarray(bearing_deg, dtype=float).reshape(-1), 5.0, 175.0))
        self._bearing = (float(np.radians(bearing[0])), float(np.radians(bearing[-1])))
        alt = np.sort(np.asarray(altitude, dtype=float).reshape(-1))
        self._altitude = (float(alt[0]), float(alt[-1]))
        off = np.sort(np.asarray(arrival_offset_s, dtype=float).reshape(-1))
        self._offset = (float(off[0]), float(off[-1]))
        self._conflict_height = float(conflict_height)
        self._arrival_m = max(0.05, float(arrival_m))
        self._lag = max(0.0, float(response_lag_s))
        self._patience = max(1.0, float(patience_s))
        self._intruder_cbf_exempt = bool(intruder_cbf_exempt)
        if spread not in ('uniform', 'earliest'):
            raise ValueError("adsb_replay spread must be 'uniform' or 'earliest'")
        self._spread = spread
        self._per_run = max(1, int(shots_per_run))
        self._slot_phase = None if slot_phase is None else float(slot_phase) % 1.0
        margin = max(0.0, float(area_margin))
        self._area_low = np.maximum(track.low[:2] - margin, self.bounds.low[:2])
        self._area_high = np.minimum(track.high[:2] + margin, self.bounds.high[:2])
        if np.any(self._area_low >= self._area_high):
            raise ValueError('adsb_replay: the track lies outside the arena '
                             f'{self.bounds.low.tolist()}..{self.bounds.high.tolist()}')
        outside = (track.low < self.bounds.low - 1e-6) | (track.high > self.bounds.high + 1e-6)
        if np.any(outside):
            raise ValueError(
                f'adsb_replay: track {track.low.round(2).tolist()}..'
                f'{track.high.round(2).tolist()} does not fit the arena '
                f'{self.bounds.low.tolist()}..{self.bounds.high.tolist()}')
        self.paused = False
        self.homing = False
        self._homed = False
        self.on_shot = None            # callback(avoider index, shot dict)
        self._entropy = int(self.rng.integers(0, 2 ** 31 - 1))
        self._slots = self._make_slots()
        self._plan_first_shots()
        self.reset_tracking()

    # ---- speeds
    @property
    def avoider_speed(self) -> float:
        return self.nominal_speed

    @property
    def speed_cap(self) -> Optional[float]:
        """Speed cap the CBF should give the avoiders right now (m/s), or
        None for the commander's own (while homing: the replay is over)."""
        if self.homing:
            return None
        return self.avoider_speed * self._dodge

    @property
    def cbf_exempt_indices(self) -> list:
        return [self.num_drones - 1] if self._intruder_cbf_exempt else []

    # ---- shots
    # A lane never starts closer to its crossing point than this many
    # keep-out sizes (the drone would begin inside the helicopter's way).
    _MIN_BEFORE = 1.0

    def _make_slots(self) -> list:
        """Target crossing times per avoider for ``spread='uniform'``."""
        speed = max(self.avoider_speed, 1e-6)
        first = self._MIN_BEFORE * self._keepout / speed + self._lag \
            + max(self._offset[1], 0.0) + 1.5
        last = self.track.duration - 3.0
        count = self._n_avoid * self._per_run
        if last <= first:
            return [[] for _ in range(self._n_avoid)]
        phase = self._slot_phase
        if phase is None:
            phase = float(np.random.default_rng([self._entropy, 7]).random())
        times = first + (np.arange(count) + phase) / count * (last - first)
        return [[float(t) for t in times[i::self._n_avoid]] for i in range(self._n_avoid)]

    @property
    def slots(self) -> list:
        """Target crossing times (simulated s) per avoider; [] per avoider
        with ``spread='earliest'``."""
        if self._spread != 'uniform':
            return [[] for _ in range(self._n_avoid)]
        return [list(times) for times in self._slots]

    def _draw(self, rng, i: int, t_cross: float, start: Optional[np.ndarray] = None,
              now: float = 0.0) -> Optional[dict]:
        """One candidate shot of avoider ``i`` across the track at ``t_cross``.

        With ``start`` the lane runs from that point (the drone's own
        position) through the crossing point, if that crosses the
        helicopter's heading within the bearing range; otherwise direction
        and length of the lead-in are drawn.
        """
        centre, velocity, _ = self.track.state(t_cross)
        speed = float(np.linalg.norm(velocity[:2]))
        if speed < 0.35 * self.track.median_speed:
            return None                         # hovering / on the runway
        heading = float(np.arctan2(velocity[1], velocity[0]))
        own = max(self.avoider_speed, 1e-6)
        offset = rng.uniform(*self._offset)
        after = self._after * self._keepout
        shortest = self._MIN_BEFORE * self._keepout
        if start is not None:
            leg = centre[:2] - np.asarray(start, dtype=float)[:2]
            before = float(np.linalg.norm(leg))
            if before < shortest:
                return None
            direction = leg / before
            bearing = float(np.arctan2(direction[1], direction[0])) - heading
            bearing = (bearing + np.pi) % (2.0 * np.pi) - np.pi
            if not self._bearing[0] <= abs(bearing) <= self._bearing[1]:
                return None
            height = float(start[2])
            first = np.array([start[0], start[1], height])
        else:
            side = 1 if rng.random() < 0.5 else -1
            bearing = side * rng.uniform(*self._bearing)
            direction = np.array([np.cos(heading + bearing), np.sin(heading + bearing)])
            before = rng.uniform(*self._before) * self._keepout
            # A crossing early in the replay gets a shorter lead-in rather
            # than none at all.
            before = min(before, own * (t_cross + offset - self._lag - now - 1.0))
            if before < shortest:
                return None
            height = rng.uniform(*self._altitude)
            first = np.array([*(centre[:2] - before * direction), height])
        end = np.array([*(centre[:2] + after * direction), height])
        for point in (first, end):
            if np.any(point[:2] < self._area_low) or np.any(point[:2] > self._area_high):
                return None
        depart = t_cross + offset - before / own - self._lag
        return {
            'avoider': int(i), 't_cross': float(t_cross), 'offset_s': float(offset),
            'bearing_deg': float(np.degrees(bearing)),
            'heading_deg': float(np.degrees(heading)),
            'start': first, 'end': end, 'cross': np.array([*centre[:2], height]),
            'intruder_height': float(centre[2]), 't_depart': float(depart),
            'state': 'transit', 't_left': None, 't_done': None, 'outcome': None,
        }

    def _in_conflict_band(self, shot: dict) -> bool:
        return self._conflict_height <= 0.0 \
            or shot['intruder_height'] < self._conflict_height

    def _plan(self, i: int, now: float, position: Optional[np.ndarray],
              number: int, others=()) -> Optional[dict]:
        """Shot ``number`` (0 = the first) of avoider ``i``, or None.

        ``spread='uniform'``: the candidate whose crossing time is nearest
        to this shot's slot, among those the avoider can still make.
        ``'earliest'``: the earliest one it can make. ``position`` None plans
        a first shot (its start point becomes the takeoff point, so there is
        no transit to allow for).
        """
        uniform = self._spread == 'uniform'
        target = None
        if uniform:
            if number >= len(self._slots[i]):
                return None                     # this avoider's slots are used up
            target = self._slots[i][number]
        rng = np.random.default_rng([self._entropy, i, number])
        best, best_score = None, np.inf
        speed = max(self.avoider_speed, 1e-6)
        last = self.track.duration - 2.0
        horizon = last if uniform else min(now + self._PLAN_HORIZON_S, last)
        # Where the shot after this one will be aimed: a lane that ends
        # towards it leaves less to ferry.
        onward = None
        if uniform and number + 1 < len(self._slots[i]):
            onward = self.track.position(self._slots[i][number + 1])[:2]
        for t_cross in np.arange(now + 2.0, horizon, self._PLAN_STEP_S):
            if uniform and abs(float(t_cross) - target) - 3.0 > best_score:
                continue                        # cannot beat the best any more
            draws = [self._draw(rng, i, float(t_cross), now=now) for _ in range(4)]
            if position is not None:
                # ...and straight from where the drone is, if that crosses.
                draws.append(self._draw(rng, i, float(t_cross), start=position, now=now))
            for shot in draws:
                if shot is None:
                    continue
                if position is None:
                    ready = now + 1.0
                else:
                    ready = now + self._lag + 0.5 + float(
                        np.linalg.norm(shot['start'] - position)) / speed
                if shot['t_depart'] < ready:
                    continue
                clash = False
                for other in others:
                    # The avoiders are shot from different directions and do
                    # not start on top of each other.
                    apart = float(np.linalg.norm(shot['start'][:2] - other['start'][:2]))
                    a = shot['end'][:2] - shot['start'][:2]
                    b = other['end'][:2] - other['start'][:2]
                    cos = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))
                    if apart < 4.0 * self.safety_radius or cos > 0.5:
                        clash = True
                if clash:
                    continue
                if uniform:
                    score = abs(shot['t_cross'] - target) + rng.uniform(0.0, 3.0)
                    if onward is not None:
                        score += 0.15 * float(np.linalg.norm(shot['end'][:2] - onward)) / speed
                else:
                    score = shot['t_depart'] + rng.uniform(0.0, 6.0)
                    if not self._in_conflict_band(shot):
                        score += 2.0 * self._PLAN_HORIZON_S
                if score < best_score:
                    best, best_score = shot, score
        return best

    def _plan_first_shots(self) -> None:
        self._first = []
        for i in range(self._n_avoid):
            shot = self._plan(i, 0.0, None, 0, others=self._first)
            if shot is None:
                shot = self._plan(i, 0.0, None, 0)
            if shot is None:
                raise ValueError(
                    'adsb_replay: no room for a first shot of avoider '
                    f'{i} (area {self._area_low.round(1).tolist()}..'
                    f'{self._area_high.round(1).tolist()}, lanes of '
                    f'{self._before[1] + self._after:.1f} x {self._keepout:.1f} m)')
            self._first.append(shot)

    @property
    def shots(self) -> list:
        """Every shot so far, per avoider (oldest first)."""
        return [list(history) for history in self._history]

    def _public(self, shot: dict) -> dict:
        out = {}
        for key, value in shot.items():
            if isinstance(value, np.ndarray):
                out[key] = value.round(3).tolist()
            elif isinstance(value, float):
                out[key] = round(value, 3)
            else:
                out[key] = value
        return out

    # ---- Scenario interface
    def initial_positions(self) -> np.ndarray:
        return np.vstack([shot['start'] for shot in self._first]
                         + [self.track.position(0.0)])

    def reset_tracking(self) -> None:
        """Mission start: the replay restarts and every avoider is back on
        its first shot (it is standing on that shot's start point)."""
        super().reset_tracking()
        self._t = 0.0
        self._shot = []
        self._history = []
        self._count = np.ones(self._n_avoid, dtype=int)
        self._retry = np.zeros(self._n_avoid)
        self._hold = [None] * self._n_avoid     # where an idle avoider waits
        for first in self._first:
            shot = dict(first, state='hold', t_left=None, t_done=None, outcome=None)
            self._shot.append(shot)
            self._history.append([shot])
        self.paused = False
        self.homing = False
        self._homed = False

    def go_home(self) -> None:
        """End the replay: everyone back to its takeoff point (see ``homed``)."""
        self.homing = True
        self._homed = False

    @property
    def homed(self) -> bool:
        return self._homed

    @property
    def replay_time(self) -> float:
        """Simulated seconds since the replay started."""
        return self._t

    @property
    def finished(self) -> bool:
        """True once the helicopter has reached the end of the track."""
        return self._t >= self.track.duration

    def intruder_path(self, index: int, position: np.ndarray):
        """The intruder's path ahead, for a CBF that is told it.

        Returns ``f(times) -> (points, velocities)`` (seconds from now) for
        the intruder's drone index while the replay runs -- the recorded
        track from here on, moved by however far the drone is off it right
        now -- and None otherwise (not the intruder, paused, flying home).
        """
        if index != self.num_drones - 1 or self.homing or self.paused:
            return None
        now = self._t
        track = self.track
        anchor = np.asarray(position, dtype=float) - track.position(now)

        def path(times):
            points, velocities = track.states(now + np.asarray(times, dtype=float))
            return points + anchor, velocities
        return path

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        positions = np.asarray(positions, dtype=float).reshape(self.num_drones, 3)
        intruder = self.num_drones - 1
        refs = None
        if references is not None:
            refs = np.asarray(references, dtype=float).reshape(self.num_drones, 3)
        speeds = np.full(self.num_drones, self.avoider_speed)
        speeds[intruder] = max(self.track.median_speed, 1e-3)

        if self.homing:
            home = self.initial_positions()
            self._homed = bool(np.all(
                np.linalg.norm(positions - home, axis=1) < self._arrival_m))
            self._goals = home
            # The replay is over: fly back at the helicopter's pace.
            speeds[:] = speeds[intruder]
            return self.seek(positions, home, speeds, references, applied, dt)

        if not self.paused:
            self._t += float(dt)
        now = self._t
        goals = np.zeros((self.num_drones, 3))
        for i in range(self._n_avoid):
            shot = self._shot[i]
            if shot is None:
                # Nothing left to shoot at (or nothing found yet): stay put.
                goals[i] = positions[i] if self._hold[i] is None else self._hold[i]
                if not self.paused and now >= self._retry[i] and not self.finished:
                    self._next_shot(i, now, positions[i])
                continue
            if shot['state'] == 'transit':
                goals[i] = shot['start']
                if np.linalg.norm(positions[i] - shot['start']) < self._arrival_m:
                    shot['state'] = 'hold'
            if shot['state'] == 'hold':
                goals[i] = shot['start']
                if now >= shot['t_depart']:
                    shot['state'] = 'run'
                    shot['t_left'] = float(now)
                    if self.on_shot is not None:
                        self.on_shot(i, self._public(shot))
            elif shot['state'] == 'transit' and now >= shot['t_depart']:
                # Late for its start point: go for the far end from here.
                shot['state'] = 'run'
                shot['t_left'] = float(now)
                shot['outcome'] = 'late'
                if self.on_shot is not None:
                    self.on_shot(i, self._public(shot))
            if shot['state'] == 'run':
                goals[i] = shot['end']
                arrived = np.linalg.norm(positions[i] - shot['end']) < self._arrival_m
                lane = float(np.linalg.norm(shot['end'] - shot['start']))
                overdue = now > shot['t_left'] + lane / max(self.avoider_speed, 1e-6) \
                    + self._patience
                if arrived or overdue:
                    shot['state'] = 'done'
                    shot['t_done'] = float(now)
                    shot['outcome'] = ('timeout' if overdue and not arrived
                                       else shot['outcome'] or 'arrived')
                    self._hold[i] = positions[i].copy() if overdue and not arrived \
                        else shot['end'].copy()
                    self._shot[i] = None
                    self._retry[i] = now
        state = self.track.state(now)
        goals[intruder] = state[0]

        v = self.seek(positions, goals, speeds, references, applied, dt)

        tracked = refs is not None and bool(np.isfinite(refs[intruder]).all())
        at = refs[intruder] if tracked else positions[intruder]
        pull = self._track_gain * (state[0] - at)
        size = float(np.linalg.norm(pull))
        cap = max(self.track.median_speed, 1e-3)
        if size > cap:
            pull *= cap / size
        velocity = np.zeros(3) if self.paused else state[1]
        v[intruder] = velocity + pull
        self._acceleration[intruder] = state[2] if tracked and not self.paused else 0.0
        if self._face_path and float(np.linalg.norm(velocity[:2])) > 0.05:
            self._headings[intruder] = float(np.arctan2(velocity[1], velocity[0]))
        self._goals = goals
        return v

    def _next_shot(self, i: int, now: float, position: np.ndarray) -> None:
        shot = self._plan(i, now, position, int(self._count[i]))
        self._retry[i] = now + self._REPLAN_S
        if shot is None:
            return
        self._count[i] += 1
        self._shot[i] = shot
        self._history[i].append(shot)

    @property
    def goals(self) -> Optional[np.ndarray]:
        goals = getattr(self, '_goals', None)
        return self.initial_positions() if goals is None else goals

    @property
    def paths(self) -> list:
        """The helicopter's whole track, then each avoider's current lane."""
        if not hasattr(self, '_track_path'):
            self._track_path = self.track.polyline(2)
        lanes = [np.vstack([shot['start'], shot['end']])
                 for shot in self._shot if shot is not None]
        return [self._track_path] + lanes

    @property
    def info(self) -> dict:
        """Run facts for the commander's status snapshot (and the plots)."""
        track = self.track
        position, velocity, _ = track.state(self._t)
        return {
            'intruder_index': self.num_drones - 1,
            'track': track.meta.get('name'),
            'track_title': track.meta.get('title'),
            'track_source': track.meta.get('source', {}),
            'track_reference': track.meta.get('reference', {}),
            'scale': track.scale,
            'time_scale': track.time_scale,
            'origin': track.origin.round(3).tolist(),
            'replay_time_s': round(self._t, 2),
            'replay_duration_s': round(track.duration, 2),
            'finished': bool(self.finished),
            'intruder_median_speed_mps': round(track.median_speed, 3),
            'intruder_median_speed_kt': round(track.real_speed_kt(track.median_speed), 1),
            'intruder_track_speed_kt': round(
                track.real_speed_kt(float(np.linalg.norm(velocity[:2]))), 1),
            'intruder_track_agl_ft': round(track.real_feet(position[2] - track.origin[2])),
            'avoider_speed_mps': round(self.avoider_speed, 3),
            'avoider_speed_kt': round(track.real_speed_kt(self.avoider_speed), 1),
            'speed_ratio': self._ratio,
            'shots': [[self._public(s) for s in history[-6:]]
                      for history in self._history],
            'shot_counts': [len(history) for history in self._history],
            'spread': self._spread,
            'shot_slots_s': [[round(t, 2) for t in times] for times in self.slots],
            'paused': bool(self.paused),
            'homing': bool(self.homing),
            'homed': bool(self._homed),
        }
