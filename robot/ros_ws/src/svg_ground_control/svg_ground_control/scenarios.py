"""Nominal high-level policies and conflict scenarios for the CBF swarm.

Ported from ~/drone_soccer (drone_soccer/scenarios.py) and adapted for the
ground controller: scenarios receive plain ``positions`` arrays instead of a
MuJoCo state, and ``initial_positions()`` doubles as the per-drone takeoff
target. The CBF filter projects every nominal velocity onto the safe set, so
a scenario's job is purely to generate interesting conflicts.

Scenarios:

- ``hover``: hold the configured hover positions (the original demo).
- ``random_walk``: each drone holds a fixed-speed velocity and bounces off
  the arena walls -- no goals.
- ``random_goals``: each drone seeks a random goal point and picks a new one
  on arrival.
- ``head_on``: two facing groups fly to swapped goals, re-swapping on arrival
  for perpetual head-on conflicts at the center.
- ``antipodal``: drones on a sphere fly to their antipodes, all crossing the
  center at once.
- ``squeeze``: 3-drone CBF demo -- two "holder" drones goal-track posts
  separated by ``gap_factor * safety_radius`` while the third drone flies
  straight through the gap between them; the holders must yield and return.
- ``goal_sequence``: a scripted, automatically played sequence of goal
  sets (one x,y,z per drone per step, like the goal scenario's formation
  profiles): every drone flies straight at its goal, the sets are laid out
  so the straight lines cross, and the CBF intervenes; the next set plays
  when everyone has arrived and dwelt (or on a timer), looping.
- ``figure_eight``: 3-drone CBF demo -- drones 0 and 1 fly the same
  collision-negligent figure-eight (two touching circles) half a lap apart,
  meeting at the crossing every half period, while the third drone hovers
  or is hand-flown into them; the CBF alone keeps everyone apart.
- ``patrol``: the last drone (the intruder, drawn as a helicopter) flies a
  randomised closed patrol loop and never yields; every other drone shuttles
  along its own route straight through the loop, leaving each end at the
  moment that puts it on the intruder, and the CBF alone steers it around.
- ``adsb_replay`` (adsb_replay.py): the last drone replays a REAL helicopter
  trajectory recorded over ADS-B, scaled into the arena; every other drone is
  shot across its path from random directions, five times slower than the
  helicopter, and has to stay well clear of it (wellclear.py).

Any drone listed in the commander's ``teleop_drones`` has its scenario row
replaced by operator input, so e.g. the squeeze intruder can be hand-flown.

Go-to-goal law (every scenario but ``random_walk``): see trajectory.py. A
drone the commander tracks with a reference point (real drones on the
trajectory output) gets an acceleration-limited velocity profile evaluated at
that reference plus its acceleration as feedforward; a velocity-only drone
gets the stateless braking law at its own position. ``nominal_velocity``
therefore takes the commander's ``references``/``applied``/``dt`` and the
acceleration comes back through ``nominal_acceleration``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np

from svg_ground_control.trajectory import (  # noqa: F401 (seek_velocity re-exported)
    DEFAULT_ACCEL, DEFAULT_SETTLE, DEFAULT_VELOCITY_ONLY_SETTLE, ReferenceTracker,
    seek_velocity)

DEFAULT_DT = 0.05   # s, the commander's control period when none is given


@dataclass(frozen=True)
class Bounds:
    """Axis-aligned arena box the swarm is kept inside.

    Attributes:
        low: shape (3,) minimum corner (m); ``low[2]`` is the floor clearance.
        high: shape (3,) maximum corner (m).
    """

    low: np.ndarray
    high: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return 0.5 * (self.low + self.high)

    @property
    def size(self) -> np.ndarray:
        return self.high - self.low


class Scenario(ABC):
    """A takeoff layout plus a nominal go-where policy for the swarm."""

    def __init__(
        self,
        num_drones: int,
        bounds: Bounds,
        nominal_speed: float,
        rng: np.random.Generator,
        safety_radius: float,
        accel: float = DEFAULT_ACCEL,
        settle_s: float = DEFAULT_SETTLE,
        velocity_only_settle_s: float = DEFAULT_VELOCITY_ONLY_SETTLE,
    ) -> None:
        self.num_drones = int(num_drones)
        self.bounds = bounds
        self.nominal_speed = float(nominal_speed)
        self.rng = rng
        self.safety_radius = float(safety_radius)
        # Go-to-goal law (trajectory.py): accel-limited reference profile for
        # drones the commander tracks with a reference point, stateless
        # braking law with the longer settle for velocity-only drones.
        self.tracker = ReferenceTracker(self.num_drones, accel, settle_s)
        self.velocity_only_settle = float(velocity_only_settle_s)
        self._acceleration = np.zeros((self.num_drones, 3))
        # Desired heading per drone, ENU yaw (rad, CCW from +X). Every
        # scenario keeps the nose on +X; the goal scenario retargets it.
        self._headings = np.zeros(self.num_drones)

    @abstractmethod
    def initial_positions(self) -> np.ndarray:
        """Return shape (N, 3) takeoff targets (non-overlapping, in bounds)."""
        ...

    @abstractmethod
    def nominal_velocity(self, positions: np.ndarray, references=None,
                         applied=None, dt: float = DEFAULT_DT) -> np.ndarray:
        """Return shape (N, 3) nominal (pre-CBF) velocities for this state.

        Args:
            positions: (N, 3) measured drone positions.
            references: (N, 3) the commander's per-drone reference points;
                a row of NaN (or ``None``) means that drone is velocity-only
                and gets the stateless law at its position.
            applied: (N, 3) velocity each reference point moved with since
                the last call (published, post-CBF), for re-attachment.
            dt: control period (s).
        The matching feedforward is in ``nominal_acceleration`` afterwards.
        """
        ...

    def seek(self, positions: np.ndarray, goals: np.ndarray, speeds,
             references=None, applied=None, dt: float = DEFAULT_DT) -> np.ndarray:
        """Go-to-goal velocities for all drones (see ``nominal_velocity``)."""
        positions = np.asarray(positions, dtype=float).reshape(self.num_drones, 3)
        goals = np.asarray(goals, dtype=float).reshape(self.num_drones, 3)
        speeds = np.broadcast_to(np.asarray(speeds, dtype=float).reshape(-1),
                                 (self.num_drones,))
        v = seek_velocity(positions, goals, speeds, self.tracker.accel,
                          self.velocity_only_settle)
        self._acceleration[:] = 0.0
        if references is None:
            return v
        refs = np.asarray(references, dtype=float).reshape(self.num_drones, 3)
        tracked = np.isfinite(refs).all(axis=1)
        if tracked.any():
            # The tracker steps every row; rows without a reference are
            # evaluated at the drone itself and simply not used.
            safe_refs = np.where(tracked[:, None], refs, positions)
            vt, at = self.tracker.step(safe_refs, goals, speeds, dt, applied)
            v[tracked] = vt[tracked]
            self._acceleration[tracked] = at[tracked]
        return v

    @property
    def nominal_acceleration(self) -> np.ndarray:
        """(N, 3) acceleration feedforward matching the last nominal_velocity."""
        return self._acceleration.copy()

    @property
    def headings(self) -> np.ndarray:
        """(N,) desired ENU yaw per drone (rad, CCW from +X); zeros = nose on +X."""
        return self._headings.copy()

    def reset_tracking(self) -> None:
        """Forget reference velocities (mission start / hold hand-overs)."""
        self.tracker.reset()
        self._acceleration[:] = 0.0

    @property
    def goals(self) -> Optional[np.ndarray]:
        """Current per-drone goal points (N, 3) for debugging, or None."""
        return None

    @property
    def cbf_exempt_indices(self) -> list:
        """Drone indices whose commands bypass the CBF while the scenario
        runs (deliberate obstacles — everyone else dodges them)."""
        return []

    @property
    def paths(self) -> list:
        """Reference paths to draw, as a list of (M, 3) polylines (or [])."""
        return []

    def _random_positions(self, min_separation: float) -> np.ndarray:
        """Rejection-sample N takeoff positions ``min_separation`` apart."""
        margin = 0.1 * self.bounds.size
        low = self.bounds.low + margin
        high = self.bounds.high - margin
        positions = np.zeros((self.num_drones, 3))
        for index in range(self.num_drones):
            for _attempt in range(4000):
                candidate = self.rng.uniform(low, high)
                if index == 0 or np.all(
                    np.linalg.norm(positions[:index] - candidate, axis=-1)
                    >= min_separation
                ):
                    positions[index] = candidate
                    break
            else:
                positions[index] = candidate
        return positions


class HoverScenario(Scenario):
    """Hold fixed hover positions (the original N-1 hover + teleop demo)."""

    def __init__(self, *args, hover_positions: np.ndarray, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._targets = np.array(hover_positions, dtype=float).reshape(-1, 3)
        if self._targets.shape[0] != self.num_drones:
            raise ValueError(
                f'hover scenario needs {self.num_drones} hover positions, '
                f'got {self._targets.shape[0]}')

    def initial_positions(self) -> np.ndarray:
        return self._targets.copy()

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        return self.seek(positions, self._targets, self.nominal_speed,
                         references, applied, dt)

    @property
    def goals(self) -> Optional[np.ndarray]:
        return self._targets


class RandomWalkScenario(Scenario):
    """Fixed-speed drift with billiard reflection off the arena walls."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        directions = self.rng.normal(size=(self.num_drones, 3))
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        self._velocities = directions * self.nominal_speed

    def initial_positions(self) -> np.ndarray:
        return self._random_positions(min_separation=2.4 * self.safety_radius)

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        self._acceleration[:] = 0.0
        # Reflect any drone that has reached a wall and is still heading out.
        beyond_low = (positions <= self.bounds.low) & (self._velocities < 0.0)
        beyond_high = (positions >= self.bounds.high) & (self._velocities > 0.0)
        self._velocities[beyond_low | beyond_high] *= -1.0
        return self._velocities.copy()


class RandomGoalsScenario(Scenario):
    """Each drone seeks a random goal and resamples a new one on arrival."""

    _ARRIVAL_RADIUS_M = 0.3

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._positions = self._random_positions(
            min_separation=2.4 * self.safety_radius)
        self._goals = self._sample_goals()

    def _sample_goals(self) -> np.ndarray:
        margin = 0.1 * self.bounds.size
        return self.rng.uniform(
            self.bounds.low + margin,
            self.bounds.high - margin,
            size=(self.num_drones, 3),
        )

    def initial_positions(self) -> np.ndarray:
        return self._positions.copy()

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        reached = (
            np.linalg.norm(positions - self._goals, axis=-1)
            < self._ARRIVAL_RADIUS_M
        )
        if np.any(reached):
            fresh = self._sample_goals()
            self._goals[reached] = fresh[reached]
        return self.seek(positions, self._goals, self.nominal_speed,
                         references, applied, dt)

    @property
    def goals(self) -> Optional[np.ndarray]:
        return self._goals


class HeadOnScenario(Scenario):
    """Two facing rows swap sides, re-swapping on arrival for repeated conflict.

    Drones split into a left group (negative x) and a right group (positive
    x), each stacked along y and z. A small per-drone y offset breaks the
    perfectly-symmetric head-on that would otherwise deadlock the CBF.
    """

    _ARRIVAL_RADIUS_M = 0.4

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        left, right = self._build_rows()
        self._positions = np.concatenate([left, right], axis=0)[: self.num_drones]
        # Each drone's goal is its own slot mirrored across x (the far side).
        self._goals = self._positions.copy()
        self._goals[:, 0] *= -1.0

    def _build_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """Lay each group on a y-z grid against its x wall."""
        left_count = (self.num_drones + 1) // 2
        right_count = self.num_drones // 2
        group_size = max(left_count, right_count, 1)

        columns = int(np.ceil(np.sqrt(group_size)))
        layers = int(np.ceil(group_size / columns))
        y_values = np.linspace(
            self.bounds.low[1] + 0.3, self.bounds.high[1] - 0.3, columns
        )
        if layers == 1:
            z_values = np.array([self.bounds.center[2]])
        else:
            z_values = np.linspace(
                self.bounds.low[2] + 0.5, self.bounds.high[2] - 0.5, layers
            )

        x_left = self.bounds.low[0] + 0.4
        x_right = self.bounds.high[0] - 0.4
        symmetry_break = 0.25

        def grid(count: int, x_wall: float, y_shift: float) -> np.ndarray:
            slots = []
            for k in range(count):
                layer, column = divmod(k, columns)
                slots.append([x_wall, y_values[column] + y_shift, z_values[layer]])
            return np.array(slots)

        left = grid(left_count, x_left, -symmetry_break)
        right = grid(right_count, x_right, symmetry_break)
        return left, right

    def initial_positions(self) -> np.ndarray:
        return self._positions.copy()

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        reached = (
            np.linalg.norm(positions - self._goals, axis=-1)
            < self._ARRIVAL_RADIUS_M
        )
        # Flip x target on arrival so the groups cross back and forth forever.
        self._goals[reached, 0] *= -1.0
        return self.seek(positions, self._goals, self.nominal_speed,
                         references, applied, dt)

    @property
    def goals(self) -> Optional[np.ndarray]:
        return self._goals


class AntipodalScenario(Scenario):
    """Drones on a sphere fly to their antipodes, all crossing the center."""

    _ARRIVAL_RADIUS_M = 0.4

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._center = self.bounds.center
        self._radius = 0.45 * float(np.min(self.bounds.size))
        self._positions = self._fibonacci_sphere()
        self._goals = 2.0 * self._center - self._positions

    def _fibonacci_sphere(self) -> np.ndarray:
        indices = np.arange(self.num_drones) + 0.5
        z = 1.0 - 2.0 * indices / self.num_drones
        radius_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))
        theta = golden_angle * indices
        unit = np.stack(
            [radius_xy * np.cos(theta), radius_xy * np.sin(theta), z], axis=-1)
        return self._center + self._radius * unit

    def initial_positions(self) -> np.ndarray:
        return self._positions.copy()

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        reached = (
            np.linalg.norm(positions - self._goals, axis=-1)
            < self._ARRIVAL_RADIUS_M
        )
        if np.any(reached):
            self._goals[reached] = 2.0 * self._center - self._goals[reached]
        return self.seek(positions, self._goals, self.nominal_speed,
                         references, applied, dt)

    @property
    def goals(self) -> Optional[np.ndarray]:
        return self._goals


class SqueezeScenario(Scenario):
    """3-drone CBF showcase: an intruder squeezes between two holders.

    Drones 0 and 1 ("holders") goal-track two explicitly configured posts.
    Drone 2 (the "intruder") shuttles back and forth between two explicitly
    configured waypoints; place the segment so it passes between the posts.

    The expected behavior: as the intruder approaches, the holders' filtered
    velocities push them apart (their nominal keeps pulling them back to
    their posts), the intruder passes through, and the holders settle back
    onto their posts. For the gap to be impassable without yielding, the
    intruder's path must come closer than ``2 * safety_radius`` to a post.

    The intruder is CBF-EXEMPT by default (``intruder_cbf_exempt``): it is
    the deliberate obstacle, and filtering it makes the filter push it
    *backwards* as it approaches the gap (the pair-constraint gradient
    points away from the holders), so it stalls or retreats instead of
    squeezing through. Exempt, it presses on and the holders alone yield.

    To hand-fly the intruder instead, list it in ``teleop_drones`` -- its
    scenario row is then ignored in favor of operator input.
    """

    def __init__(self, *args, holder_positions: np.ndarray,
                 intruder_waypoints: np.ndarray,
                 intruder_cbf_exempt: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._intruder_cbf_exempt = bool(intruder_cbf_exempt)
        if self.num_drones != 3:
            raise ValueError(
                f'squeeze scenario requires exactly 3 drones, got {self.num_drones}')
        self._holder_posts = np.asarray(
            holder_positions, dtype=float).reshape(2, 3)
        self._intruder_ends = np.asarray(
            intruder_waypoints, dtype=float).reshape(2, 3)
        post_gap = float(np.linalg.norm(
            self._holder_posts[0] - self._holder_posts[1]))
        if post_gap < 2.0 * self.safety_radius:
            raise ValueError(
                f'holder posts are {post_gap:.2f} m apart, inside their own '
                f'2r keep-out ({2 * self.safety_radius:.2f} m) — the holders '
                'could never both reach their posts')
        self._intruder_goal_index = 1  # start by flying toward waypoint B
        self._arrival_radius = 0.3

    @property
    def holder_posts(self) -> np.ndarray:
        return self._holder_posts.copy()

    @property
    def intruder_waypoints(self) -> np.ndarray:
        return self._intruder_ends.copy()

    @property
    def cbf_exempt_indices(self) -> list:
        return [2] if self._intruder_cbf_exempt else []

    def initial_positions(self) -> np.ndarray:
        return np.vstack([self._holder_posts, self._intruder_ends[0]])

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        intruder_goal = self._intruder_ends[self._intruder_goal_index]
        if np.linalg.norm(positions[2] - intruder_goal) < self._arrival_radius:
            self._intruder_goal_index = 1 - self._intruder_goal_index
            intruder_goal = self._intruder_ends[self._intruder_goal_index]
        goals = np.vstack([self._holder_posts, intruder_goal])
        return self.seek(positions, goals, self.nominal_speed,
                         references, applied, dt)

    @property
    def goals(self) -> Optional[np.ndarray]:
        return np.vstack(
            [self._holder_posts, self._intruder_ends[self._intruder_goal_index]])


class GoalSequenceScenario(Scenario):
    """A scripted sequence of goal sets, played automatically.

    ``steps`` is (K, N, 3): K sets of one goal per drone (drone_names order),
    ``step_names`` their labels. All drones are sent to set k at once and fly
    the plain go-to-goal law straight at their goals -- the choreography is
    in the sets (swap ends, rotate a triangle, cross the centre), and the
    CBF alone deconflicts the straight lines. Set k+1 plays when every
    drone has been within ``arrival_m`` of its goal for ``dwell_s`` seconds
    (``advance='arrival'``), or every ``period_s`` seconds (``'timer'``);
    after the last set the sequence wraps (``loop``) or stays on it.

    Validation: every goal inside the arena ``bounds`` and every pair in a
    set at least ``2 * safety_radius`` apart (else the set can never be
    reached by everyone at once). ``next_step`` / ``set_step`` / ``paused``
    are the operator hooks (``/svg/sequence_command``); ``on_step`` is
    called with ``(index, name, goals)`` whenever the set changes. The
    intruder of the other showcases is absent: any drone may be hand-flown
    (``teleop_drones``) and its row is then ignored.
    """

    def __init__(self, *args, steps: np.ndarray, step_names=None,
                 dwell_s: float = 2.0, arrival_m: float = 0.3,
                 loop: bool = True, advance: str = 'arrival',
                 period_s: float = 8.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        steps = np.asarray(steps, dtype=float)
        if steps.ndim != 3 or steps.shape[1:] != (self.num_drones, 3) or steps.shape[0] < 1:
            raise ValueError(
                f'goal_sequence steps must be (K, {self.num_drones}, 3) with K >= 1, '
                f'got {steps.shape}')
        self._steps = steps.copy()
        k = steps.shape[0]
        names = list(step_names) if step_names is not None else [f'step{i}' for i in range(k)]
        if len(names) != k:
            raise ValueError(f'{len(names)} step names for {k} steps')
        self._names = [str(n) for n in names]
        low, high = self.bounds.low, self.bounds.high
        for i, g in enumerate(self._steps):
            outside = np.flatnonzero(np.any((g < low - 1e-9) | (g > high + 1e-9), axis=1))
            if len(outside):
                raise ValueError(
                    f'goal_sequence step "{self._names[i]}": goal of drone index '
                    f'{outside.tolist()} outside the arena {low.tolist()}..{high.tolist()}')
            for a in range(self.num_drones):
                for b in range(a + 1, self.num_drones):
                    dist = float(np.linalg.norm(g[a] - g[b]))
                    if dist < 2.0 * self.safety_radius:
                        raise ValueError(
                            f'goal_sequence step "{self._names[i]}": goals of drone '
                            f'indices {a} and {b} are {dist:.2f} m apart, inside the '
                            f'2r keep-out ({2 * self.safety_radius:.2f} m)')
        if advance not in ('arrival', 'timer'):
            raise ValueError("goal_sequence advance must be 'arrival' or 'timer'")
        self._dwell_s = max(0.0, float(dwell_s))
        self._arrival_m = max(0.0, float(arrival_m))
        self._loop = bool(loop)
        self._advance = advance
        self._period_s = max(0.1, float(period_s))
        self.on_step = None
        self._k = 0
        self._dwell = 0.0
        self._elapsed = 0.0
        self._finished = False
        self.paused = False

    # ---- introspection / operator hooks
    @property
    def num_steps(self) -> int:
        return self._steps.shape[0]

    @property
    def step_index(self) -> int:
        return self._k

    @property
    def step_name(self) -> str:
        return self._names[self._k]

    @property
    def step_names(self) -> list:
        return list(self._names)

    @property
    def finished(self) -> bool:
        return self._finished

    def _enter(self, k: int) -> None:
        self._k = int(k) % self.num_steps
        self._dwell = 0.0
        self._elapsed = 0.0
        if self.on_step is not None:
            self.on_step(self._k, self._names[self._k], self._steps[self._k].copy())

    def next_step(self) -> str:
        """Advance now (wrapping); returns the new step name."""
        self._finished = False
        self._enter(self._k + 1)
        return self.step_name

    def set_step(self, step) -> str:
        """Jump to a step by name or index; returns its name."""
        if isinstance(step, str):
            if step not in self._names:
                raise KeyError(step)
            step = self._names.index(step)
        self._finished = False
        self._enter(int(step))
        return self.step_name

    def initial_positions(self) -> np.ndarray:
        return self._steps[0].copy()

    def reset_tracking(self) -> None:
        """Mission start: play from the first set (= the takeoff layout)."""
        super().reset_tracking()
        self._k = 0
        self._dwell = 0.0
        self._elapsed = 0.0
        self._finished = False

    def _auto_advance(self) -> None:
        if self._k + 1 >= self.num_steps and not self._loop:
            self._finished = True
            return
        self._enter(self._k + 1)

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        positions = np.asarray(positions, dtype=float).reshape(self.num_drones, 3)
        goals = self._steps[self._k]
        if not self.paused and not self._finished:
            if self._advance == 'timer':
                self._elapsed += float(dt)
                if self._elapsed >= self._period_s:
                    self._auto_advance()
            else:
                arrived = np.all(
                    np.linalg.norm(positions - goals, axis=1) < self._arrival_m)
                if arrived:
                    self._dwell += float(dt)
                    if self._dwell >= self._dwell_s:
                        self._auto_advance()
                else:
                    self._dwell = 0.0
        return self.seek(positions, self._steps[self._k], self.nominal_speed,
                         references, applied, dt)

    @property
    def goals(self) -> Optional[np.ndarray]:
        return self._steps[self._k].copy()

    @property
    def paths(self) -> list:
        """The straight lines of the current set, from the previous set's
        goals (where the drones are coming from) to the current goals."""
        prev = self._steps[(self._k - 1) % self.num_steps]
        cur = self._steps[self._k]
        return [np.vstack([prev[i], cur[i]]) for i in range(self.num_drones)]


class FigureEightScenario(Scenario):
    """3-drone CBF showcase: two drones fly the SAME figure-eight, half a lap apart.

    The eight is two circles of radius ``radius`` whose centers lie
    ``center_distance`` apart along the horizontal heading ``axis_deg``
    (0 = +X, 90 = +Y, CCW positive), touching when ``center_distance ==
    2 * radius``, and its plane is rolled about the center line by
    ``tilt_deg`` (0 flat; 30 keeps a 1 m eight in a low room and gives the
    CBF a vertical way out). Path phase ``s`` runs 0..4*pi: lobe A (toward
    -axis) is traversed CCW in-plane for s in [0, 2*pi), then the drone passes
    through the crossing onto lobe B, traversed CW for s in [2*pi, 4*pi), and
    comes back through the crossing -- one smooth figure-eight, both passes
    through the crossing along the lobes' common tangent.

    Drone 0 starts at the far end of lobe A (s = pi), drone 1 at the far end
    of lobe B (s = 3*pi): half the eight apart, so they reach the crossing at
    the same instant every half period and swap lobes there. ``senses``
    gives each drone's direction along the eight: ``[+1, -1]`` (default) has
    the two run the eight in opposite senses -- they leave their far ends
    heading opposite ways and meet HEAD-ON at the crossing; ``[+1, +1]`` has
    them arrive side by side with parallel velocities (a merge).

    ``phase_offset`` is how far along the eight drone 1 runs ahead of drone
    0 once both are moving, as a fraction of one eight (default 0.5 = the
    conflict above). The takeoff points never change -- both always start at
    their far ends, half an eight apart; any other offset is reached by one
    carrot WAITING at its far end at mission start (offset < 0.5: drone 1
    waits ``(0.5 - offset)`` of an eight period, offset > 0.5: drone 0 waits
    ``(offset - 0.5)``). With the SAME sense, 0.25 removes the conflict:
    drone 1 leaves a quarter period late, just as drone 0 comes through the
    crossing, so one drone is at a far end whenever the other is at the
    crossing and the carrots never come closer than the smaller of
    ``2 * radius`` and ``center_distance``. With opposite senses the two run
    the same closed path against each other and meet head-on whatever the
    offset (it only moves where).

    The path is TIME-parametrized (``s = s0 +/- omega * t``, ``omega =
    nominal_speed / radius``): the carrot keeps moving while the CBF pushes a
    drone off the eight, so it is pulled back into the same conflict at the
    next crossing (collision-negligent by design). A lobe drone's nominal is
    the carrot's velocity plus a pull toward it (``track_gain`` per second,
    capped at ``nominal_speed``); the feedforward is the carrot's own
    centripetal acceleration ``v^2/R`` (keep ``nominal_speed`` <=
    sqrt(a_max * R): 2.8 m/s at R = 1 m for a 45-deg airframe). Drone 2 (the
    intruder) hovers at ``intruder_start`` unless it is in ``teleop_drones``;
    it is CBF-EXEMPT by default (the pair alone dodges it), like the squeeze
    intruder.
    """

    def __init__(self, *args, center: np.ndarray, radius: float = 1.0,
                 center_distance: float = 2.0, axis_deg: float = 90.0,
                 tilt_deg: float = 30.0, senses=(1.0, -1.0),
                 track_gain: float = 1.0, phase_offset: float = 0.5,
                 intruder_start: np.ndarray,
                 intruder_cbf_exempt: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.num_drones != 3:
            raise ValueError(
                f'figure_eight scenario requires exactly 3 drones, got {self.num_drones}')
        self._center = np.asarray(center, dtype=float).reshape(3)
        self._radius = float(radius)
        self._gap = float(center_distance)
        if self._radius <= 0.0 or self._gap <= 0.0:
            raise ValueError('figure_eight radius and center_distance must be > 0')
        self._senses = np.sign(np.asarray(senses, dtype=float).reshape(2))
        self._senses[self._senses == 0.0] = 1.0
        self._track_gain = max(0.0, float(track_gain))
        self._intruder_start = np.asarray(intruder_start, dtype=float).reshape(3)
        self._intruder_cbf_exempt = bool(intruder_cbf_exempt)
        axis = np.radians(float(axis_deg))
        tilt = np.radians(float(tilt_deg))
        # In-plane basis: d along the center line (horizontal), n rolled
        # about d by the tilt (n = horizontal normal when tilt = 0).
        self._d = np.array([np.cos(axis), np.sin(axis), 0.0])
        self._n = np.array([-np.sin(axis) * np.cos(tilt),
                            np.cos(axis) * np.cos(tilt), np.sin(tilt)])
        self._centers = np.vstack([self._center - 0.5 * self._gap * self._d,
                                   self._center + 0.5 * self._gap * self._d])
        # Start phases: far end of lobe A (s = pi) and of lobe B (s = 3 pi).
        self._phase0 = np.array([np.pi, 3.0 * np.pi])
        # Running separation other than half an eight: one carrot waits at
        # its far end until the other has advanced this much path phase.
        self._phase_offset = float(phase_offset) % 1.0
        lag = (0.5 - self._phase_offset) * 4.0 * np.pi
        self._wait = np.array([max(0.0, -lag), max(0.0, lag)])
        self._t = 0.0
        self._omega = self.nominal_speed / self._radius

    # ---- geometry
    @property
    def centers(self) -> np.ndarray:
        return self._centers.copy()

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def phase_offset(self) -> float:
        """How far drone 1 runs ahead of drone 0 (fraction of an eight)."""
        return self._phase_offset

    @property
    def waiting(self) -> np.ndarray:
        """Per lobe drone: True while its carrot still waits at its far end."""
        return self._omega * self._t < self._wait

    @property
    def touching_point(self) -> np.ndarray:
        """Midpoint of the center line (the crossing when the circles touch)."""
        return self._center.copy()

    def eight_point(self, s: float) -> np.ndarray:
        """Point of the eight at path phase ``s`` (rad, 0..4 pi, 0 = crossing)."""
        return self._carrot(s, 1.0)[0]

    def _carrot(self, s: float, sense: float):
        """Position, velocity, acceleration at path phase ``s`` for a drone
        moving along the eight in ``sense`` (+1: increasing s)."""
        s = float(s) % (4.0 * np.pi)
        if s < 2.0 * np.pi:            # lobe A, CCW in-plane: angle from +d
            lobe, phi, dphi = 0, s, 1.0
        else:                          # lobe B, CW in-plane: angle from +d
            lobe, phi, dphi = 1, 3.0 * np.pi - s, -1.0
        radial = np.cos(phi) * self._d + np.sin(phi) * self._n
        tangent = -np.sin(phi) * self._d + np.cos(phi) * self._n
        pos = self._centers[lobe] + self._radius * radial
        vel = sense * dphi * self._omega * self._radius * tangent
        acc = -self._omega * self._omega * self._radius * radial
        return pos, vel, acc

    def lobe_of(self, s: float) -> int:
        """0 while on lobe A, 1 on lobe B."""
        return 0 if (float(s) % (4.0 * np.pi)) < 2.0 * np.pi else 1

    @property
    def phases(self) -> np.ndarray:
        """Current path phase of the two lobe drones' carrots (rad, 0..4 pi)."""
        advance = np.maximum(0.0, self._omega * self._t - self._wait)
        return (self._phase0 + self._senses * advance) % (4.0 * np.pi)

    @property
    def cbf_exempt_indices(self) -> list:
        return [2] if self._intruder_cbf_exempt else []

    @property
    def paths(self) -> list:
        s = np.linspace(0.0, 4.0 * np.pi, 145)
        return [np.array([self.eight_point(v) for v in s])]

    def initial_positions(self) -> np.ndarray:
        return np.vstack([self.eight_point(self._phase0[0]),
                          self.eight_point(self._phase0[1]),
                          self._intruder_start])

    def reset_tracking(self) -> None:
        """Mission start: the carrots restart at the far ends (= the takeoff
        points), so the first meeting is half a lobe in."""
        super().reset_tracking()
        self._t = 0.0

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        positions = np.asarray(positions, dtype=float).reshape(self.num_drones, 3)
        self._omega = self.nominal_speed / self._radius   # live speed changes
        self._t += float(dt)
        refs = None
        if references is not None:
            refs = np.asarray(references, dtype=float).reshape(self.num_drones, 3)
        v = np.zeros((self.num_drones, 3))
        self._acceleration[:] = 0.0
        goals = np.zeros((self.num_drones, 3))
        phases = self.phases
        waiting = self.waiting
        for i in (0, 1):
            pos, vel, acc = self._carrot(phases[i], self._senses[i])
            if waiting[i]:             # carrot parked at the far end
                vel = np.zeros(3)
                acc = np.zeros(3)
            goals[i] = pos
            tracked = refs is not None and bool(np.isfinite(refs[i]).all())
            at = refs[i] if tracked else positions[i]
            pull = self._track_gain * (pos - at)
            pull_norm = float(np.linalg.norm(pull))
            if pull_norm > self.nominal_speed > 0.0:
                pull *= self.nominal_speed / pull_norm
            v[i] = vel + pull
            if tracked:
                self._acceleration[i] = acc
        # The intruder holds its start (a teleop intruder's row is ignored).
        goals[2] = self._intruder_start
        v[2] = seek_velocity(positions[2][None], self._intruder_start[None],
                             self.nominal_speed, self.tracker.accel,
                             self.velocity_only_settle)[0]
        self._goals = goals
        return v

    @property
    def goals(self) -> Optional[np.ndarray]:
        goals = getattr(self, '_goals', None)
        if goals is None:
            return self.initial_positions()
        return goals


def _catmull_rom(p0, p1, p2, p3, u: float):
    """Uniform Catmull-Rom segment p1 -> p2 at ``u`` in [0, 1]: position and
    the first and second derivatives with respect to ``u``."""
    a = 2.0 * p1
    b = p2 - p0
    c = 2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3
    d = -p0 + 3.0 * p1 - 3.0 * p2 + p3
    pos = 0.5 * (a + b * u + c * u * u + d * u * u * u)
    du = 0.5 * (b + 2.0 * c * u + 3.0 * d * u * u)
    ddu = 0.5 * (2.0 * c + 6.0 * d * u)
    return pos, du, ddu


class PatrolScenario(Scenario):
    """Intruder on a randomised patrol loop, CBF avoiders crossing it.

    The LAST drone is the intruder (drawn as a helicopter by the commander's
    ``helicopter_drones``): it flies a smooth closed patrol loop through
    ``waypoints`` (K >= 3 points, ENU), each one moved by a random offset of
    up to ``jitter`` (m per axis) drawn from the scenario seed -- so the loop
    "looks random", differs from run to run with the seed and, with
    ``rejitter_each_lap``, from lap to lap within a run. The loop is one
    Catmull-Rom spline through the (endless) sequence of jittered waypoints,
    flown at ``intruder_speed`` and slowed in tight bends so the centripetal
    acceleration stays below ``lateral_accel``. Like the figure-eight it is
    TIME-parametrized: the carrot keeps moving, the drone is pulled onto it
    with ``track_gain`` (pull capped at the cruise speed), and a tracked
    (trajectory-output) drone gets the carrot's centripetal acceleration as
    feedforward. With ``face_path`` its heading follows the direction of
    travel. The intruder is CBF-EXEMPT by default: it never yields.

    Every other drone is an AVOIDER flying its own route (``avoider_routes``,
    (N-1, K, 3): ``route_points`` = K waypoints A, B, C..., it takes off at
    A) with the plain go-to-goal law, straight through the patrol loop.
    ``route_mode='shuttle'`` goes A, B, ..., K and back the same way (K = 2,
    the default, is the plain A <-> B lane); ``'loop'`` goes round the
    circuit A, B, ..., K, A. With
    ``intercept`` an avoider waiting at an end leaves at the moment that puts
    it ON the intruder: each tick it predicts the intruder along the loop and
    itself along its route and goes when the two would pass within
    ``intercept_miss_m`` (in the horizontal plane and within
    ``intercept_miss_z_m`` in height when that is set, for patrols and routes
    that change altitude) -- of the intruder itself, or with
    ``intercept_behind_s`` of the point it passed that many seconds earlier.
    Aimed dead on, the avoider arrives in FRONT of an obstacle that never
    yields and is pushed along ahead of it for metres (the min-norm filter has
    no reason to step aside); aimed ~1 s behind, it meets the intruder's
    flank, is turned behind it and is through in a short dodge. It waits at
    least ``dwell_s`` and at most
    ``max_wait_s`` (then it goes anyway), so every leg is a conflict the CBF
    alone resolves -- the avoider is pushed around the intruder and carries
    on to the far end. ``intercept=False`` is a plain shuttle with a dwell.

    Operator hooks: ``paused`` freezes the carrot and keeps avoiders at
    their ends; ``reseed(seed)`` draws a new loop from the next lap on;
    ``go_home()`` ends the patrol -- every drone flies back to its takeoff
    point (the CBF still on, the intruder still not yielding) and ``homed``
    turns true once all are there, so a landing comes down where it went up.
    """

    _SAMPLES_PER_SEGMENT = 12
    _PREDICT_DT = 0.1

    def __init__(self, *args, waypoints: np.ndarray, avoider_routes: np.ndarray,
                 jitter=(0.6, 0.6, 0.15), intruder_speed: Optional[float] = None,
                 rejitter_each_lap: bool = True, lateral_accel: float = 1.5,
                 track_gain: float = 1.0, face_path: bool = True,
                 dwell_s: float = 1.5, max_wait_s: float = 12.0,
                 arrival_m: float = 0.3, intercept: bool = True,
                 intercept_miss_m: float = 0.35, intercept_behind_s: float = 0.0,
                 response_lag_s: float = 0.4, route_points: int = 2,
                 route_mode: str = 'shuttle', intercept_miss_z_m: float = 0.0,
                 intercept_min_crossing_deg: float = 0.0,
                 intruder_cbf_exempt: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.num_drones < 2:
            raise ValueError(
                f'patrol scenario needs at least 2 drones, got {self.num_drones}')
        self._n_avoid = self.num_drones - 1
        self._base = np.asarray(waypoints, dtype=float).reshape(-1, 3)
        if self._base.shape[0] < 3:
            raise ValueError(
                f'patrol needs at least 3 waypoints, got {self._base.shape[0]}')
        routes = np.asarray(avoider_routes, dtype=float)
        self._route_points = int(route_points)
        if self._route_points < 2:
            raise ValueError(f'patrol route_points must be >= 2, got {route_points}')
        if route_mode not in ('shuttle', 'loop'):
            raise ValueError("patrol route_mode must be 'shuttle' or 'loop'")
        self._route_mode = route_mode
        if routes.size != self._n_avoid * self._route_points * 3:
            raise ValueError(
                f'patrol avoider_routes needs {self._n_avoid * self._route_points * 3} '
                f'values ({self._route_points} waypoints x,y,z per avoider), '
                f'got {routes.size}')
        self._routes = routes.reshape(self._n_avoid, self._route_points, 3).copy()
        low, high = self.bounds.low, self.bounds.high
        for label, pts in (('waypoint', self._base),
                           ('avoider route end', self._routes.reshape(-1, 3))):
            outside = np.flatnonzero(
                np.any((pts < low - 1e-9) | (pts > high + 1e-9), axis=1))
            if len(outside):
                raise ValueError(
                    f'patrol {label} {outside.tolist()} outside the arena '
                    f'{low.tolist()}..{high.tolist()}')
        self._jitter = np.broadcast_to(
            np.abs(np.asarray(jitter, dtype=float).reshape(-1)), (3,)).copy()
        self._intruder_speed = (None if intruder_speed is None
                                or float(intruder_speed) <= 0.0
                                else float(intruder_speed))
        self._rejitter = bool(rejitter_each_lap)
        self._lateral_accel = max(1e-3, float(lateral_accel))
        self._track_gain = max(0.0, float(track_gain))
        self._face_path = bool(face_path)
        self._dwell_s = max(0.0, float(dwell_s))
        self._max_wait_s = max(self._dwell_s, float(max_wait_s))
        self._arrival_m = max(0.0, float(arrival_m))
        self._intercept = bool(intercept)
        self._miss_m = max(0.0, float(intercept_miss_m))
        self._behind_s = float(intercept_behind_s)
        # > 0: the miss is judged in the horizontal plane, with the two no
        # further apart in height than this -- for patrols and routes that
        # change altitude, where a 3-D near-miss almost never lines up but a
        # crossing 0.5 m above or below is every bit a conflict (keep-out
        # sphere 2r). 0: the plain 3-D distance.
        self._miss_z = max(0.0, float(intercept_miss_z_m))
        # Only time a departure onto a genuine CROSSING: the avoider's leg and
        # the intruder's direction of travel at the meeting point at least
        # this far from parallel (and from head-on). Aimed just behind an
        # intruder it is flying alongside, an avoider does not cross behind
        # it -- it tailgates it, pressing on the keep-out from the rear
        # (sim: 0.81-1.05 m passes on every such leg of a circuit that runs
        # along the patrol). Checked wherever the leg is predicted to come
        # within 1.3 x the keep-out of the intruder; a leg that fails is not
        # left on the max_wait_s timeout either, until twice that. 0 = any
        # geometry.
        self._min_crossing = float(np.radians(np.clip(intercept_min_crossing_deg, 0.0, 89.0)))
        self._vetoed = False     # the last prediction ran along the intruder
        self._response_lag = max(0.0, float(response_lag_s))
        self._intruder_cbf_exempt = bool(intruder_cbf_exempt)
        self.paused = False
        self.homing = False
        self._homed = False
        self.on_departure = None     # callback(avoider index, goal, reason)

        # Control points of the endless spline: ctrl(k) = base[k mod K] + a
        # jitter that is a pure function of (seed, k) -- of (seed, k mod K)
        # on the first lap and without rejitter_each_lap -- clamped into the
        # arena. A seed therefore always gives the same loop, however far
        # ahead the intercept prediction happens to look.
        self._ctrl = {}
        self._entropy = int(self.rng.integers(0, 2 ** 31 - 1))
        self._seg = 0            # carrot is between ctrl(seg) and ctrl(seg + 1)
        self._u = 0.0
        self._path_cache = (None, None)
        layout = self.initial_positions()
        for a in range(self.num_drones):
            for b in range(a + 1, self.num_drones):
                dist = float(np.linalg.norm(layout[a] - layout[b]))
                if dist < 2.0 * self.safety_radius:
                    raise ValueError(
                        f'patrol takeoff points of drone indices {a} and {b} are '
                        f'{dist:.2f} m apart, inside the 2r keep-out '
                        f'({2 * self.safety_radius:.2f} m)')
        self._reset_avoiders()
        self._intruder_goal = self._point(0)
        self._encounters = 0

    # ---- the patrol loop
    def _point(self, k: int) -> np.ndarray:
        """Control point ``k`` of the endless loop (k >= -1)."""
        if k not in self._ctrl:
            count = self._base.shape[0]
            # First lap (and the point before the start): one fixed draw per
            # waypoint, so the takeoff point is ctrl(0) for good.
            key = [self._entropy, 1, k] if self._rejitter and k >= count \
                else [self._entropy, 0, k % count]
            offset = np.random.default_rng(key).uniform(-1.0, 1.0, size=3)
            p = self._base[k % count] + offset * self._jitter
            self._ctrl[k] = np.clip(p, self.bounds.low, self.bounds.high)
            for old in [key for key in self._ctrl if key < k - 4 * count - 8]:
                del self._ctrl[old]
        return self._ctrl[k]

    def _eval(self, seg: int, u: float):
        return _catmull_rom(self._point(seg - 1), self._point(seg),
                            self._point(seg + 1), self._point(seg + 2), u)

    @property
    def cruise_speed(self) -> float:
        """The intruder's speed along the loop (m/s)."""
        return (self._intruder_speed if self._intruder_speed is not None
                else self.nominal_speed)

    def _carrot(self, seg: int, u: float):
        """Position, velocity and centripetal acceleration of the carrot."""
        pos, du, ddu = self._eval(seg, u)
        norm = float(np.linalg.norm(du))
        if norm < 1e-9:
            return pos, np.zeros(3), np.zeros(3), 0.0
        tangent = du / norm
        normal = (ddu - np.dot(ddu, tangent) * tangent) / (norm * norm)
        curvature = float(np.linalg.norm(normal))
        speed = self.cruise_speed
        if curvature > 1e-9:
            speed = min(speed, float(np.sqrt(self._lateral_accel / curvature)))
        return pos, speed * tangent, speed * speed * normal, speed

    def _advance(self, seg: int, u: float, dt: float):
        """Move the carrot ``dt`` seconds along the loop (midpoint rule)."""
        for _ in range(2):
            h = 0.5 * dt
            _, du, _ = self._eval(seg, u)
            speed = self._carrot(seg, u)[3]
            norm = max(float(np.linalg.norm(du)), 1e-6)
            u += speed * h / norm
            while u >= 1.0:
                u -= 1.0
                seg += 1
        return seg, u

    @property
    def lap(self) -> int:
        return self._seg // self._base.shape[0]

    @property
    def carrot(self) -> np.ndarray:
        """Where the intruder is supposed to be right now."""
        return self._carrot(self._seg, self._u)[0]

    def loop_points(self, laps: float = 1.0) -> np.ndarray:
        """The loop from one waypoint behind the carrot to ``laps`` ahead."""
        count = self._base.shape[0]
        first, last = self._seg - 1, self._seg + int(round(laps * count))
        u = np.linspace(0.0, 1.0, self._SAMPLES_PER_SEGMENT, endpoint=False)
        pts = [self._eval(s, v)[0] for s in range(max(first, 0), last) for v in u]
        pts.append(self._eval(last, 0.0)[0])
        return np.array(pts)

    def reseed(self, seed: int) -> None:
        """New random loop from the points not yet drawn (the next lap on)."""
        self.rng = np.random.default_rng(int(seed))
        self._entropy = int(self.rng.integers(0, 2 ** 31 - 1))
        for key in [k for k in self._ctrl if k > self._seg + 2]:
            del self._ctrl[key]
        self._path_cache = (None, None)

    # ---- avoiders
    def _reset_avoiders(self) -> None:
        self._end = np.zeros(self._n_avoid, dtype=int)    # waypoint it is at / going to
        self._dir = np.ones(self._n_avoid, dtype=int)     # shuttle: +1 outbound, -1 back
        self._waiting = np.ones(self._n_avoid, dtype=bool)
        # Ready to go at once: the first leg leaves on the first intercept.
        self._wait_t = np.full(self._n_avoid, self._dwell_s)

    @property
    def avoider_routes(self) -> np.ndarray:
        """(N-1, K, 3) route waypoints."""
        return self._routes.copy()

    @property
    def route_mode(self) -> str:
        return self._route_mode

    def _next_waypoint(self, i: int):
        """(index, direction) of the waypoint avoider ``i`` flies to next."""
        k = self._route_points
        if self._route_mode == 'loop':
            return (int(self._end[i]) + 1) % k, 1
        direction = int(self._dir[i])
        if not 0 <= int(self._end[i]) + direction < k:
            direction = -direction
        return int(self._end[i]) + direction, direction

    @property
    def waiting(self) -> np.ndarray:
        """(N-1,) True while an avoider is parked at a route end."""
        return self._waiting.copy()

    @property
    def encounters(self) -> int:
        """Departures timed onto the intruder so far."""
        return self._encounters

    def _predicted_miss(self, start: np.ndarray, goal: np.ndarray,
                        intruder: np.ndarray) -> float:
        """Closest the avoider would pass to the intruder if it left now.

        The avoider is modelled at cruise speed after ``response_lag_s`` plus
        its ramp ``v / 2a``; the intruder as the carrot delayed by however
        far the drone currently trails it.
        """
        speed = max(self.nominal_speed, 1e-3)
        leg = goal - start
        length = float(np.linalg.norm(leg))
        if length < 1e-6:
            return np.inf
        delay = self._response_lag + speed / (2.0 * max(self.tracker.accel, 1e-3))
        horizon = delay + length / speed
        dt = self._PREDICT_DT
        steps = int(np.ceil(horizon / dt)) + 1
        trail = float(np.linalg.norm(self.carrot - intruder))
        # Aim at where the intruder WAS intercept_behind_s ago: the avoider
        # then reaches the crossing that much after it (negative: before).
        shift = int(round((trail / max(self.cruise_speed, 1e-3) + self._behind_s) / dt))
        seg, u = self._seg, self._u
        carrots = [self._carrot(seg, u)[0]]
        for _ in range(steps):
            seg, u = self._advance(seg, u, dt)
            carrots.append(self._carrot(seg, u)[0])
        best = np.inf
        near = []                                  # carrot samples it comes close to
        close = 1.3 * 2.0 * self.safety_radius
        for k in range(steps + 1):
            travelled = min(length, speed * max(0.0, k * dt - delay))
            if travelled >= length:
                break
            mine = start + leg * (travelled / length)
            index = min(max(0, k - shift), steps)
            theirs = carrots[index] if k >= shift else intruder
            gap = float(np.linalg.norm(mine - theirs))
            if gap < close:
                near.append(index)
            if self._miss_z > 0.0:
                if abs(float(mine[2] - theirs[2])) >= self._miss_z:
                    continue
                best = min(best, float(np.linalg.norm(mine[:2] - theirs[:2])))
            else:
                best = min(best, gap)
        self._vetoed = False
        if self._min_crossing > 0.0:
            # Any stretch of the leg flown close to the intruder must cross
            # its path, not run along it (or straight at it).
            mine_dir = leg[:2] / max(float(np.linalg.norm(leg[:2])), 1e-9)
            for index in near:
                heading = (carrots[min(index + 1, steps)] - carrots[max(index - 1, 0)])[:2]
                size = float(np.linalg.norm(heading))
                if size < 1e-9:
                    continue
                angle = float(np.arccos(np.clip(heading @ mine_dir / size, -1.0, 1.0)))
                if not self._min_crossing <= angle <= np.pi - self._min_crossing:
                    self._vetoed = True
                    return np.inf
        return best

    # ---- Scenario interface
    @property
    def cbf_exempt_indices(self) -> list:
        return [self.num_drones - 1] if self._intruder_cbf_exempt else []

    def initial_positions(self) -> np.ndarray:
        return np.vstack([self._routes[:, 0, :], self._point(0)])

    def reset_tracking(self) -> None:
        """Mission start: the carrot restarts at the takeoff point, the
        avoiders are parked at their A ends, ready for the first intercept."""
        super().reset_tracking()
        self._seg, self._u = 0, 0.0
        self._reset_avoiders()
        self._encounters = 0
        self.paused = False
        self.homing = False
        self._homed = False

    def go_home(self) -> None:
        """End the patrol: everyone back to its takeoff point (see ``homed``)."""
        self.homing = True
        self._homed = False

    @property
    def homed(self) -> bool:
        """True once ``go_home`` has every drone within ``arrival_m`` of its
        takeoff point."""
        return self._homed

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        positions = np.asarray(positions, dtype=float).reshape(self.num_drones, 3)
        intruder = self.num_drones - 1
        refs = None
        if references is not None:
            refs = np.asarray(references, dtype=float).reshape(self.num_drones, 3)

        if self.homing:
            home = self.initial_positions()
            speeds = np.full(self.num_drones, self.nominal_speed)
            speeds[intruder] = self.cruise_speed
            self._homed = bool(np.all(
                np.linalg.norm(positions - home, axis=1) < self._arrival_m))
            self._goals = home
            self._intruder_goal = home[intruder]
            return self.seek(positions, home, speeds, references, applied, dt)

        if not self.paused:
            self._seg, self._u = self._advance(self._seg, self._u, float(dt))
        carrot, carrot_vel, carrot_acc, _ = self._carrot(self._seg, self._u)
        if self.paused:
            carrot_vel = np.zeros(3)
            carrot_acc = np.zeros(3)

        # Avoiders: arrive -> wait -> leave on an intercept (or the timeout).
        goals = np.zeros((self.num_drones, 3))
        for i in range(self._n_avoid):
            goal = self._routes[i, self._end[i]]
            if not self._waiting[i]:
                if np.linalg.norm(positions[i] - goal) < self._arrival_m:
                    self._waiting[i] = True
                    self._wait_t[i] = 0.0
            elif not self.paused:
                self._wait_t[i] += float(dt)
                following, direction = self._next_waypoint(i)
                other = self._routes[i, following]
                reason = None
                if self._wait_t[i] >= self._dwell_s:
                    if not self._intercept:
                        reason = 'dwell'
                    elif self._predicted_miss(positions[i], other,
                                              positions[intruder]) < self._miss_m:
                        reason = 'intercept'
                        self._encounters += 1
                    elif self._wait_t[i] >= self._max_wait_s and (
                            not self._vetoed
                            or self._wait_t[i] >= 2.0 * self._max_wait_s):
                        # Out of patience -- but not into a predicted
                        # tailgate (min crossing angle), unless that has
                        # lasted twice as long.
                        reason = 'timeout'
                if reason is not None:
                    self._end[i], self._dir[i] = following, direction
                    self._waiting[i] = False
                    goal = self._routes[i, self._end[i]]
                    if self.on_departure is not None:
                        self.on_departure(i, goal.copy(), reason)
            goals[i] = goal
        goals[intruder] = carrot
        self._intruder_goal = carrot

        v = self.seek(positions, goals, self.nominal_speed, references, applied, dt)

        # The intruder: carrot velocity plus a pull onto the carrot.
        tracked = refs is not None and bool(np.isfinite(refs[intruder]).all())
        at = refs[intruder] if tracked else positions[intruder]
        pull = self._track_gain * (carrot - at)
        pull_norm = float(np.linalg.norm(pull))
        cap = self.cruise_speed
        if pull_norm > cap > 0.0:
            pull *= cap / pull_norm
        v[intruder] = carrot_vel + pull
        self._acceleration[intruder] = carrot_acc if tracked else 0.0
        if self._face_path and float(np.linalg.norm(carrot_vel[:2])) > 1e-3:
            self._headings[intruder] = float(np.arctan2(carrot_vel[1], carrot_vel[0]))
        self._goals = goals
        return v

    @property
    def goals(self) -> Optional[np.ndarray]:
        goals = getattr(self, '_goals', None)
        if goals is None:
            return self.initial_positions()
        return goals

    @property
    def paths(self) -> list:
        """The patrol loop around the carrot, then one line per avoider route."""
        key = (self._seg, len(self._ctrl))
        if self._path_cache[0] != key:
            self._path_cache = (key, self.loop_points())
        closed = self._route_mode == 'loop' and self._route_points > 2
        return [self._path_cache[1]] + [
            np.vstack([route, route[:1]]) if closed else route.copy()
            for route in self._routes]

    @property
    def info(self) -> dict:
        """Run facts for the commander's status snapshot (and the plots)."""
        return {
            'intruder_index': self.num_drones - 1,
            'lap': int(self.lap),
            'encounters': int(self._encounters),
            'waiting': [bool(w) for w in self._waiting],
            'intruder_speed_mps': float(self.cruise_speed),
            'avoider_routes': self._routes.round(3).tolist(),
            'route_mode': self._route_mode,
            'paused': bool(self.paused),
            'homing': bool(self.homing),
            'homed': bool(self._homed),
        }


class GoalScenario(Scenario):
    """Each drone seeks a per-drone goal that can be retargeted live.

    Goals default to the configured takeoff layout (``initial_goals``, from
    ``hover_positions``); the commander updates them from
    ``/svg/{name}/goal_command`` while flying, and per-drone speed from
    ``/svg/{name}/speed_command`` (defaults to ``nominal_speed``). All
    goal-tracking drones are CBF-filtered, so commanding two of them at each
    other just makes them dodge. This backs the single- and multi-drone
    tracking tests.
    """

    # The speed setting is a cruise cap: the drone reaches it only if the
    # goal is farther than stopping_distance(speed, accel, settle) — see
    # trajectory.py — and brakes at goal_accel_mps2 from there.

    def __init__(self, *args, initial_goals: np.ndarray, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # np.array (not asarray): set_goal writes in place and must never
        # alias the caller's array.
        self._goals = np.array(
            initial_goals, dtype=float).reshape(self.num_drones, 3)
        self._speeds = np.full(self.num_drones, self.nominal_speed)

    def set_goal(self, index: int, point: np.ndarray, yaw: float = 0.0) -> None:
        """Retarget one drone: world point and ENU yaw (rad; 0 = nose on +X)."""
        self._goals[index] = np.asarray(point, dtype=float)
        self._headings[index] = float(yaw)

    def set_speed(self, index: int, speed: float) -> None:
        self._speeds[index] = max(0.0, float(speed))

    def set_all_speeds(self, speed: float) -> None:
        """New default for every drone (a live ``scenario_speed_mps`` change)."""
        self.nominal_speed = max(0.0, float(speed))
        self._speeds[:] = self.nominal_speed

    @property
    def speeds(self) -> np.ndarray:
        return self._speeds.copy()

    def initial_positions(self) -> np.ndarray:
        return self._goals.copy()

    def nominal_velocity(self, positions, references=None, applied=None,
                         dt: float = DEFAULT_DT) -> np.ndarray:
        return self.seek(positions, self._goals, self._speeds,
                         references, applied, dt)

    @property
    def goals(self) -> Optional[np.ndarray]:
        return self._goals


_SCENARIOS = {
    'hover': HoverScenario,
    'goal': GoalScenario,
    'random_walk': RandomWalkScenario,
    'random_goals': RandomGoalsScenario,
    'head_on': HeadOnScenario,
    'antipodal': AntipodalScenario,
    'squeeze': SqueezeScenario,
    'figure_eight': FigureEightScenario,
    'goal_sequence': GoalSequenceScenario,
    'patrol': PatrolScenario,
}


def _adsb_replay(*args, **kwargs):
    # Imported on use: adsb_replay.py builds on this module.
    from svg_ground_control.adsb_replay import AdsbReplayScenario
    return AdsbReplayScenario(*args, **kwargs)


_SCENARIOS['adsb_replay'] = _adsb_replay


def make_scenario(
    name: str,
    num_drones: int,
    nominal_speed: float,
    bounds: Bounds,
    safety_radius: float,
    seed: int = 7,
    **kwargs,
) -> Scenario:
    """Construct a scenario by name.

    Args:
        name: one of ``hover``, ``random_walk``, ``random_goals``, ``head_on``,
            ``antipodal``, ``squeeze``, ``figure_eight``, ``goal_sequence``,
            ``patrol``, ``adsb_replay``.
        num_drones: number of drones (scenario rows match drone_names order).
        nominal_speed: nominal flight speed (m/s).
        bounds: arena box.
        safety_radius: CBF safety radius r (m), used for spacing decisions.
        seed: RNG seed for the randomized scenarios.
        **kwargs: scenario-specific options (``hover_positions`` for hover,
            ``initial_goals`` for goal, ``holder_positions`` /
            ``intruder_waypoints`` for squeeze, ``center`` / ``radius`` /
            ``center_distance`` / ``axis_deg`` / ``tilt_deg`` /
            ``senses`` / ``track_gain`` / ``phase_offset`` /
            ``intruder_start`` for
            figure_eight, ``steps`` / ``step_names`` / ``dwell_s`` /
            ``arrival_m`` / ``loop`` / ``advance`` / ``period_s`` for
            goal_sequence, ``waypoints`` / ``avoider_routes`` / ``jitter`` /
            ``intruder_speed`` / ``intercept`` ... for patrol) and the
            go-to-goal law's
            ``accel`` (m/s^2), ``settle_s`` and ``velocity_only_settle_s``
            (s) — see trajectory.py.

    Raises:
        ValueError: if ``name`` is unknown.
    """
    if name not in _SCENARIOS:
        raise ValueError(
            f'unknown scenario {name!r}; choose from {sorted(_SCENARIOS)}')
    return _SCENARIOS[name](
        num_drones, bounds, nominal_speed, np.random.default_rng(seed),
        safety_radius, **kwargs)
