"""Well-clear barrier against a fast, non-cooperative intruder (3D).

The pairwise sphere of cbf_filter.py is the right keep-out between drones of
similar speed. It is the wrong one against a helicopter several times faster
than the drones that have to avoid it:

* the protected volume is not a sphere but a flat CYLINDER -- "well clear" is
  ``radius`` horizontally OR ``half_height`` vertically (here 1000 ft / 500 ft
  at the replay scale);
* a keep-out that only knows where the helicopter IS asks a drone in its way
  to run ahead of it, which a drone five times slower loses every time. The
  drone has to react to where the helicopter WILL be, and get out sideways
  (or down).

Barrier. Let ``c(s)`` be the intruder's predicted position ``s`` seconds
ahead (constant speed, constant turn rate, constant climb rate from its
current velocity -- what an ADS-B receiver would know), and ``G`` the gauge
of the cylinder, smoothed and inflated so that ``G >= 1`` implies being
outside it::

    G(q) = ((rho / a)^p + (|q_z| / b)^p)^(1/p),   a = k R,  b = k H,  k = 2^(1/p)

    h(p) = min over 0 <= s <= T of  [ a G(p - c(s)) + v_e s ]  -  a,   v_e = a / T

``h >= 0`` reads: for every moment ``s`` of the next ``T`` seconds the drone
is no deeper than ``v_e s`` inside the cylinder the helicopter will occupy
then -- i.e. flying out at ``v_e`` it is clear by the time the helicopter
arrives. The keep-out is the cylinder itself at the helicopter (s = 0) and
tapers to a point ``T`` seconds ahead of it: a cone, like a bow wave, whose
flanks push a drone out SIDEWAYS (and down) instead of forward. ``T`` is the
look-ahead; pick it so that ``v_e = a / T`` is comfortably below the drones'
speed cap. ``T = 0`` degenerates to the plain moving cylinder.

The time derivative of ``h`` for a fixed drone is ``-v_e`` while the
minimiser is ahead of the helicopter (the arrival time counts down) and
``-grad . c'(0)`` at the helicopter itself, so ``h_dot + alpha h >= 0`` is
affine in the drone's velocity and drops into the pairwise solver of
cbf_filter.py as one more row with the intruder as the fixed member.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from svg_ground_control.cbf_filter import (
    CBFResult, PairwiseConstraints, build_collision_constraints, solve_safe_commands)


@dataclass(frozen=True)
class WellClear:
    """The protected volume around an intruder and how far ahead it reaches.

    Attributes:
        radius: horizontal well-clear distance R (m).
        half_height: vertical well-clear distance H (m).
        lookahead_s: T, how far ahead of the intruder the keep-out reaches
            (s); 0 = only the cylinder where the intruder is now.
        alpha: class-K gain of the barrier (1/s); lower = yield earlier.
        power: p of the smoothed cylinder; higher = squarer corners.
        samples: prediction points along the look-ahead.
        floor, ceiling: the altitude band (m) the avoiders are confined to.
            Getting clear vertically only works if there is room for it:
            below an intruder at height z only when ``z - b >= floor``. Where
            there is not, the vertical term is faded out of the barrier (over
            ``band_margin`` x b), which leaves the horizontal distance as
            the only way out -- otherwise the gradient sends a drone diving
            under a low helicopter into a floor it cannot go through.
    """

    radius: float
    half_height: float
    lookahead_s: float = 0.0
    alpha: float = 1.0
    power: float = 6.0
    samples: int = 32
    floor: float = -np.inf
    ceiling: float = np.inf
    band_margin: float = 0.25

    @property
    def inflation(self) -> float:
        """k: the smooth shape is this much larger than the cylinder on its
        axes, so that it contains the cylinder's corners."""
        return float(2.0 ** (1.0 / self.power))

    @property
    def a(self) -> float:
        return self.inflation * self.radius

    @property
    def b(self) -> float:
        return self.inflation * self.half_height

    @property
    def exit_speed(self) -> float:
        """v_e: the speed (m/s, horizontal) a drone on the keep-out's flank
        is asked to leave with; 0 without look-ahead."""
        return self.a / self.lookahead_s if self.lookahead_s > 1e-6 else 0.0


def inside_cylinder(offset: np.ndarray, radius: float, half_height: float):
    """Whether ``offset`` (drone minus intruder, (..., 3)) violates well clear."""
    offset = np.asarray(offset, dtype=float)
    return (np.hypot(offset[..., 0], offset[..., 1]) < radius) \
        & (np.abs(offset[..., 2]) < half_height)


def gauge(offset: np.ndarray, a: float, b: float, power: float,
          weight_below=1.0, weight_above=1.0):
    """Gauge ``G`` of the smoothed cylinder and its gradient w.r.t. offset.

    Args:
        offset: (..., 3) drone position minus the cylinder's centre.
        weight_below, weight_above: in [0, 1], how much the vertical
            distance counts for a drone below / above the centre (see
            `WellClear.floor`). Less than 1 only ever lowers ``G``, so
            ``G >= 1`` still implies being outside the cylinder.
    Returns:
        ``(G, grad)`` with shapes (...,) and (..., 3). ``grad`` is zero on
        the centre itself.
    """
    offset = np.asarray(offset, dtype=float)
    rho = np.hypot(offset[..., 0], offset[..., 1])
    u = rho / a
    w = np.abs(offset[..., 2]) / b
    weight = np.where(offset[..., 2] < 0.0, weight_below, weight_above)
    value = (u ** power + weight * w ** power) ** (1.0 / power)
    safe = np.maximum(value, 1e-12)
    d_rho = (u / safe) ** (power - 1.0) / a
    d_z = weight * (w / safe) ** (power - 1.0) / b * np.sign(offset[..., 2])
    grad = np.zeros_like(offset)
    safe_rho = np.maximum(rho, 1e-12)
    grad[..., 0] = d_rho * offset[..., 0] / safe_rho
    grad[..., 1] = d_rho * offset[..., 1] / safe_rho
    grad[..., 2] = d_z
    return value, grad


def predict(position: np.ndarray, velocity: np.ndarray, turn_rate: float,
            times: np.ndarray):
    """Constant-speed, constant-turn-rate, constant-climb prediction.

    Args:
        position, velocity: (3,) intruder state now.
        turn_rate: rad/s, counter-clockwise seen from above.
        times: (M,) seconds ahead.
    Returns:
        ``(points, velocities)`` each (M, 3).
    """
    position = np.asarray(position, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    times = np.asarray(times, dtype=float)
    vx, vy, vz = velocity
    angle = turn_rate * times
    cos, sin = np.cos(angle), np.sin(angle)
    if abs(turn_rate) < 1e-4:
        dx, dy = vx * times, vy * times
    else:
        # Integral of the rotating horizontal velocity.
        dx = (vx * sin - vy * (1.0 - cos)) / turn_rate
        dy = (vx * (1.0 - cos) + vy * sin) / turn_rate
    points = np.stack([position[0] + dx, position[1] + dy,
                       position[2] + vz * times], axis=-1)
    velocities = np.stack([vx * cos - vy * sin, vx * sin + vy * cos,
                           np.full_like(times, vz)], axis=-1)
    return points, velocities


def band_weights(centre_z, spec: WellClear):
    """(weight_below, weight_above) of the vertical term for cylinders
    centred at height ``centre_z`` (see `WellClear.floor`)."""
    ramp = max(spec.band_margin * spec.b, 1e-9)
    centre_z = np.asarray(centre_z, dtype=float)
    below = np.clip((centre_z - spec.b - spec.floor) / ramp, 0.0, 1.0)
    above = np.clip((spec.ceiling - centre_z - spec.b) / ramp, 0.0, 1.0)
    return below, above


def barrier(point: np.ndarray, position: np.ndarray, velocity: np.ndarray,
            turn_rate: float, spec: WellClear, predictor=None):
    """Barrier value, gradient and explicit time derivative for one drone.

    Args:
        point: (3,) the drone.
        position, velocity, turn_rate: the intruder now.
        predictor: optional ``f(times) -> (points, velocities)`` giving the
            intruder's path ahead (each (M, 3); ``times`` in seconds from
            now, ``points[0]`` at time 0 should be ``position``). Default:
            the constant-turn-rate extrapolation of `predict`.

    Returns:
        ``(h, grad, dh_dt, s)``: ``h`` in metres (>= 0 is safe), ``grad`` its
        gradient w.r.t. the drone's position, ``dh_dt`` the rate of change
        of ``h`` for a drone that stays where it is, and ``s`` the time
        ahead (s) of the binding prediction point.
    """
    point = np.asarray(point, dtype=float)
    a, b, p = spec.a, spec.b, spec.power
    horizon = spec.lookahead_s
    if horizon <= 1e-6:
        position = np.asarray(position, dtype=float)
        value, grad = gauge(point - position, a, b, p, *band_weights(position[2], spec))
        grad = a * grad
        return (float(a * value - a), grad,
                -float(grad @ np.asarray(velocity, dtype=float)), 0.0)
    exit_speed = spec.exit_speed
    if predictor is None:
        def predictor(times):
            return predict(position, velocity, turn_rate, times)

    def cost(s: float):
        centre, _ = predictor(np.array([s]))
        value, _ = gauge(point - centre[0], a, b, p,
                         *band_weights(centre[0, 2], spec))
        return float(a * value + exit_speed * s)

    # Coarse scan, then a golden-section polish around the best sample. The
    # cost is convex along a straight prediction and close to it on an arc.
    times = np.linspace(0.0, horizon, max(int(spec.samples), 4))
    centres, _ = predictor(times)
    values, _ = gauge(point[None, :] - centres, a, b, p,
                      *band_weights(centres[:, 2], spec))
    costs = a * values + exit_speed * times
    k = int(np.argmin(costs))
    lo = times[max(k - 1, 0)]
    hi = times[min(k + 1, len(times) - 1)]
    ratio = 0.6180339887498949
    x1 = hi - ratio * (hi - lo)
    x2 = lo + ratio * (hi - lo)
    f1, f2 = cost(x1), cost(x2)
    for _ in range(24):
        if f1 <= f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - ratio * (hi - lo)
            f1 = cost(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + ratio * (hi - lo)
            f2 = cost(x2)
    s = 0.5 * (lo + hi)
    # The ends are exact minimisers more often than the polish can tell.
    best = cost(s)
    for end in (0.0, horizon):
        value = cost(end)
        if value <= best + 1e-9:
            s, best = end, value
    centre, centre_velocity = predictor(np.array([s]))
    value, grad = gauge(point - centre[0], a, b, p,
                        *band_weights(centre[0, 2], spec))
    grad = a * grad
    h = float(a * value + exit_speed * s - a)
    if s <= 1e-6:
        dh_dt = -float(grad @ centre_velocity[0])
    elif s >= horizon - 1e-6:
        # The far tip: it advances with the prediction.
        dh_dt = -float(grad @ centre_velocity[0])
    else:
        dh_dt = -exit_speed
    return h, grad, dh_dt, float(s)


def intruder_constraints(positions: np.ndarray, nominal: np.ndarray,
                         avoiders, intruders, turn_rates, spec: WellClear,
                         speed_cap: float = 0.0, predictors=None):
    """Well-clear rows for every (avoider, intruder) pair.

    Args:
        positions: (N, 3) positions.
        nominal: (N, 3) nominal velocities; an intruder's row must be the
            velocity it will actually fly (it is a fixed row of the solver).
        avoiders: indices of the drones that must stay well clear.
        intruders: indices of the intruders (fixed rows).
        turn_rates: {intruder index: rad/s} (missing = 0).
        predictors: {intruder index: predictor} for intruders whose path
            ahead is known (see `barrier`); the others are extrapolated.
        spec: the protected volume.
        speed_cap: the avoiders' speed cap (m/s). When > 0, a row that no
            capped velocity can satisfy is relaxed to what the cap allows,
            so the solve stays feasible and its answer is "flat out along
            the gradient" instead of an emergency fallback.

    Returns:
        ``(constraints, details)``: a `PairwiseConstraints` bundle (rows in
        avoider-major order) and a list of dicts with ``avoider``,
        ``intruder``, ``h``, ``s`` and ``relaxed`` per row.
    """
    idx_i, idx_j, gradients, biases, barriers, details = [], [], [], [], [], []
    for j in intruders:
        rate = float(turn_rates.get(j, 0.0)) if turn_rates else 0.0
        for i in avoiders:
            h, grad, dh_dt, s = barrier(positions[i], positions[j], nominal[j],
                                        rate, spec,
                                        predictor=(predictors or {}).get(j))
            # Pair form: grad . (v_i - v_j) + bias >= 0 must equal
            # grad . v_i + dh_dt + alpha h >= 0.
            fixed = float(grad @ nominal[j])
            bias = spec.alpha * h + dh_dt + fixed
            relaxed = False
            if speed_cap > 0.0:
                reach = float(np.linalg.norm(grad)) * speed_cap
                need = -(bias - fixed)              # grad . v_i must reach this
                if need > 0.98 * reach:
                    bias = fixed - 0.98 * reach
                    relaxed = True
            idx_i.append(i)
            idx_j.append(j)
            gradients.append(grad)
            biases.append(bias)
            barriers.append(h)
            details.append({'avoider': int(i), 'intruder': int(j), 'h': float(h),
                            's': float(s), 'relaxed': relaxed})
    if not idx_i:
        empty = np.zeros(0, dtype=int)
        return PairwiseConstraints(empty, empty, np.zeros((0, 3)), np.zeros(0),
                                   np.zeros(0)), details
    return PairwiseConstraints(
        idx_i=np.asarray(idx_i, dtype=int), idx_j=np.asarray(idx_j, dtype=int),
        gradient=np.asarray(gradients, dtype=float),
        bias=np.asarray(biases, dtype=float),
        barrier=np.asarray(barriers, dtype=float)), details


def merge_constraints(first: PairwiseConstraints,
                      second: PairwiseConstraints) -> PairwiseConstraints:
    """Stack two constraint bundles."""
    return PairwiseConstraints(
        idx_i=np.concatenate([first.idx_i, second.idx_i]),
        idx_j=np.concatenate([first.idx_j, second.idx_j]),
        gradient=np.concatenate([first.gradient, second.gradient]),
        bias=np.concatenate([first.bias, second.bias]),
        barrier=np.concatenate([first.barrier, second.barrier]))


def select_pairs(constraints: PairwiseConstraints, keep: np.ndarray) -> PairwiseConstraints:
    """The rows of ``constraints`` where ``keep`` is True."""
    keep = np.asarray(keep, dtype=bool)
    return PairwiseConstraints(
        idx_i=constraints.idx_i[keep], idx_j=constraints.idx_j[keep],
        gradient=constraints.gradient[keep], bias=constraints.bias[keep],
        barrier=constraints.barrier[keep])


def filter_velocities_wellclear(
    nominal_velocities: np.ndarray,
    positions: np.ndarray,
    safety_radius: float,
    max_speed: float,
    alpha: float,
    fixed: np.ndarray,
    intruders,
    spec: WellClear,
    turn_rates=None,
    max_iterations: int = 200,
    tolerance: float = 2e-3,
    predictors=None,
):
    """`cbf_filter.filter_velocities` with well-clear rows against intruders.

    Every pair of drones keeps the ordinary sphere (``safety_radius``,
    ``alpha``) EXCEPT a movable drone paired with one of ``intruders``: that
    pair gets the look-ahead well-clear barrier of this module instead.

    Args:
        intruders: indices (rows of ``positions``) of the intruders; they
            must be ``fixed`` rows.
        turn_rates: {intruder index: rad/s}.
        predictors: {intruder index: known path ahead} (see `barrier`).
    Returns:
        ``(CBFResult, details)`` -- details as in `intruder_constraints`.
    """
    positions = np.asarray(positions, dtype=float)
    nominal = np.asarray(nominal_velocities, dtype=float)
    fixed = np.asarray(fixed, dtype=bool)
    intruders = [int(j) for j in intruders if fixed[int(j)]]
    avoiders = [i for i in range(positions.shape[0]) if not fixed[i]]
    spheres = build_collision_constraints(positions, safety_radius, alpha)
    if intruders:
        is_intruder = np.zeros(positions.shape[0], dtype=bool)
        is_intruder[intruders] = True
        mixed = (is_intruder[spheres.idx_i] & ~fixed[spheres.idx_j]) \
            | (is_intruder[spheres.idx_j] & ~fixed[spheres.idx_i])
        spheres = select_pairs(spheres, ~mixed)
    rows, details = intruder_constraints(positions, nominal, avoiders, intruders,
                                         turn_rates or {}, spec, speed_cap=max_speed,
                                         predictors=predictors)
    result = solve_safe_commands(
        nominal, merge_constraints(spheres, rows), norm_cap=max_speed,
        max_iterations=max_iterations, tolerance=tolerance, fixed=fixed)
    return result, details
