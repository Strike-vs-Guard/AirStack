"""Well-clear barrier against a fast intruder (wellclear.py)."""

from __future__ import annotations

import numpy as np
import pytest

from svg_ground_control.wellclear import (
    WellClear, band_weights, barrier, filter_velocities_wellclear, gauge,
    inside_cylinder, intruder_constraints, predict)

R, H = 6.0, 3.0


def test_smoothed_cylinder_contains_the_real_one() -> None:
    spec = WellClear(R, H, power=6.0)
    rng = np.random.default_rng(0)
    offsets = rng.uniform([-12, -12, -6], [12, 12, 6], size=(4000, 3))
    value, _ = gauge(offsets, spec.a, spec.b, spec.power)
    inside = inside_cylinder(offsets, R, H)
    assert inside.any() and (~inside).any()
    assert np.all(value[inside] < 1.0)                 # G >= 1  =>  well clear
    # ...and it is not much bigger: on the axes by the inflation factor only
    assert spec.inflation == pytest.approx(2.0 ** (1.0 / 6.0))
    on_axis, _ = gauge(np.array([[spec.a, 0.0, 0.0], [0.0, 0.0, -spec.b]]),
                       spec.a, spec.b, spec.power)
    np.testing.assert_allclose(on_axis, 1.0)
    corner, _ = gauge(np.array([R, 0.0, H]), spec.a, spec.b, spec.power)
    assert corner == pytest.approx(1.0)                # the corner is on the surface


def test_gauge_gradient_matches_finite_differences() -> None:
    spec = WellClear(R, H, power=4.0)
    rng = np.random.default_rng(1)
    for offset in rng.uniform([-9, -9, -4], [9, 9, 4], size=(20, 3)):
        _, grad = gauge(offset, spec.a, spec.b, spec.power, 0.4, 0.9)
        numeric = np.zeros(3)
        for k in range(3):
            step = np.zeros(3)
            step[k] = 1e-5
            hi, _ = gauge(offset + step, spec.a, spec.b, spec.power, 0.4, 0.9)
            lo, _ = gauge(offset - step, spec.a, spec.b, spec.power, 0.4, 0.9)
            numeric[k] = (hi - lo) / 2e-5
        np.testing.assert_allclose(grad, numeric, atol=1e-5)


def test_prediction_turns_at_the_given_rate() -> None:
    times = np.linspace(0.0, 4.0, 9)
    straight, v = predict(np.zeros(3), np.array([2.0, 0.0, 0.5]), 0.0, times)
    np.testing.assert_allclose(straight[-1], [8.0, 0.0, 2.0])
    np.testing.assert_allclose(v[-1], [2.0, 0.0, 0.5])
    # a quarter turn to the left in 4 s on a circle of radius v / omega
    rate = np.pi / 8.0
    arc, v = predict(np.zeros(3), np.array([2.0, 0.0, 0.0]), rate, times)
    radius = 2.0 / rate
    np.testing.assert_allclose(arc[-1], [radius, radius, 0.0], atol=1e-9)
    np.testing.assert_allclose(v[-1], [0.0, 2.0, 0.0], atol=1e-9)


def test_lookahead_pushes_sideways_not_ahead() -> None:
    # A drone 20 m ahead of the intruder, 1 m to the left of its path, at its
    # height. The cylinder where the intruder IS only says "you are fine"
    # (and later: "run ahead of me"); the look-ahead keep-out says "get out
    # of the way, to the left".
    intruder, velocity = np.zeros(3), np.array([4.0, 0.0, 0.0])
    drone = np.array([20.0, 1.0, 0.0])
    here = WellClear(R, H, lookahead_s=0.0)
    ahead = WellClear(R, H, lookahead_s=10.0)
    h0, g0, _, s0 = barrier(drone, intruder, velocity, 0.0, here)
    assert h0 > 0.0 and s0 == 0.0 and g0[0] > 0.9 * np.linalg.norm(g0)
    h, grad, dh_dt, s = barrier(drone, intruder, velocity, 0.0, ahead)
    assert h < 0.0                                       # already in its way
    assert 0.0 < s < 10.0
    assert grad[1] > 0.9 * np.linalg.norm(grad)          # the way out is sideways
    assert dh_dt == pytest.approx(-ahead.exit_speed)     # the arrival time counts down
    # far off to the side the keep-out is not in play
    h_far, *_ = barrier(np.array([20.0, 9.0, 0.0]), intruder, velocity, 0.0, ahead)
    assert h_far > 0.0
    # behind the intruder it is the plain cylinder moving away
    h_b, g_b, rate_b, s_b = barrier(np.array([-8.0, 0.5, 0.0]), intruder, velocity, 0.0, ahead)
    assert s_b == 0.0 and h_b > 0.0 and rate_b > 0.0


def test_vertical_way_out_only_where_there_is_room() -> None:
    # Avoiders live between 0.4 and 2.4 m. A helicopter at 3.0 m cannot be
    # ducked (b = 3.4 m of clearance needs z < -0.4): the barrier is purely
    # horizontal. One at 5.5 m can: the gradient points down as well.
    spec = WellClear(R, H, power=6.0, floor=0.4, ceiling=2.4)
    low, _ = band_weights(3.0, spec)
    high, above = band_weights(5.5, spec)
    assert low == 0.0 and high == 1.0 and above == 0.0
    drone = np.array([2.0, 0.0, 2.0])
    _, grad_low, _, _ = barrier(drone, np.array([0.0, 0.0, 3.0]), np.zeros(3), 0.0, spec)
    _, grad_high, _, _ = barrier(drone, np.array([0.0, 0.0, 5.5]), np.zeros(3), 0.0, spec)
    assert grad_low[2] == 0.0 and grad_low[0] > 0.0
    assert grad_high[2] < 0.0
    # with the vertical term faded out, G >= 1 still means well clear
    offsets = np.random.default_rng(2).uniform([-9, -9, -3], [9, 9, 0], size=(2000, 3))
    value, _ = gauge(offsets, spec.a, spec.b, spec.power, 0.0, 0.0)
    assert np.all(value[inside_cylinder(offsets, R, H)] < 1.0)


def test_row_that_the_speed_cap_cannot_meet_is_relaxed_to_flat_out() -> None:
    spec = WellClear(R, H, lookahead_s=8.0)
    positions = np.array([[12.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    nominal = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    rows, details = intruder_constraints(positions, nominal, [0], [1], {}, spec,
                                         speed_cap=0.5)
    assert details[0]['relaxed'] and details[0]['h'] < 0.0
    result, _ = filter_velocities_wellclear(
        nominal, positions, 0.5, 0.5, 1.5, np.array([False, True]), [1], spec)
    out = result.velocities[0]
    assert not result.used_emergency_stop
    assert np.linalg.norm(out) == pytest.approx(0.5, abs=0.02)      # flat out...
    assert out[1] > 0.45                                             # ...sideways
    np.testing.assert_allclose(result.velocities[1], nominal[1])     # intruder untouched


def _cross(spec, lateral=0.0, steps=1400, dt=0.05, predictor=None):
    """An avoider crossing the path of an intruder five times faster, timed
    to meet it; returns the smallest of max(rho / R, |dz| / H)."""
    v_h, v_d = 4.0, 0.8
    drone = np.array([0.0, -v_d * 30.0 + lateral, 2.0])
    goal = np.array([0.0, 14.0, 2.0])
    velocity = np.zeros(3)
    worst = np.inf
    for k in range(steps):
        intruder = np.array([v_h * (k * dt - 30.0), 0.0, 2.6])
        to = goal - drone
        nominal = np.stack([to / max(np.linalg.norm(to), 1e-6) * min(v_d, np.linalg.norm(to)),
                            [v_h, 0.0, 0.0]])
        result, _ = filter_velocities_wellclear(
            nominal, np.stack([drone, intruder]), 0.5, v_d, 1.5,
            np.array([False, True]), [1], spec)
        velocity += (result.velocities[0] - velocity) * dt / 0.4
        drone = drone + velocity * dt
        off = drone - intruder
        worst = min(worst, max(np.hypot(off[0], off[1]) / R, abs(off[2]) / H))
    return worst


def test_slow_avoider_stays_well_clear_only_with_the_lookahead() -> None:
    band = dict(floor=0.4, ceiling=2.4)
    with_lookahead = WellClear(R, H, lookahead_s=R * 1.13 / (0.8 * 0.8), alpha=1.0, **band)
    without = WellClear(R, H, lookahead_s=0.0, alpha=1.0, **band)
    assert _cross(with_lookahead) > 1.0                 # never inside the cylinder
    assert _cross(without) < 0.9                        # run down from behind


def test_known_path_replaces_the_extrapolation() -> None:
    # The intruder is about to turn left onto the drone; its velocity does
    # not show it yet, its path does.
    spec = WellClear(R, H, lookahead_s=10.0)
    intruder, velocity = np.zeros(3), np.array([4.0, 0.0, 0.0])
    drone = np.array([8.0, 14.0, 0.0])

    def path(times):
        times = np.asarray(times, dtype=float)
        bend = np.clip(times - 2.0, 0.0, None)
        points = np.stack([4.0 * np.minimum(times, 2.0), 4.0 * bend, 0.0 * times], axis=-1)
        velocities = np.where((times < 2.0)[:, None], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0])
        return points, velocities

    h_velocity, *_ = barrier(drone, intruder, velocity, 0.0, spec)
    h_path, grad, _, s = barrier(drone, intruder, velocity, 0.0, spec, predictor=path)
    assert h_velocity > 0.0 and h_path < 0.0
    assert 2.0 < s < 10.0
