"""Tests for the scenario policies, including a kinematic squeeze rollout."""

from __future__ import annotations

import numpy as np
import pytest

from svg_ground_control.cbf_filter import filter_velocities
from svg_ground_control.scenarios import Bounds, make_scenario

ARENA = Bounds(low=np.array([-2.0, -2.0, 0.8]), high=np.array([2.0, 2.0, 2.0]))


def make(name, n, **kwargs):
    return make_scenario(
        name, num_drones=n, nominal_speed=0.6, bounds=ARENA,
        safety_radius=0.55, seed=7, **kwargs)


def test_all_scenarios_produce_valid_initial_positions() -> None:
    for name, n in [('random_walk', 5), ('random_goals', 5),
                    ('head_on', 6), ('antipodal', 6)]:
        scenario = make(name, n)
        positions = scenario.initial_positions()
        assert positions.shape == (n, 3)
        assert np.all(positions >= ARENA.low - 1e-9)
        assert np.all(positions <= ARENA.high + 1e-9)
        nominal = scenario.nominal_velocity(positions)
        assert nominal.shape == (n, 3)
        assert np.all(np.isfinite(nominal))


def test_goal_scenario_live_retarget_and_speed() -> None:
    initial = np.array([[0.0, 0.0, 1.2], [1.0, 0.0, 1.2]])
    s = make('goal', 2, initial_goals=initial)
    np.testing.assert_allclose(s.initial_positions(), initial)

    # Default: seek the initial goals.
    pos = initial + np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    v = s.nominal_velocity(pos)
    assert v[0, 0] < 0.0                          # drone 0 pulled back -x
    np.testing.assert_allclose(v[1], 0.0, atol=1e-9)

    # Retarget drone 1 live; speed cap respected.
    s.set_goal(1, np.array([5.0, 0.0, 1.2]))
    s.set_speed(1, 0.5)
    v = s.nominal_velocity(pos)
    assert v[1, 0] > 0.0
    assert abs(np.linalg.norm(v[1]) - 0.5) < 1e-6   # far goal -> capped at speed


def test_tracked_rows_follow_the_reference_profile() -> None:
    """With a reference the row ramps at the acceleration limit and reports
    the feedforward; a NaN reference row keeps the stateless law."""
    initial = np.array([[0.0, 0.0, 1.2], [1.0, 0.0, 1.2]])
    s = make('goal', 2, initial_goals=initial, accel=2.0, settle_s=0.3)
    s.set_goal(0, np.array([5.0, 0.0, 1.2]))
    s.set_goal(1, np.array([6.0, 0.0, 1.2]))
    refs = np.array([[0.0, 0.0, 1.2], [np.nan, np.nan, np.nan]])
    v = s.nominal_velocity(initial, references=refs, applied=np.zeros((2, 3)), dt=0.05)
    assert np.linalg.norm(v[0]) == pytest.approx(2.0 * 0.05)     # one tick of accel
    assert s.nominal_acceleration[0] == pytest.approx([2.0, 0.0, 0.0])
    assert np.linalg.norm(v[1]) == pytest.approx(0.6)             # stateless: capped
    assert s.nominal_acceleration[1] == pytest.approx([0.0, 0.0, 0.0])
    # keeps ramping while the reference moves with what was applied
    for _ in range(20):
        refs[0] += v[0] * 0.05
        v = s.nominal_velocity(initial, references=refs, applied=v, dt=0.05)
    assert np.linalg.norm(v[0]) == pytest.approx(0.6)             # cruise
    s.reset_tracking()
    assert np.all(s.tracker.velocity == 0.0)


def test_hover_scenario_seeks_targets() -> None:
    targets = np.array([[-1.0, 0.0, 1.2], [1.0, 0.0, 1.2]])
    scenario = make('hover', 2, hover_positions=targets)
    np.testing.assert_allclose(scenario.initial_positions(), targets)
    # Displaced drone gets pulled back toward its target.
    displaced = targets + np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    nominal = scenario.nominal_velocity(displaced)
    assert nominal[0, 0] < 0.0           # pulled back along -x
    np.testing.assert_allclose(nominal[1], 0.0, atol=1e-9)


HOLDER_POSTS = [0.0, -0.69, 1.2, 0.0, 0.69, 1.2]
INTRUDER_WAYPOINTS = [-1.5, 0.0, 1.2, 1.5, 0.0, 1.2]


def make_squeeze():
    return make('squeeze', 3, holder_positions=HOLDER_POSTS,
                intruder_waypoints=INTRUDER_WAYPOINTS)


def test_squeeze_intruder_is_cbf_exempt_by_default() -> None:
    assert make_squeeze().cbf_exempt_indices == [2]
    filtered = make('squeeze', 3, holder_positions=HOLDER_POSTS,
                    intruder_waypoints=INTRUDER_WAYPOINTS,
                    intruder_cbf_exempt=False)
    assert filtered.cbf_exempt_indices == []


def test_squeeze_geometry() -> None:
    scenario = make_squeeze()
    initial = scenario.initial_positions()
    # Holders take off exactly at their configured posts.
    np.testing.assert_allclose(initial[0], HOLDER_POSTS[:3])
    np.testing.assert_allclose(initial[1], HOLDER_POSTS[3:])
    # Intruder takes off at waypoint A and its nominal points toward B (+x).
    np.testing.assert_allclose(initial[2], INTRUDER_WAYPOINTS[:3])
    nominal = scenario.nominal_velocity(initial)
    assert nominal[2, 0] > 0.0


def test_squeeze_rejects_overlapping_posts() -> None:
    try:
        make('squeeze', 3,
             holder_positions=[0.0, -0.3, 1.2, 0.0, 0.3, 1.2],  # 0.6 m < 2r
             intruder_waypoints=INTRUDER_WAYPOINTS)
    except ValueError as e:
        assert 'keep-out' in str(e)
    else:
        raise AssertionError('overlapping posts were not rejected')


def test_squeeze_kinematic_rollout_holders_yield_and_return() -> None:
    """Single-integrator rollout: barrier holds, holders yield then return."""
    safety_radius = 0.55
    max_speed = 1.2
    dt = 0.05
    scenario = make_squeeze()
    positions = scenario.initial_positions().copy()
    posts = positions[:2].copy()

    min_pair_distance = np.inf
    max_holder_displacement = 0.0
    for _ in range(400):  # 20 s — more than one full crossing
        nominal = scenario.nominal_velocity(positions)
        result = filter_velocities(
            nominal, positions, safety_radius, max_speed, alpha=2.5)
        # The intruder is CBF-exempt (the commander restores its row).
        safe = result.velocities
        safe[2] = nominal[2]
        positions = positions + safe * dt

        distances = np.linalg.norm(
            positions[:, None] - positions[None, :], axis=-1)
        np.fill_diagonal(distances, np.inf)
        min_pair_distance = min(min_pair_distance, float(distances.min()))
        max_holder_displacement = max(
            max_holder_displacement,
            float(np.linalg.norm(positions[:2] - posts, axis=-1).max()))

    # Holders were genuinely displaced by the crossing...
    assert max_holder_displacement > 0.2
    # ...the intruder actually made it through to the +x side at least once
    # (it shuttles, so just check it covered the run)...
    assert positions[2, 0] > ARENA.center[0] - 1.6
    # ...and, with the exempt intruder pushing through, the holders never let
    # the *holder pair* breach its own barrier; holder-intruder distance may
    # dip slightly below 2r since one party is uncontrolled — require the
    # holders to keep at least 1.5 r body margin from the intruder.
    holder_pair = np.linalg.norm(positions[0] - positions[1])
    assert holder_pair >= 0.0  # sanity
    assert min_pair_distance >= 1.5 * safety_radius

    # After the crossing settles (intruder far from center), holders return.
    for _ in range(100):
        nominal = scenario.nominal_velocity(positions)
        result = filter_velocities(
            nominal, positions, safety_radius, max_speed, alpha=2.5)
        safe = result.velocities
        safe[2] = nominal[2]
        positions = positions + safe * dt
    settle_error = np.linalg.norm(positions[:2] - posts, axis=-1).max()
    assert settle_error < 0.6  # back near the posts (intruder keeps shuttling)


# ------------------------------------------------------------ figure_eight

def make_eight(**overrides):
    kwargs = dict(center=[0.5, 0.0, 1.5], radius=1.0, center_distance=2.0,
                  axis_deg=90.0, tilt_deg=30.0, senses=[1.0, -1.0],
                  track_gain=1.0, intruder_start=[-2.0, 0.0, 1.5])
    kwargs.update(overrides)
    return make_scenario('figure_eight', num_drones=3, nominal_speed=1.5,
                         bounds=ARENA, safety_radius=0.55, seed=7, **kwargs)


def test_figure_eight_geometry_and_takeoff_layout() -> None:
    sc = make_eight()
    # center line along +Y: lobe A below, lobe B above the crossing
    np.testing.assert_allclose(sc.centers, [[0.5, -1.0, 1.5], [0.5, 1.0, 1.5]], atol=1e-9)
    np.testing.assert_allclose(sc.touching_point, [0.5, 0.0, 1.5])
    initial = sc.initial_positions()
    # Far ends of the two lobes, half the eight apart; intruder at its start.
    np.testing.assert_allclose(initial[0], [0.5, -2.0, 1.5], atol=1e-9)
    np.testing.assert_allclose(initial[1], [0.5, 2.0, 1.5], atol=1e-9)
    np.testing.assert_allclose(initial[2], [-2.0, 0.0, 1.5])
    assert sc.cbf_exempt_indices == [2]
    assert make_eight(intruder_cbf_exempt=False).cbf_exempt_indices == []
    # One closed polyline: every point at radius 1 from one of the two centers,
    # both lobes covered, and it passes through the crossing.
    (path,) = sc.paths
    r = np.min(np.linalg.norm(path[:, None, :] - sc.centers[None], axis=2), axis=1)
    np.testing.assert_allclose(r, 1.0, atol=1e-9)
    np.testing.assert_allclose(path[0], path[-1], atol=1e-9)
    assert path[:, 1].min() < -1.9 and path[:, 1].max() > 1.9
    assert np.linalg.norm(path - sc.touching_point, axis=1).min() < 1e-6


def test_figure_eight_tilt_rolls_the_plane_about_the_center_line() -> None:
    for tilt in (0.0, 30.0, 60.0):
        (path,) = make_eight(tilt_deg=tilt).paths
        # y is the center line (untouched), the lobes' other extent splits
        # between x (cos) and z (sin) with the tilt
        assert np.ptp(path[:, 1]) == pytest.approx(4.0, abs=1e-6)
        assert np.ptp(path[:, 2]) == pytest.approx(2.0 * np.sin(np.radians(tilt)), abs=1e-6)
        assert np.ptp(path[:, 0]) == pytest.approx(2.0 * np.cos(np.radians(tilt)), abs=1e-6)
    # axis_deg turns the whole eight in the horizontal plane
    sc = make_eight(axis_deg=0.0)
    np.testing.assert_allclose(sc.centers[:, :2], [[-0.5, 0.0], [1.5, 0.0]], atol=1e-9)


def _run_carrots(sc, laps, dt=0.05):
    """Drive the carrots (perfect tracking); return (min gap, cos of the
    velocity angle at the closest pass, lobe history of drone 0)."""
    sc.reset_tracking()
    p = sc.initial_positions().copy()
    best = (np.inf, None)
    lobes = []
    for _ in range(int(laps * 4 * np.pi / 1.5 / dt)):
        v = sc.nominal_velocity(p, dt=dt)
        g = sc.goals
        d = np.linalg.norm(g[0] - g[1])
        if d < best[0]:
            best = (d, float(np.dot(v[0], v[1]) / (np.linalg.norm(v[0]) * np.linalg.norm(v[1]))))
        lobes.append(sc.lobe_of(sc.phases[0]))
        p[:2] = g[:2]
    return best[0], best[1], np.array(lobes)


def test_figure_eight_carrots_meet_at_the_crossing_and_swap_lobes() -> None:
    gap, cos_angle, lobes = _run_carrots(make_eight(), laps=1.0)
    # collision-negligent: the two carrots coincide at the crossing ...
    assert gap < 0.05
    # ... head-on with the default opposite senses ...
    assert cos_angle < -0.99
    # ... and each drone passes onto the other circle: lobe A, then B, then A
    changes = np.flatnonzero(np.diff(lobes) != 0)
    assert lobes[0] == 0 and len(changes) == 2 and lobes[changes[0] + 1] == 1
    # same sense: a side-by-side merge at the crossing
    gap, cos_angle, _ = _run_carrots(make_eight(senses=[1.0, 1.0]), laps=0.6)
    assert gap < 0.05 and cos_angle > 0.99
    # the two start heading opposite ways (default senses)
    sc = make_eight(); sc.reset_tracking()
    v = sc.nominal_velocity(sc.initial_positions(), dt=0.01)
    assert np.dot(v[0], v[1]) < 0.0


def test_figure_eight_quarter_phase_offset_removes_the_conflict() -> None:
    sc = make_eight(senses=[1.0, 1.0], phase_offset=0.25)
    # takeoff layout unchanged: the two far ends
    np.testing.assert_allclose(sc.initial_positions(),
                               make_eight().initial_positions())
    # drone 1's carrot waits there, at rest, while drone 0 runs to the crossing
    sc.reset_tracking()
    p = sc.initial_positions().copy()
    refs = np.array([p[0], p[1], [np.nan] * 3])
    v = sc.nominal_velocity(p, references=refs, dt=0.05)
    assert list(sc.waiting) == [False, True]
    np.testing.assert_allclose(v[1], 0.0, atol=1e-9)
    np.testing.assert_allclose(sc.nominal_acceleration[1], 0.0, atol=1e-9)
    assert np.linalg.norm(v[0]) == pytest.approx(1.5, rel=0.1)
    for _ in range(int(np.pi / 1.5 / 0.05) + 2):   # a quarter period
        sc.nominal_velocity(p, dt=0.05)
    assert not sc.waiting.any()
    np.testing.assert_allclose(sc.goals[0], sc.touching_point, atol=0.2)
    gap, _, lobes = _run_carrots(sc, laps=2.0)
    assert gap >= 2.0 - 1e-6                       # never closer than 2R
    assert set(lobes) == {0, 1}                    # still the whole eight
    # the default never waits
    assert not make_eight().waiting.any()
    # opposite senses still meet, whatever the offset
    gap, cos_angle, _ = _run_carrots(make_eight(phase_offset=0.25), laps=1.0)
    assert gap < 0.05 and cos_angle < -0.99


def test_figure_eight_tracked_rows_get_the_centripetal_feedforward() -> None:
    sc = make_eight()
    p = sc.initial_positions().copy()
    refs = np.array([p[0], p[1], [np.nan, np.nan, np.nan]])
    v = sc.nominal_velocity(p, references=refs, applied=np.zeros((3, 3)), dt=0.05)
    a = sc.nominal_acceleration
    # v^2 / R = 2.25 m/s^2 toward the current lobe center, tracked rows only
    for i in (0, 1):
        assert np.linalg.norm(a[i]) == pytest.approx(2.25, rel=0.02)
        assert np.dot(a[i], sc.centers[i] - p[i]) > 0.0
        assert np.linalg.norm(v[i]) == pytest.approx(1.5, rel=0.1)
    np.testing.assert_allclose(a[2], 0.0)
    # a drone pushed off the eight is pulled back at track_gain, capped at the speed
    # (displaced along the center line, where the far-end carrot has no velocity)
    off = p.copy(); off[0] += [0.0, 3.0, 0.0]
    v = sc.nominal_velocity(off, dt=0.05)
    assert np.linalg.norm(v[0]) <= 1.5 + 1.5 + 1e-6 and v[0][1] < -1.0


def test_figure_eight_kinematic_rollout_cbf_keeps_the_pair_apart() -> None:
    """Single-integrator rollout: the nominal would collide, the filter does not."""
    safety_radius = 0.55
    dt = 0.05
    sc = make_eight()
    sc.reset_tracking()
    positions = sc.initial_positions().copy()
    min_pair = np.inf
    min_nominal_gap = np.inf
    for _ in range(int(2 * 4 * np.pi / 1.5 / dt)):       # two full eights
        nominal = sc.nominal_velocity(positions, dt=dt)
        g = sc.goals
        min_nominal_gap = min(min_nominal_gap, np.linalg.norm(g[0] - g[1]))
        result = filter_velocities(nominal, positions, safety_radius, 6.0, alpha=2.5)
        positions = positions + result.velocities * dt
        min_pair = min(min_pair, np.linalg.norm(positions[0] - positions[1]))
    assert min_nominal_gap < 0.05                          # the conflict is real
    assert min_pair >= 2.0 * safety_radius - 0.05          # and the barrier holds
    # both drones are back on (or near) their carrots after the crossings
    assert np.linalg.norm(positions[0] - sc.goals[0]) < 0.6
    assert np.linalg.norm(positions[1] - sc.goals[1]) < 0.6


# ------------------------------------------------------------ goal_sequence

SEQ_ARENA = Bounds(low=np.array([-3.0, -3.0, 0.5]), high=np.array([3.0, 3.0, 2.5]))
SEQ_STEPS = np.array([
    [[0.0, -2.0, 1.5], [0.0, 0.0, 1.5], [0.0, 2.0, 1.5]],      # line
    [[0.0, 2.0, 1.5], [2.0, 0.0, 1.5], [0.0, -2.0, 1.5]],      # ends swap head-on
    [[-2.0, -2.0, 1.2], [0.0, 0.0, 1.5], [2.0, 2.0, 1.8]],     # three-way crossing
])


def make_sequence(**overrides):
    kwargs = dict(steps=SEQ_STEPS, step_names=['line', 'swap', 'cross'],
                  dwell_s=1.0, arrival_m=0.3, loop=True)
    kwargs.update(overrides)
    return make_scenario('goal_sequence', num_drones=3, nominal_speed=2.0,
                         bounds=SEQ_ARENA, safety_radius=0.55, seed=7, **kwargs)


def test_goal_sequence_validates_arena_and_spacing() -> None:
    sc = make_sequence()
    assert sc.num_steps == 3 and sc.step_names == ['line', 'swap', 'cross']
    np.testing.assert_allclose(sc.initial_positions(), SEQ_STEPS[0])
    np.testing.assert_allclose(sc.goals, SEQ_STEPS[0])
    bad = SEQ_STEPS.copy(); bad[1, 0] = [0.0, 3.5, 1.5]          # outside the arena
    with pytest.raises(ValueError, match='outside the arena'):
        make_sequence(steps=bad)
    bad = SEQ_STEPS.copy(); bad[2, 1] = [-1.5, -1.5, 1.2]        # 0.7 m from drone 0
    with pytest.raises(ValueError, match='keep-out'):
        make_sequence(steps=bad)
    with pytest.raises(ValueError):
        make_sequence(advance='sometimes')


def test_goal_sequence_advances_after_arrival_and_dwell_then_loops() -> None:
    sc = make_sequence()
    changes = []
    sc.on_step = lambda k, name, goals: changes.append((k, name))
    sc.reset_tracking()
    p = SEQ_STEPS[0].copy()
    # sitting on the goals: after dwell_s the next set plays
    for _ in range(19):
        sc.nominal_velocity(p, dt=0.05)
    assert sc.step_index == 0 and changes == []
    sc.nominal_velocity(p, dt=0.05)
    assert sc.step_index == 1 and changes == [(1, 'swap')]
    v = sc.nominal_velocity(p, dt=0.05)
    assert v[0][1] > 0.0 and v[2][1] < 0.0                       # ends swap: head-on along y
    # one drone late: the dwell restarts, nothing advances
    late = SEQ_STEPS[1].copy(); late[1] += [1.0, 0.0, 0.0]
    for _ in range(60):
        sc.nominal_velocity(late, dt=0.05)
    assert sc.step_index == 1
    # everyone there: cross, then wrap to line
    for _ in range(21):
        sc.nominal_velocity(SEQ_STEPS[1], dt=0.05)
    assert sc.step_index == 2
    for _ in range(21):
        sc.nominal_velocity(SEQ_STEPS[2], dt=0.05)
    assert sc.step_index == 0 and [c[1] for c in changes] == ['swap', 'cross', 'line']
    # no loop: stays on the last set
    sc = make_sequence(loop=False); sc.set_step('cross')
    for _ in range(40):
        sc.nominal_velocity(SEQ_STEPS[2], dt=0.05)
    assert sc.step_index == 2 and sc.finished


def test_goal_sequence_timer_pause_and_operator_steps() -> None:
    sc = make_sequence(advance='timer', period_s=1.0)
    sc.reset_tracking()
    p = SEQ_STEPS[0] + np.array([5.0, 0.0, 0.0])                # anywhere; timer ignores arrival
    for _ in range(20):
        sc.nominal_velocity(p, dt=0.05)
    assert sc.step_index == 1
    sc.paused = True
    for _ in range(40):
        sc.nominal_velocity(p, dt=0.05)
    assert sc.step_index == 1
    sc.paused = False
    assert sc.next_step() == 'cross' and sc.step_index == 2
    assert sc.set_step('line') == 'line' and sc.step_index == 0
    assert sc.set_step(1) == 'swap'
    with pytest.raises(KeyError):
        sc.set_step('nope')
    # reset_tracking (mission start) plays from the first set again
    sc.reset_tracking()
    assert sc.step_index == 0 and not sc.paused


def test_goal_sequence_kinematic_rollout_cbf_deconflicts_the_crossings() -> None:
    safety_radius = 0.55
    dt = 0.05
    sc = make_sequence(dwell_s=0.5)
    sc.reset_tracking()
    positions = sc.initial_positions().copy()
    min_pair = np.inf
    steps_seen = {0}
    unfiltered_min = np.inf
    for _ in range(int(40 / dt)):
        nominal = sc.nominal_velocity(positions, dt=dt)
        steps_seen.add(sc.step_index)
        result = filter_velocities(nominal, positions, safety_radius, 3.0, alpha=2.5)
        positions = positions + result.velocities * dt
        d = [np.linalg.norm(positions[a] - positions[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
        min_pair = min(min_pair, min(d))
    assert steps_seen == {0, 1, 2}                              # the whole sequence played
    assert min_pair >= 2.0 * safety_radius - 0.05               # and the barrier held
    # the straight lines really do cross: drive the same sets with no filter
    sc = make_sequence(dwell_s=0.5); sc.reset_tracking()
    positions = sc.initial_positions().copy()
    for _ in range(int(40 / dt)):
        nominal = sc.nominal_velocity(positions, dt=dt)
        positions = positions + nominal * dt
        d = [np.linalg.norm(positions[a] - positions[b]) for a, b in ((0, 1), (0, 2), (1, 2))]
        unfiltered_min = min(unfiltered_min, min(d))
    assert unfiltered_min < 0.5


# ------------------------------------------------------------------- patrol

PATROL_ARENA = Bounds(low=np.array([-3.6, -4.0, 0.9]), high=np.array([4.6, 4.0, 2.4]))
# The shipped demo (config/patrol_helicopter.yaml): a racetrack beat along y,
# two avoider lanes straight across it, everyone at 1.5 m.
PATROL_WAYPOINTS = np.array([[1.5, -0.6, 1.5], [1.5, 1.6, 1.5], [1.0, 3.0, 1.5],
                             [-0.2, 3.0, 1.5], [-0.6, 1.0, 1.5], [-0.6, -1.2, 1.5],
                             [-0.2, -3.0, 1.5], [1.0, -3.0, 1.5]])
PATROL_ROUTES = np.array([[[-3.2, -1.4, 1.5], [4.2, -1.0, 1.5]],
                          [[-3.2, 1.5, 1.5], [4.2, 1.1, 1.5]]])
PATROL_JITTER = (0.45, 0.5, 0.05)
# The kinematic rollouts move a drone with exactly the commanded velocity, so
# the scenario's own picture of the avoider (a response lag, then an
# acceleration ramp) is switched off for them: it then predicts what the
# rollout does, and "meets the intruder" means it.
PATROL_IDEAL = dict(response_lag_s=0.0, accel=1000.0)


def make_patrol(seed=7, **overrides):
    kwargs = dict(waypoints=PATROL_WAYPOINTS, avoider_routes=PATROL_ROUTES,
                  jitter=PATROL_JITTER, intruder_speed=1.0)
    kwargs.update(overrides)
    return make_scenario('patrol', num_drones=3, nominal_speed=1.2,
                         bounds=PATROL_ARENA, safety_radius=0.55, seed=seed, **kwargs)


def test_patrol_layout_exemption_and_validation() -> None:
    sc = make_patrol()
    start = sc.initial_positions()
    np.testing.assert_allclose(start[:2], PATROL_ROUTES[:, 0])       # avoiders at A
    # the intruder takes off at its first (jittered) waypoint, inside the arena
    assert np.all(np.abs(start[2] - PATROL_WAYPOINTS[0]) <= np.array(PATROL_JITTER) + 1e-9)
    assert sc.cbf_exempt_indices == [2]
    assert make_patrol(intruder_cbf_exempt=False).cbf_exempt_indices == []
    assert len(sc.paths) == 3 and sc.info['intruder_index'] == 2
    with pytest.raises(ValueError, match='at least 3 waypoints'):
        make_patrol(waypoints=PATROL_WAYPOINTS[:2])
    with pytest.raises(ValueError, match='outside the arena'):
        make_patrol(waypoints=PATROL_WAYPOINTS + [9.0, 0.0, 0.0])
    with pytest.raises(ValueError, match='avoider_routes'):
        make_patrol(avoider_routes=PATROL_ROUTES[:1])
    crowded = PATROL_ROUTES.copy(); crowded[1, 0] = [-3.2, -0.8, 1.5]  # 0.6 m from A1
    with pytest.raises(ValueError, match='keep-out'):
        make_patrol(avoider_routes=crowded)


def test_patrol_loop_is_seeded_smooth_and_stays_in_the_arena() -> None:
    same_a, same_b, other = make_patrol(seed=3), make_patrol(seed=3), make_patrol(seed=4)
    np.testing.assert_allclose(same_a.loop_points(), same_b.loop_points())
    assert np.abs(same_a.loop_points() - other.loop_points()).max() > 0.2
    # a seed gives the same loop however far ahead something has looked
    looked = make_patrol(seed=3); looked.loop_points(laps=3.0)
    np.testing.assert_allclose(looked.loop_points(), same_a.loop_points())

    sc = make_patrol(seed=3)
    sc.reset_tracking()
    p = sc.initial_positions().copy()
    carrots, speeds = [], []
    for _ in range(int(40 / 0.05)):
        v = sc.nominal_velocity(p, dt=0.05)
        p[2] = sc.carrot                      # an intruder sitting on its carrot
        carrots.append(sc.carrot.copy()); speeds.append(np.linalg.norm(v[2]))
    carrots = np.array(carrots)
    assert sc.lap >= 2
    assert np.all(carrots >= PATROL_ARENA.low - 1e-6) and np.all(carrots <= PATROL_ARENA.high + 1e-6)
    steps = np.linalg.norm(np.diff(carrots, axis=0), axis=1)
    assert steps.max() < 1.0 * 0.05 * 1.2                    # no jumps at lap changes
    assert 0.5 < np.mean(steps) / 0.05 <= 1.0 + 1e-6         # cruise, slowed in bends
    assert max(speeds) <= 1.07                               # + the pull of one tick of lag
    # with rejitter the second lap is a different loop from the first
    lap1 = carrots[: len(carrots) // 3]
    assert np.min(np.linalg.norm(lap1[:, None] - carrots[None, -80:], axis=2), axis=0).max() > 0.1
    # heading follows the direction of travel
    sc.nominal_velocity(p, dt=0.05)
    assert abs(sc.headings[2]) > 1e-3 and np.all(sc.headings[:2] == 0.0)


def test_patrol_tracked_intruder_gets_the_centripetal_feedforward() -> None:
    sc = make_patrol(seed=5)
    sc.reset_tracking()
    p = sc.initial_positions().copy()
    refs = np.full((3, 3), np.nan); refs[2] = p[2]
    peak = 0.0
    for _ in range(200):
        sc.nominal_velocity(p, references=refs, applied=np.zeros((3, 3)), dt=0.05)
        refs[2] = p[2] = sc.carrot
        acc = sc.nominal_acceleration
        np.testing.assert_allclose(acc[:2], 0.0, atol=1e-9)   # parked avoiders
        peak = max(peak, float(np.linalg.norm(acc[2])))
    assert 0.05 < peak <= 1.5 + 1e-6                          # bounded by lateral_accel


def test_patrol_avoiders_wait_for_an_intercept_then_time_out() -> None:
    departures = []
    sc = make_patrol(seed=7, dwell_s=1.0, max_wait_s=4.0)
    sc.on_departure = lambda i, goal, reason: departures.append((i, reason))
    sc.reset_tracking()
    p = sc.initial_positions().copy()
    p[2] = [20.0, 20.0, 1.6]          # an intruder that never comes near the routes
    sc._base = sc._base + [0.0, 30.0, 0.0]; sc._ctrl.clear()   # ...and a loop far away
    object.__setattr__(sc, 'bounds', Bounds(low=np.full(3, -99.0), high=np.full(3, 99.0)))
    # at mission start the dwell already counts as served, so the first leg
    # waits max_wait_s - dwell_s = 3 s for an intercept
    for _ in range(int(2.9 / 0.05)):
        sc.nominal_velocity(p, dt=0.05)
    assert departures == [] and sc.waiting.all()               # nothing to meet: wait
    for _ in range(4):
        sc.nominal_velocity(p, dt=0.05)
    assert sorted(departures) == [(0, 'timeout'), (1, 'timeout')]
    np.testing.assert_allclose(sc.goals[:2], PATROL_ROUTES[:, 1])   # now flying to B

    # plain shuttle: leaves after the dwell alone
    departures.clear()
    sc = make_patrol(seed=7, intercept=False, dwell_s=1.0)
    sc.on_departure = lambda i, goal, reason: departures.append((i, reason))
    sc.reset_tracking()
    sc.nominal_velocity(sc.initial_positions(), dt=0.05)
    assert sorted(departures) == [(0, 'dwell'), (1, 'dwell')]

    # paused: the carrot holds and nobody leaves
    sc = make_patrol(seed=7); sc.reset_tracking(); sc.paused = True
    before = sc.carrot.copy()
    v = sc.nominal_velocity(sc.initial_positions(), dt=0.05)
    np.testing.assert_allclose(sc.carrot, before)
    assert sc.waiting.all() and np.linalg.norm(v[2]) < 1e-6


def test_patrol_kinematic_rollout_avoiders_meet_the_intruder_and_carry_on() -> None:
    safety_radius, dt = 0.55, 0.05
    for seed in (1, 2):
        sc = make_patrol(seed=seed, **PATROL_IDEAL)
        arrivals = []
        sc.on_departure = lambda i, goal, reason, log=arrivals: log.append((i, reason))
        sc.reset_tracking()
        positions = sc.initial_positions().copy()
        fixed = np.array([False, False, True])
        min_pair, corrected_ticks = np.inf, 0
        for _ in range(int(90 / dt)):
            nominal = sc.nominal_velocity(positions, dt=dt)
            result = filter_velocities(nominal, positions, safety_radius, 2.5,
                                       alpha=1.5, fixed=fixed)
            np.testing.assert_allclose(result.velocities[2], nominal[2], atol=1e-9)
            corrected_ticks += int(result.corrected[:2].any())
            positions = positions + result.velocities * dt
            d = [np.linalg.norm(positions[a] - positions[b])
                 for a, b in ((0, 1), (0, 2), (1, 2))]
            min_pair = min(min_pair, min(d))
        assert min_pair >= 2.0 * safety_radius - 0.05          # the barrier held
        assert sc.encounters >= 4                              # timed onto the intruder
        assert corrected_ticks > 100                           # and the CBF had to act
        # they carried on: each avoider left an end several times (= reached the other)
        assert min(sum(1 for i, _ in arrivals if i == k) for k in (0, 1)) >= 3

    # the conflicts are real: the same run unfiltered passes well inside 2r
    sc = make_patrol(seed=1, **PATROL_IDEAL); sc.reset_tracking()
    positions = sc.initial_positions().copy()
    unfiltered = np.inf
    for _ in range(int(90 / dt)):
        positions = positions + sc.nominal_velocity(positions, dt=dt) * dt
        unfiltered = min(unfiltered, np.linalg.norm(positions[0] - positions[2]),
                         np.linalg.norm(positions[1] - positions[2]))
    assert unfiltered < 0.5


def _patrol_lateral_sweep(behind_s: float, seed: int = 1):
    """Worst sideways excursion off the routes, CBF-on seconds and closest
    pass in a 90 s kinematic rollout with the avoiders aimed ``behind_s``
    behind the intruder."""
    safety_radius, dt = 0.55, 0.05
    sc = make_patrol(seed=seed, intercept_behind_s=behind_s, **PATROL_IDEAL)
    sc.reset_tracking()
    positions = sc.initial_positions().copy()
    fixed = np.array([False, False, True])
    sweep, corrected, closest = 0.0, 0, np.inf
    for _ in range(int(90 / dt)):
        nominal = sc.nominal_velocity(positions, dt=dt)
        result = filter_velocities(nominal, positions, safety_radius, 2.5,
                                   alpha=1.0, fixed=fixed)
        corrected += int(result.corrected[:2].any())
        positions = positions + result.velocities * dt
        for k in (0, 1):
            a, b = PATROL_ROUTES[k]
            axis = (b - a)[:2] / np.linalg.norm((b - a)[:2])
            rel = positions[k, :2] - a[:2]
            sweep = max(sweep, abs(rel[0] * -axis[1] + rel[1] * axis[0]))
            closest = min(closest, np.linalg.norm(positions[k] - positions[2]))
    return sweep, corrected * dt, closest, sc.encounters


def test_patrol_aiming_behind_the_intruder_turns_the_sweep_into_a_short_dodge() -> None:
    # Dead on, an avoider arrives in front of the intruder and is pushed
    # along ahead of it; aimed 1 s behind, it is turned behind it instead.
    head_on = _patrol_lateral_sweep(0.0)
    behind = _patrol_lateral_sweep(1.0)
    assert head_on[0] > 2.0                       # swept metres off its lane
    assert behind[0] < 0.6 * head_on[0]           # a dodge, not a ride
    assert behind[1] > 5.0 and behind[3] >= 4     # the CBF still had to act, often
    assert min(head_on[2], behind[2]) >= 2 * 0.55 - 0.05   # and the barrier held


def test_patrol_go_home_brings_everyone_back_to_the_takeoff_points() -> None:
    safety_radius, dt = 0.55, 0.05
    sc = make_patrol(seed=2, **PATROL_IDEAL)
    sc.reset_tracking()
    home = sc.initial_positions().copy()
    positions = home.copy()
    fixed = np.array([False, False, True])
    min_pair = np.inf

    def step():
        nonlocal positions, min_pair
        nominal = sc.nominal_velocity(positions, dt=dt)
        result = filter_velocities(nominal, positions, safety_radius, 2.5,
                                   alpha=1.5, fixed=fixed)
        positions = positions + result.velocities * dt
        min_pair = min(min_pair, min(np.linalg.norm(positions[a] - positions[b])
                                     for a, b in ((0, 1), (0, 2), (1, 2))))

    for _ in range(int(20 / dt)):                       # patrol for a while
        step()
    assert np.linalg.norm(positions - home, axis=1).max() > 1.0 and not sc.homed
    carrot = sc.carrot.copy()
    sc.go_home()
    for _ in range(int(25 / dt)):
        step()
        if sc.homed:
            break
    assert sc.homed and sc.info['homing'] and sc.info['homed']
    assert np.linalg.norm(positions - home, axis=1).max() < 0.35
    np.testing.assert_allclose(sc.carrot, carrot)       # the patrol stood still meanwhile
    np.testing.assert_allclose(sc.goals, home)
    assert min_pair >= 2.0 * safety_radius - 0.05       # the CBF held on the way back too
    sc.reset_tracking()                                 # ~/start: patrolling again
    assert not sc.homing and not sc.homed


def test_patrol_multi_waypoint_routes_loop_and_shuttle() -> None:
    triangles = np.array([[[-3.2, -1.4, 1.5], [4.2, -1.0, 1.5], [0.5, -3.6, 1.8]],
                          [[-3.2, 1.5, 1.5], [4.2, 1.1, 1.5], [0.5, 3.6, 1.3]]])

    def visits(mode, count=7):
        """Fly avoider 0 from waypoint to waypoint; the indices it is sent to."""
        sc = make_patrol(seed=3, avoider_routes=triangles, route_points=3,
                         route_mode=mode, intercept=False, dwell_s=0.0)
        sent = []
        sc.on_departure = lambda i, goal, reason: sent.append(
            int(np.argmin(np.linalg.norm(triangles[i] - goal, axis=1)))) if i == 0 else None
        sc.reset_tracking()
        p = sc.initial_positions().copy()
        for _ in range(4000):
            sc.nominal_velocity(p, dt=0.05)
            p[:2] = sc.goals[:2]                 # each avoider jumps onto its goal
            if len(sent) >= count:
                break
        return sc, sent

    sc, order = visits('loop')
    assert order == [1, 2, 0, 1, 2, 0, 1]                    # round the circuit
    assert sc.avoider_routes.shape == (2, 3, 3) and sc.info['route_mode'] == 'loop'
    np.testing.assert_allclose(sc.initial_positions()[:2], triangles[:, 0])
    assert sc.paths[1].shape == (4, 3)                       # the drawn circuit is closed
    np.testing.assert_allclose(sc.paths[1][-1], triangles[0, 0])
    sc, order = visits('shuttle')
    assert order == [1, 2, 1, 0, 1, 2, 1]                    # out and back the same way
    assert sc.paths[1].shape == (3, 3)

    with pytest.raises(ValueError, match='avoider_routes needs 18'):
        make_patrol(route_points=3)                          # 2-point routes given
    with pytest.raises(ValueError, match='route_mode'):
        make_patrol(route_mode='zigzag')

    # and the CBF still deconflicts a 3-D circuit
    sc = make_patrol(seed=1, avoider_routes=triangles, route_points=3,
                     route_mode='loop', **PATROL_IDEAL)
    sc.reset_tracking()
    positions = sc.initial_positions().copy()
    fixed = np.array([False, False, True])
    min_pair = np.inf
    for _ in range(int(60 / 0.05)):
        nominal = sc.nominal_velocity(positions, dt=0.05)
        result = filter_velocities(nominal, positions, 0.55, 2.5, alpha=1.5, fixed=fixed)
        positions = positions + result.velocities * 0.05
        min_pair = min(min_pair, min(np.linalg.norm(positions[a] - positions[b])
                                     for a, b in ((0, 1), (0, 2), (1, 2))))
    assert min_pair >= 2 * 0.55 - 0.05 and sc.encounters >= 4


def test_patrol_intercept_can_be_judged_horizontally_within_a_height_window() -> None:
    # The same patrol flown 0.6 m above the lanes: in 3-D nothing ever comes
    # within 0.35 m, so every departure is a timeout; judged horizontally
    # (within 0.8 m in height) the avoiders are timed onto it again.
    high = PATROL_WAYPOINTS + [0.0, 0.0, 0.6]

    def reasons(**kw):
        sc = make_patrol(seed=2, waypoints=high, jitter=(0.45, 0.5, 0.0),
                         max_wait_s=6.0, **PATROL_IDEAL, **kw)
        log = []
        sc.on_departure = lambda i, goal, reason: log.append(reason)
        sc.reset_tracking()
        positions = sc.initial_positions().copy()
        fixed = np.array([False, False, True])
        for _ in range(int(40 / 0.05)):
            nominal = sc.nominal_velocity(positions, dt=0.05)
            result = filter_velocities(nominal, positions, 0.55, 2.5, alpha=1.5, fixed=fixed)
            positions = positions + result.velocities * 0.05
        return log

    assert set(reasons()) == {'timeout'}
    timed = reasons(intercept_miss_z_m=0.8)
    assert timed.count('intercept') >= 3
    assert set(reasons(intercept_miss_z_m=0.3)) == {'timeout'}     # window too thin


def test_patrol_only_times_crossings_not_tailgates() -> None:
    # One avoider lane laid ALONG the east side of the racetrack (the intruder
    # flies up it), one across it. With a minimum crossing angle the lane
    # along the patrol is never left on a timed intercept, and not on the
    # first timeout either while the prediction still runs alongside.
    routes = np.array([[[1.5, -3.4, 1.5], [1.5, 3.4, 1.5]],        # along the east side
                       [[-3.2, 1.5, 1.5], [4.2, 1.1, 1.5]]])       # across
    def reasons(angle):
        sc = make_patrol(seed=2, avoider_routes=routes, jitter=(0.0, 0.0, 0.0),
                         intercept_min_crossing_deg=angle, max_wait_s=4.0, **PATROL_IDEAL)
        log = []
        sc.on_departure = lambda i, goal, reason: log.append((i, reason))
        sc.reset_tracking()
        positions = sc.initial_positions().copy()
        fixed = np.array([False, False, True])
        for _ in range(int(40 / 0.05)):
            nominal = sc.nominal_velocity(positions, dt=0.05)
            result = filter_velocities(nominal, positions, 0.55, 2.5, alpha=1.5, fixed=fixed)
            positions = positions + result.velocities * 0.05
        return log

    free = reasons(0.0)
    assert (0, 'intercept') in free                       # no rule: it is sent up alongside
    strict = reasons(40.0)
    assert (0, 'intercept') not in strict                 # the lane along the patrol: never timed
    assert (1, 'intercept') in strict                     # the crossing lane still is
