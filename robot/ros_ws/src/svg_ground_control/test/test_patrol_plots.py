"""Tests for the patrol figures and the video dashboard (scripts/plot_patrol.py,
scripts/make_patrol_video.py) on a synthetic run -- no bag, no ROS.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

pytest.importorskip("matplotlib")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))

import plot_patrol as pp  # noqa: E402


def synthetic_run(seconds: float = 30.0, rate: float = 20.0) -> dict:
    """An avoider crossing lane A1-B1 with a 1 m sidestep around an intruder
    hovering just off the lane; a second avoider parked far away."""
    t = np.arange(0.0, seconds, 1.0 / rate)
    n = len(t)
    route = np.array([[[-3.0, 0.0, 1.5], [3.0, 0.0, 1.5]],
                      [[-3.0, 4.0, 1.5], [3.0, 4.0, 1.5]]])
    s = np.clip((t - 5.0) / 10.0, 0.0, 1.0)                 # leaves at 5 s, arrives at 15 s
    bump = np.exp(-((s - 0.5) / 0.15) ** 2)
    avoider = np.column_stack([-3.0 + 6.0 * s, 1.0 * bump, np.full(n, 1.5)])
    parked = np.tile(route[1, 0], (n, 1))
    intruder = np.tile([0.0, -0.2, 1.5], (n, 1))
    cbf = np.zeros((n, 3), dtype=bool)
    cbf[:, 0] = bump > 0.1
    return {
        'path': '/tmp/synthetic', 'label': 'synthetic', 'names': ['drone_1', 'drone_2', 'drone_3'],
        'intruder': 2, 'radius': 0.55, 'seed': 7, 'scenario': 'patrol', 'modes': ['sim'] * 3,
        't0': 1000.0, 't': t, 'xyz': np.stack([avoider, parked, intruder], axis=1),
        'cbf': cbf, 'routes': route,
        'fence': np.array([[-4.5, -5.2, 0.0], [5.5, 5.0, 3.0]]),
    }


def closest(run: dict) -> float:
    """The true closest approach of avoider 0 to the intruder (m)."""
    return float(np.linalg.norm(run['xyz'][:, 0] - run['xyz'][:, 2], axis=1).min())


def test_encounters_find_the_corrected_pass_and_its_closest_approach() -> None:
    run = synthetic_run()
    enc = pp.encounters(run)
    assert len(enc) == 1 and enc[0]['avoider'] == 0 and enc[0]['corrected']
    assert 0.9 < closest(run) < 1.2                         # inside the 1.1 m keep-out or near it
    assert enc[0]['distance'] == pytest.approx(closest(run), abs=1e-9)
    assert 8.0 < enc[0]['t'] < 12.0                         # around mid-lane
    # a fly-by that the CBF never touched and that stays wide is not a pass
    run['cbf'][:] = False
    run['xyz'][:, 2, 1] = -1.5                              # now well clear
    assert closest(run) > pp.PASS_CLOSE_FACTOR * 1.1
    assert pp.encounters(run) == []


def test_legs_run_from_the_end_left_to_the_end_reached() -> None:
    run = synthetic_run()
    out = pp.legs(run, 0, 0)
    assert len(out) == 1 and out[0]['forward']
    leg = out[0]
    assert leg['s'][0] < 0.5 and leg['s'][-1] > 5.5        # end to end of a 6 m lane
    assert leg['e'].max() == pytest.approx(1.0, abs=0.02)   # the sidestep, to the left
    assert abs(leg['e'][0]) < 0.05 and abs(leg['e'][-1]) < 0.05
    # flown the other way the same sidestep is to the RIGHT of travel
    back = dict(run)
    back['xyz'] = run['xyz'][::-1].copy()
    back['cbf'] = run['cbf'][::-1].copy()
    mirrored = pp.legs(back, 0, 0)
    assert len(mirrored) == 1 and not mirrored[0]['forward']
    assert mirrored[0]['e'].min() == pytest.approx(-1.0, abs=0.02)
    assert pp.legs(run, 1, 1) == []                         # the parked one flew no leg


def test_figures_are_written(tmp_path) -> None:
    run = synthetic_run()
    single = tmp_path / 'run.png'
    result = pp.plot_run(run, str(single))
    assert single.stat().st_size > 20000
    assert result['closest'] == pytest.approx(closest(run), abs=1e-9)
    aggregate = tmp_path / 'all.png'
    result = pp.plot_aggregate([run, synthetic_run()], str(aggregate))
    assert aggregate.stat().st_size > 20000
    assert len(result['encounters']) == 2 and result['legs'] == 2
    assert result['below'] == 2 * int(closest(run) < 1.1)


def test_video_dashboard_draws_the_state_at_a_sample(tmp_path) -> None:
    pytest.importorskip("cv2")
    import make_patrol_video as mv

    run = synthetic_run()
    dash = mv.Dashboard(run, 346, 516)
    early = dash.draw(20, 1.0, 'mission')
    assert early.shape == (516, 346, 3)
    assert dash.status.get_text().startswith('0 passes')
    late = dash.draw(len(run['t']) - 1, 29.9, 'mission')
    assert '1 passes' in dash.status.get_text()
    assert f'closest {closest(run):.2f} m' in dash.status.get_text()
    assert np.abs(late.astype(int) - early.astype(int)).sum() > 0     # the trails grew
    assert dash.draw(10 ** 6, 99.0, 'landing').shape == early.shape   # clamped, no error
    dash.plt.close(dash.fig)

    # frames.csv -> only the frames that exist, with their wall times
    frames = tmp_path / 'frames'
    frames.mkdir()
    (frames / 'frames.csv').write_text('index,wall_time,sim_time\n0,1000.5,1.0\n1,1000.6,1.1\n')
    (frames / 'frame_000001.jpg').write_bytes(b'x')
    assert mv.read_frames(str(frames)) == [(1000.6, str(frames / 'frame_000001.jpg'))]


def test_agl_floor_note_states_the_floor_only_when_the_run_had_one() -> None:
    pytest.importorskip("cv2")
    import make_patrol_video as mv
    from PIL import Image

    assert mv.floor_caption(0.0, 1.5, 'mission') == []          # no floor, no claim
    lines = mv.floor_caption(1.0, 1.42, 'mission')
    assert lines[0] == ('AGL floor protected at 1.0 m', True)
    assert any('1.42 m' in text for text, _ in lines)            # what was actually flown
    assert any('takeoff' in text for text, _ in mv.floor_caption(1.0, 1.42, 'landing'))

    run = synthetic_run()
    assert mv.Dashboard(run, 346, 516).floor == 0.0              # this run's fence floor is the ground
    run['fence'] = np.array([[-4.5, -5.2, 1.0], [5.5, 5.0, 3.0]])
    dash = mv.Dashboard(run, 346, 516)
    dash.draw(len(run['t']) - 1, 29.9, 'mission')
    assert dash.floor == 1.0 and dash.lowest == pytest.approx(1.5)
    frame = Image.new('RGB', (960, 540), (40, 90, 40))
    before = np.asarray(frame).copy()
    mv.draw_caption(frame, mv.floor_caption(dash.floor, dash.lowest, 'mission'), 540)
    changed = np.argwhere(np.abs(np.asarray(frame).astype(int) - before).sum(axis=2) > 0)
    assert len(changed) and changed[:, 0].min() > 270 and changed[:, 1].max() < 600   # bottom-left


def test_legs_follow_a_three_waypoint_circuit() -> None:
    route = np.array([[-3.0, 0.0, 1.5], [3.0, 0.0, 1.5], [0.0, 3.0, 1.5]])
    t = np.arange(0.0, 30.0, 0.05)
    # A -> B -> C -> A at constant speed, 10 s a leg, 0.5 m left of the line mid-leg
    xy = np.zeros((len(t), 2))
    for k, time in enumerate(t):
        leg = int(time // 10) % 3
        u = (time % 10) / 10.0
        a, b = route[leg, :2], route[(leg + 1) % 3, :2]
        axis = (b - a) / np.linalg.norm(b - a)
        xy[k] = a + u * (b - a) + 0.5 * np.sin(np.pi * u) * np.array([-axis[1], axis[0]])
    run = synthetic_run()
    run.update(t=t, xyz=np.stack([np.column_stack([xy, np.full(len(t), 1.5)]),
                                  np.tile([9.0, 9.0, 1.5], (len(t), 1)),
                                  np.tile([-9.0, 9.0, 1.5], (len(t), 1))], axis=1),
               cbf=np.zeros((len(t), 3), dtype=bool),
               routes=np.array([route, route + [20.0, 0.0, 0.0]]), route_mode='loop')
    out = pp.legs(run, 0, 0)
    assert [leg['segment'] for leg in out] == [(0, 1), (1, 2), (2, 0)]
    for leg in out:
        assert leg['e'].max() == pytest.approx(0.5, abs=0.02) and leg['e'].min() > -0.05
        assert leg['s'][0] < 0.5
    assert [leg['forward'] for leg in out] == [True, True, False]
