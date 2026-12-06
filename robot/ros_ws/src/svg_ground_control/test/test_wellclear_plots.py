"""Tests for the ADS-B replay figures, the video dashboard and the drawn 3-D
view (scripts/plot_wellclear.py, make_wellclear_video.py, wellclear_scene.py)
on a synthetic run -- no bag, no ROS.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

pytest.importorskip("matplotlib")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))

import plot_wellclear as pw  # noqa: E402

FT = 0.3048
SCALE, TIME_SCALE = 50.0, 5.0


def synthetic_run(pass_under_ft: float = None) -> dict:
    """A helicopter flying east at 80 kt and 600 ft AGL over the real KCPM
    photograph, drone_1 crossing its path and stopping short at 1200 ft
    until it has passed (or, with ``pass_under_ft``, flying straight under a
    helicopter that high), drone_2 parked two miles away."""
    rate, seconds = 20.0, 60.0
    wall = np.arange(0.0, seconds, 1.0 / rate)
    n = len(wall)
    heli_speed = 80.0 * pw.KT * TIME_SCALE / SCALE              # simulated m/s
    heli_z = (pass_under_ft or 600.0) * FT / SCALE
    heli = np.column_stack([-80.0 + heli_speed * wall, np.zeros(n), np.full(n, heli_z)])
    y = np.minimum(-20.0 + 0.82 * wall, -1200.0 * FT / SCALE)   # holds 1200 ft south
    passed = heli[:, 0] > 8.0
    after = np.cumsum(passed) / rate
    y = np.where(passed, y + 0.82 * after, y)
    if pass_under_ft:
        y = -20.0 + 0.82 * wall
    drone = np.column_stack([np.zeros(n), y, np.full(n, 300.0 * FT / SCALE)])
    parked = np.tile([-30.0, 20.0, 2.0], (n, 1))
    cbf = np.zeros((n, 3), dtype=bool)
    cbf[:, 0] = (np.abs(np.gradient(drone[:, 1])) < 1e-6) & ~bool(pass_under_ft)
    shot = {'avoider': 0, 't_cross': 24.0, 'offset_s': 0.5, 'bearing_deg': 90.0,
            'heading_deg': 0.0, 'start': [0.0, -20.0, 1.83], 'end': [0.0, 12.0, 1.83],
            'cross': [0.0, 0.0, 1.83], 'intruder_height': heli_z, 't_depart': 0.0,
            'state': 'done', 't_left': 0.5, 't_done': 55.0, 'outcome': 'arrived'}
    return {
        'path': '/tmp/synthetic', 'label': 'synthetic', 'names': ['drone_1', 'drone_2', 'drone_3'],
        'intruder': 2, 'seed': 7, 't0': 1000.0, 'track': 'kcpm_r22_pattern',
        'title': 'synthetic pass', 'source': {'aircraft_type': 'R22', 'icao_hex': 'abc123',
                                              'registration': 'N1', 'provider': 'test',
                                              'start_utc': '2024-06-01T00:00:00Z',
                                              'duration_s': 300.0},
        'reference': {'airport': 'KCPM'}, 'scale': SCALE, 'time_scale': TIME_SCALE,
        'origin': [0.0, 0.0, 0.0], 'radius': 1000 * FT / SCALE, 'half_height': 500 * FT / SCALE,
        'smooth_radius': 1.1225 * 1000 * FT / SCALE, 'prediction': 'path', 'lookahead_s': 12.0,
        'ceiling': 400 * FT / SCALE, 'floor': 60 * FT / SCALE,
        'avoider_speed': 0.82, 'intruder_median_speed': heli_speed, 'speed_ratio': 5.0,
        'shots': [shot], 't': wall.copy(), 'wall': wall, 'cbf': cbf,
        'xyz': np.stack([drone, parked, heli], axis=1),
    }


def test_real_units_come_back_from_the_replay_scale() -> None:
    run = synthetic_run()
    r = pw.real(run)
    assert r['radius_ft'] == pytest.approx(1000.0) and r['half_height_ft'] == pytest.approx(500.0)
    assert r['ceiling_ft'] == pytest.approx(400.0)
    assert r['t'][-1] == pytest.approx(run['wall'][-1] * TIME_SCALE)     # the helicopter's clock
    np.testing.assert_allclose(r['feet'][:, 2, 2], 600.0)                # its height, ft AGL
    assert np.median(r['speed_kt'][:, 2]) == pytest.approx(80.0, rel=0.01)
    assert np.percentile(r['speed_kt'][:, 0], 95) == pytest.approx(0.82 * 10 / pw.KT, rel=0.03)
    # the drone held 1200 ft from the track, 300 ft below the helicopter
    assert r['horizontal'][0].min() == pytest.approx(1200.0, abs=1.0)
    np.testing.assert_allclose(r['vertical'][0], 300.0)
    assert r['margin'][0].min() == pytest.approx(1.2, abs=1e-3)


def test_encounters_and_summary_tell_a_clean_run_from_a_violation() -> None:
    run = synthetic_run()
    enc = pw.encounters(run)
    assert len(enc) == 1 and enc[0]['corrected'] and enc[0]['by'] == 'distance'
    assert enc[0]['margin'] == pytest.approx(1.2, abs=1e-3)
    s = pw.summary(run)
    assert s['inside_s'] == 0.0 and s['violations'] == 0 and s['shots'] == 1
    assert s['closest_margin'] == pytest.approx(1.2, abs=1e-3)
    assert s['cruise_kt'] == pytest.approx(s['track_median_kt'] / 5.0, rel=0.03)
    assert s['max_height_ft'] <= 400.0
    # the same lane flown straight through, timed onto a helicopter at 600 ft: inside
    bad = synthetic_run()
    bad['xyz'][:, 0, 1] = -16.0 + 0.82 * bad['wall']
    worst = pw.summary(bad)
    assert worst['inside_s'] > 8.0 and worst['violations'] == 1
    assert worst['closest_margin'] == pytest.approx(0.6, abs=0.01)       # 300 ft of 500 ft
    # ...and under one at 950 ft it is clear by height alone
    under = synthetic_run(pass_under_ft=950.0)
    e = pw.encounters(under)[0]
    assert e['by'] == 'height' and e['margin'] == pytest.approx(1.3, abs=1e-3)
    assert pw.summary(under)['inside_s'] == 0.0


def test_lookahead_footprint_tapers_ahead_of_the_helicopter() -> None:
    run = synthetic_run()
    k = 200
    outline = pw.lookahead_footprint(run, k)
    heli = run['xyz'][k, 2, :2]
    assert outline[:, 0].min() == pytest.approx(heli[0], abs=1e-6)       # starts at it
    # full width at the helicopter, nothing left 12 s (simulated) ahead
    assert np.abs(outline[:, 1]).max() == pytest.approx(run['smooth_radius'], rel=0.01)
    tip = outline[np.argmax(outline[:, 0])]
    assert tip[0] == pytest.approx(heli[0] + 12.0 * run['intruder_median_speed'], rel=0.02)
    assert abs(tip[1]) < 0.1
    run['lookahead_s'] = 0.0
    assert pw.lookahead_footprint(run, k) is None


def test_figures_are_written(tmp_path) -> None:
    run = synthetic_run()
    one = tmp_path / 'run.png'
    s = pw.plot_run(run, str(one))
    assert one.stat().st_size > 50_000 and s['inside_s'] == 0.0
    other = synthetic_run(pass_under_ft=950.0)
    other['seed'] = 8
    out = tmp_path / 'aggregate.png'
    totals = pw.plot_aggregate([run, other], str(out))
    assert out.stat().st_size > 50_000
    assert totals[0]['runs'] == 2 and totals[0]['shots'] == 2 and totals[0]['inside_s'] == 0.0


def test_dashboard_and_caption_carry_real_numbers() -> None:
    import make_wellclear_video as mv
    run = synthetic_run()
    dash = mv.Dashboard(run, 690, 1032)
    try:
        image = dash.draw(390, 'replay')                      # the helicopter abeam
        assert image.shape == (1032, 690, 3) and image.std() > 5.0
        assert dash.clock.get_text() == '01:37 / 04:59'      # 19.5 s simulated, 5x
        assert '1.20x' in dash.status.get_text()
        lines = [text for text, _ in dash.caption(390, 'replay')]
        assert lines[0] == 'WELL CLEAR: 1000 ft horizontally or 500 ft vertically'
        assert 'below 400 ft AGL' in lines[1] and '1/5' in lines[1]
        assert '1:50' in lines[2] and '5x' in lines[2]
        assert lines[3] == 'Helicopter 80 kt at 600 ft AGL'
        assert lines[4].startswith('drone_1: 300 ft AGL, 1,') and '300 ft below' in lines[4]
        assert mv.clock(125.0) == '02:05'
    finally:
        dash.plt.close(dash.fig)


def test_drawn_scene_fits_the_flight_into_its_window() -> None:
    pytest.importorskip("cv2")
    from wellclear_scene import SceneView, default_camera
    run = synthetic_run()
    camera = default_camera(run, 1920, 1080)
    px, depth = camera.project(run['xyz'].reshape(-1, 3))
    assert np.all(depth > 0.0)
    # everything flown lands left of the dashboard and below the caption
    assert px[:, 0].min() > 0.0 and px[:, 0].max() < 0.63 * 1920
    assert px[:, 1].min() > 0.22 * 1080 and px[:, 1].max() < 1080
    view = SceneView(run, pw.track_file(run), lookahead=pw.lookahead_footprint)
    a, b = view.frame(100), view.frame(700)
    assert a.shape == (1080, 1920, 3) and a.dtype == np.uint8
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 0.05      # things moved
    # the aerial photograph is on the ground (not just the plain surround)
    from wellclear_scene import SURROUND
    off_surround = np.abs(a.astype(int) - np.array(SURROUND)).sum(axis=2) > 40
    assert off_surround.mean() > 0.02 and a.max() > 200
