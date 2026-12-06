"""adsb_replay: the scaled track and the scenario that shoots drones across it."""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pytest

from svg_ground_control.adsb_replay import (
    FT, KT, AdsbReplayScenario, ReplayTrack, resolve_track_file)
from svg_ground_control.scenarios import Bounds, make_scenario

TRACKS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tracks')
BOUNDS = Bounds(low=np.array([-45.0, -45.0, 0.3]), high=np.array([45.0, 68.0, 9.0]))


def circle(radius_m=800.0, speed_mps=40.0, agl_m=200.0, duration=400.0, dt=1.0) -> dict:
    """A synthetic track in real units: a level left-hand circle."""
    t = np.arange(0.0, duration + 1e-9, dt)
    angle = speed_mps * t / radius_m
    return {'name': 'circle', 'title': 'synthetic circle', 't_s': t.tolist(),
            'east_m': (radius_m * np.cos(angle)).tolist(),
            'north_m': (radius_m * np.sin(angle)).tolist(),
            'agl_m': np.full_like(t, agl_m).tolist()}


def scenario(seed=1, data=None, **kwargs) -> AdsbReplayScenario:
    track = ReplayTrack(data or circle(), scale=50.0, time_scale=5.0)
    kwargs.setdefault('keepout_m', 6.8)
    return AdsbReplayScenario(3, BOUNDS, 1.0, np.random.default_rng(seed), 0.55,
                              track=track, **kwargs)


def test_track_is_scaled_in_space_and_time() -> None:
    track = ReplayTrack(circle(), scale=50.0, time_scale=5.0, origin=(1.0, 2.0, 0.0))
    assert track.duration == pytest.approx(80.0)                 # 400 s at 5x
    position, velocity, acceleration = track.state(10.0)         # = 50 s real
    angle = 40.0 * 50.0 / 800.0
    np.testing.assert_allclose(
        position, [1.0 + 16.0 * np.cos(angle), 2.0 + 16.0 * np.sin(angle), 4.0], atol=2e-3)
    # 40 m/s real is 4 m/s here (1:50 in space, 5x in time)
    assert np.linalg.norm(velocity) == pytest.approx(4.0, rel=5e-3)
    assert track.median_speed == pytest.approx(4.0, rel=5e-3)
    # the captions get the real figures back
    assert track.real_speed_kt(track.median_speed) == pytest.approx(40.0 / KT, rel=5e-3)
    assert track.real_feet(4.0) == pytest.approx(200.0 / FT)
    assert track.real_seconds(track.duration) == pytest.approx(400.0)
    # centripetal acceleration v^2 / r, towards the centre
    assert np.linalg.norm(acceleration) == pytest.approx(1.0, rel=0.05)
    # the ends stand still
    np.testing.assert_allclose(track.state(-1.0)[1], 0.0)
    np.testing.assert_allclose(track.state(500.0)[0], track.state(80.0)[0])
    low = ReplayTrack(circle(agl_m=5.0), scale=50.0, time_scale=5.0, min_height=0.5)
    assert low.state(3.0)[0][2] == pytest.approx(0.5)            # touchdown -> low pass


def test_avoiders_fly_a_fifth_of_the_helicopters_speed() -> None:
    sc = scenario(speed_ratio=5.0)
    assert sc.avoider_speed == pytest.approx(0.8, rel=5e-3)
    assert sc.speed_cap == pytest.approx(0.8, rel=5e-3)
    assert sc.cbf_exempt_indices == [2]
    assert scenario(speed_ratio=0.0).avoider_speed == 1.0        # the configured speed
    info = sc.info
    json.dumps(info, allow_nan=False)                            # status-safe
    assert info['scale'] == 50.0 and info['time_scale'] == 5.0
    assert info['avoider_speed_kt'] == pytest.approx(info['intruder_median_speed_kt'] / 5.0,
                                                     abs=0.1)


def test_first_shots_come_from_different_directions_and_follow_the_seed() -> None:
    sc = scenario(seed=7)
    a, b = (history[0] for history in sc.shots)
    layout = sc.initial_positions()
    np.testing.assert_allclose(layout[0], a['start'])
    np.testing.assert_allclose(layout[1], b['start'])
    np.testing.assert_allclose(layout[2], sc.track.position(0.0))
    for shot in (a, b):
        # start outside the keep-out of the point it is aimed at, cross the
        # helicopter's heading at 50-130 degrees
        assert np.linalg.norm((shot['start'] - shot['cross'])[:2]) >= 1.5 * 6.8 - 1e-6
        assert 50.0 <= abs(shot['bearing_deg']) <= 130.0
        lane = (shot['end'] - shot['start'])[:2]
        heading = np.radians(shot['heading_deg'])
        cos = lane @ [np.cos(heading), np.sin(heading)] / np.linalg.norm(lane)
        assert abs(np.degrees(np.arccos(cos)) - abs(shot['bearing_deg'])) < 1e-6
        # timed to be at the crossing point with the helicopter
        reach = np.linalg.norm((shot['cross'] - shot['start'])[:2]) / sc.avoider_speed
        assert shot['t_depart'] + reach + 0.5 == pytest.approx(
            shot['t_cross'] + shot['offset_s'], abs=1e-6)
    lanes = [(s['end'] - s['start'])[:2] for s in (a, b)]
    cos = lanes[0] @ lanes[1] / (np.linalg.norm(lanes[0]) * np.linalg.norm(lanes[1]))
    assert cos <= 0.5                                            # not the same direction
    again = scenario(seed=7).shots
    np.testing.assert_allclose(again[0][0]['start'], a['start'])
    other = scenario(seed=8).shots
    assert np.linalg.norm(other[0][0]['start'] - a['start']) > 0.1


def test_shot_is_flown_and_followed_by_the_next() -> None:
    sc = scenario(seed=3)
    positions = sc.initial_positions().copy()
    sc.reset_tracking()
    left = [None, None]
    dt = 0.05
    for k in range(int(sc.track.duration / dt)):
        v = sc.nominal_velocity(positions, dt=dt)
        positions += v * dt                                      # perfect drones
        for i in range(2):
            history = sc.shots[i]
            if left[i] is None and history[0]['t_left'] is not None:
                left[i] = history[0]['t_left']
                # still on its start point until the timed departure
                assert left[i] == pytest.approx(history[0]['t_depart'], abs=dt + 1e-9)
    for i in range(2):
        history = sc.shots[i]
        assert history[0]['outcome'] == 'arrived'
        assert len(history) >= 2                                 # shot again from there
        assert history[1]['t_cross'] > history[0]['t_cross']
    # the intruder is on the track (one 0.05 s tick of 4 m/s behind it), nose along it
    np.testing.assert_allclose(positions[2], sc.track.position(sc.replay_time), atol=0.25)
    heading = sc.track.state(sc.replay_time - 0.05)[1]
    assert sc.headings[2] == pytest.approx(np.arctan2(heading[1], heading[0]), abs=0.05)
    assert sc.finished is False and sc.replay_time == pytest.approx(sc.track.duration, abs=0.1)
    for _ in range(40):
        sc.nominal_velocity(positions, dt=dt)
    assert sc.finished


def test_pause_home_and_the_path_ahead() -> None:
    sc = scenario(seed=3)
    positions = sc.initial_positions().copy()
    sc.reset_tracking()
    for _ in range(100):
        positions += sc.nominal_velocity(positions, dt=0.05) * 0.05
    path = sc.intruder_path(2, positions[2] + [0.3, 0.0, 0.0])
    assert sc.intruder_path(0, positions[0]) is None             # an avoider has none
    points, velocities = path(np.array([0.0, 2.0]))
    np.testing.assert_allclose(points[0], positions[2] + [0.3, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(points[1] - points[0],
                               sc.track.position(7.0) - sc.track.position(5.0), atol=1e-9)
    np.testing.assert_allclose(velocities[1], sc.track.state(7.0)[1])
    sc.paused = True
    t = sc.replay_time
    v = sc.nominal_velocity(positions, dt=0.05)
    assert sc.replay_time == t and np.linalg.norm(v[2]) < 0.2    # stands on the track
    assert sc.intruder_path(2, positions[2]) is None
    sc.paused = False
    sc.go_home()
    assert sc.speed_cap is None                                  # the commander's transit cap
    home = sc.initial_positions()
    for _ in range(4000):
        positions += sc.nominal_velocity(positions, dt=0.05) * 0.05
        if sc.homed:
            break
    assert sc.homed and np.abs(positions - home).max() < 0.4


def test_track_must_fit_the_arena() -> None:
    with pytest.raises(ValueError, match='does not fit the arena'):
        scenario(data=circle(radius_m=4000.0))
    with pytest.raises(ValueError, match='uniform'):
        bad = circle()
        bad['t_s'][5] += 0.3
        ReplayTrack(bad)


def test_registered_and_resolvable() -> None:
    track = ReplayTrack(circle())
    sc = make_scenario('adsb_replay', 3, 1.0, BOUNDS, 0.55, seed=4, track=track,
                       keepout_m=6.8)
    assert isinstance(sc, AdsbReplayScenario)
    path = resolve_track_file('kcpm_r22_pattern', [TRACKS])
    assert path.endswith('kcpm_r22_pattern.json')
    with pytest.raises(FileNotFoundError):
        resolve_track_file('no_such_track', [TRACKS])


@pytest.mark.parametrize('path', sorted(glob.glob(os.path.join(TRACKS, '*.json'))))
def test_shipped_tracks_are_real_and_replayable(path) -> None:
    data = json.load(open(path))
    source = data['source']
    # provenance travels with the track
    assert source['icao_hex'] and source['start_utc'] and source['url'].startswith('https://')
    assert data['reference']['airport'] and data['reference']['ground_elevation_ft_msl'] is not None
    track = ReplayTrack(data, scale=50.0, time_scale=5.0, min_height=0.5)
    assert track.duration == pytest.approx(120.0)                # 10 min at 5x
    # a helicopter: 45-90 kt, below 1500 ft AGL, within a few km
    assert 45.0 <= track.real_speed_kt(track.median_speed) <= 90.0
    assert track.real_feet(track.high[2]) < 1500.0
    assert np.all(track.high[:2] - track.low[:2] < 70.0)
    image = data['imagery']
    assert os.path.isfile(os.path.join(TRACKS, image['file']))
    assert image['west_m'] < min(data['east_m']) and image['east_m'] > max(data['east_m'])
    assert image['south_m'] < min(data['north_m']) and image['north_m'] > max(data['north_m'])
    for seed in (101, 102):
        sc = AdsbReplayScenario(3, BOUNDS, 1.0, np.random.default_rng(seed), 0.55,
                                track=track, keepout_m=6.84, conflict_height=2.44 + 3.42)
        assert sc.avoider_speed == pytest.approx(track.median_speed / 5.0)
        assert len(sc.shots) == 2


def _crossing_times(spread: str, seeds, data=None) -> list:
    """Crossing times of every shot actually flown, perfect drones."""
    times = []
    for seed in seeds:
        sc = scenario(seed=seed, data=data, spread=spread,
                      slot_phase=(seed * 0.6180339887498949) % 1.0,
                      conflict_height=0.0)
        positions = sc.initial_positions().copy()
        sc.reset_tracking()
        for _ in range(int(sc.track.duration / 0.05)):
            positions += sc.nominal_velocity(positions, dt=0.05) * 0.05
        times += [s['t_cross'] for history in sc.shots for s in history
                  if s['t_left'] is not None]
    return times


def test_uniform_spread_puts_the_shots_evenly_along_the_whole_track() -> None:
    sc = scenario(seed=5, slot_phase=0.25, shots_per_run=2)
    slots = sc.slots
    assert [len(times) for times in slots] == [2, 2]
    merged = sorted(t for times in slots for t in times)
    np.testing.assert_allclose(np.diff(merged), np.diff(merged)[0])     # equal spacing...
    assert merged[0] < 0.3 * sc.track.duration < 0.8 * sc.track.duration < merged[-1]
    assert slots[0][0] < slots[1][0] < slots[0][1] < slots[1][1]         # ...dealt in turn
    # every first shot is aimed at its slot
    for history, times in zip(sc.shots, slots):
        assert abs(history[0]['t_cross'] - times[0]) < 4.0
    # another phase moves all of them; no phase given = drawn from the seed
    other = scenario(seed=5, slot_phase=0.75).slots
    assert other[0][0] - slots[0][0] == pytest.approx(0.5 * np.diff(merged)[0])
    assert scenario(seed=5).slots == scenario(seed=5).slots != scenario(seed=6).slots
    assert scenario(seed=5, spread='earliest').slots == [[], []]
    with pytest.raises(ValueError, match='uniform'):
        scenario(spread='clustered')

    # Over a batch of consecutive seeds the crossings cover the replay evenly:
    # six equal stretches after the lead-in, none empty and none hogging them.
    duration = sc.track.duration
    uniform = np.histogram(_crossing_times('uniform', range(101, 109)),
                           bins=6, range=(0.14 * duration, duration))[0]
    assert uniform.min() >= 2 and uniform.max() <= 0.3 * uniform.sum()
    assert uniform.sum() >= 28                                           # ~2 per drone and run


def test_earliest_spread_bunches_on_the_low_part_of_a_track() -> None:
    # A track that is low (in the drones' way) for one fifth of its length:
    # 'earliest' goes for that part, 'uniform' does not care.
    data = circle()
    t = np.asarray(data['t_s'])
    low = (t > 150.0) & (t < 230.0)
    data['agl_m'] = np.where(low, 150.0, 400.0).tolist()
    earliest, uniform = [], []
    for seed in range(101, 105):
        for spread, out in (('earliest', earliest), ('uniform', uniform)):
            sc = scenario(seed=seed, data=data, spread=spread, conflict_height=5.0)
            out += [s['intruder_height'] < 5.0 for history in sc.shots for s in history]
    assert np.mean(earliest) > 0.9 and np.mean(uniform) < 0.6
