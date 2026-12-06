"""Commander-level tests for the ADS-B replay demo: wiring of the scenario and
the well-clear filter, the drones' ceiling, the speed caps, and the real
control loop flown against a simple plant.

Constructs the real ``SwarmCommander`` from config/adsb_replay.yaml (no launch
file, no interfaces). Run it on a ROS domain no live commander is using.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import yaml

rclpy = pytest.importorskip("rclpy")

from rclpy.parameter import Parameter  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from visualization_msgs.msg import Marker  # noqa: E402

from svg_ground_control.swarm_commander import FlightState, SwarmCommander  # noqa: E402
from svg_ground_control.wellclear import inside_cylinder  # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'config', 'adsb_replay.yaml')
FT = 0.3048 / 50.0          # simulated metres per real foot at the config's 1:50


@pytest.fixture(scope="module", autouse=True)
def _rclpy_session():
    rclpy.init()
    yield
    rclpy.shutdown()


def make_commander(**params) -> SwarmCommander:
    merged = yaml.safe_load(open(CONFIG))['swarm_commander']['ros__parameters']
    merged.update(scenario_seed=101, takeover_twins=False)
    merged.update(params)
    return SwarmCommander(
        parameter_overrides=[Parameter(k, value=v) for k, v in merged.items()])


class _Sink:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


def test_config_is_the_stated_well_clear_at_scale() -> None:
    node = make_commander()
    try:
        spec = node.wellclear
        assert spec.radius == pytest.approx(1000 * FT, abs=1e-3)
        assert spec.half_height == pytest.approx(500 * FT, abs=1e-3)
        assert spec.ceiling == pytest.approx(400 * FT, abs=1e-3)      # drones' ceiling
        assert spec.floor == pytest.approx(60 * FT, abs=1e-3)
        sc = node.scenario
        assert node.scenario_name == 'adsb_replay'
        # one fifth of the helicopter's median speed, and that is the cap
        assert sc.avoider_speed == pytest.approx(sc.track.median_speed / 5.0)
        # automatic look-ahead: leave the keep-out at 0.8 of the cap
        assert spec.exit_speed == pytest.approx(0.8 * sc.speed_cap, rel=1e-6)
        status = node.build_status()
        json.dumps(status, allow_nan=False)
        info = status['scenario_info']
        assert info['track'] == 'kcpm_r22_pattern' and info['scale'] == 50.0
        assert info['track_source']['icao_hex'] == 'a623fb'
        clear = status['cbf']['wellclear']
        assert clear['prediction'] == 'path'
        assert clear['radius_m'] == pytest.approx(6.096)
        assert status['fence']['ceiling_m'] == pytest.approx(2.438)
        assert [d['avatar'] for d in status['drones']] == ['drone', 'drone', 'helicopter']
        # the ceiling holds the drones, not the helicopter
        assert node.keep_in_box(node.drones[0])[1][2] == pytest.approx(2.438)
        assert node.keep_in_box(node.drones[2])[1][2] == pytest.approx(9.0)
        # pause / resume / home on the shared command topic; no reseed here
        node.patrol_callback(String(data='pause'))
        assert sc.paused
        node.patrol_callback(String(data='resume'))
        node.patrol_callback(String(data='reseed 5'))
        assert node.scenario_seed == 101
        node.patrol_callback(String(data='home'))
        assert sc.homing
    finally:
        node.destroy_node()
    other = make_commander(adsb_track_file='kcdc_r44_circuits')
    try:
        assert other.scenario.track.meta['name'] == 'kcdc_r44_circuits'
        assert other.scenario.avoider_speed > 0.7             # a faster helicopter
    finally:
        other.destroy_node()
    with pytest.raises(FileNotFoundError):
        make_commander(adsb_track_file='nope')
    with pytest.raises(ValueError, match='velocity|path'):
        make_commander(cbf_intruder_prediction='guess')


def _fly(node, seconds=None, lag=0.5, heli_lag=0.35):
    """The node's own control loop against first-order-lag drones."""
    sc = node.scenario
    count = len(node.drones)
    pos = sc.initial_positions().copy()
    vel = np.zeros((count, 3))
    for k, d in enumerate(node.drones):
        d.cmd_pub = _Sink()
        d.state = FlightState.ACTIVE
        d.hold_target = pos[k].copy()

    def feed():
        now = node.get_clock().now()
        for k, d in enumerate(node.drones):
            d.position = pos[k].copy()
            d.velocity = vel[k].copy()
            d.last_odom_time = now

    feed()

    class Response:
        success = False
        message = ''
    assert node.handle_start(None, Response()).success
    spec = node.wellclear
    dt = node.control_dt
    log = {'inside_s': 0.0, 'margin': np.inf, 'top': -np.inf, 'bottom': np.inf,
           'speed': 0.0, 'heli_speed': 0.0, 'caps': set()}
    seconds = sc.track.duration if seconds is None else seconds
    for _ in range(int(seconds / dt)):
        feed()
        node.control_loop()
        log['caps'].add(round(node._speed_cap, 3))
        for i, d in enumerate(node.drones):
            vel[i] += (d.published - vel[i]) * dt / (heli_lag if i == count - 1 else lag)
        pos += vel * dt
        for i in range(count - 1):
            off = pos[i] - pos[-1]
            log['inside_s'] += dt * bool(inside_cylinder(off, spec.radius, spec.half_height))
            log['margin'] = min(log['margin'], max(np.hypot(off[0], off[1]) / spec.radius,
                                                   abs(off[2]) / spec.half_height))
            log['speed'] = max(log['speed'], float(np.linalg.norm(node.drones[i].published)))
        log['heli_speed'] = max(log['heli_speed'], float(np.linalg.norm(node.drones[-1].published)))
        log['top'] = max(log['top'], pos[:-1, 2].max())
        log['bottom'] = min(log['bottom'], pos[:-1, 2].min())
    log['pos'] = pos
    return log


@pytest.mark.parametrize('track', ['kcpm_r22_pattern', 'kcdc_r44_circuits'])
def test_replay_keeps_the_drones_well_clear_below_their_ceiling(track) -> None:
    node = make_commander(adsb_track_file=track)
    node.get_logger().set_level(50)
    try:
        sc = node.scenario
        log = _fly(node)
        assert log['inside_s'] == 0.0                     # never inside 1000 ft / 500 ft
        assert log['margin'] > 1.0
        assert log['top'] <= 400 * FT + 0.05              # below 400 ft AGL
        assert log['bottom'] >= 60 * FT - 0.05
        # five times slower than the helicopter, and never faster than that
        assert log['speed'] <= sc.avoider_speed + 1e-6
        assert log['heli_speed'] > 4.0 * sc.avoider_speed
        assert log['caps'] == {round(sc.speed_cap, 3)}
        shots = [s for history in sc.shots for s in history]
        assert len(shots) >= 3                                    # shot again after the first
        assert sum(s['outcome'] in ('arrived', 'late') for s in shots) >= 2
        # ...and spread along the recording, not bunched in one stretch of it
        crossings = sorted(s['t_cross'] for s in shots)
        assert crossings[-1] - crossings[0] > 0.4 * sc.track.duration
        assert node.build_status()['scenario_info']['spread'] == 'uniform'
        # the helicopter flew its track
        assert np.linalg.norm(log['pos'][-1] - sc.track.position(sc.replay_time)) < 1.0
    finally:
        node.destroy_node()


def test_velocity_only_prediction_is_not_enough_for_drones_this_slow() -> None:
    # Documented limitation, pinned: with the look-ahead drawn from the
    # helicopter's velocity alone, the same replay puts a drone inside the
    # cylinder (its turns come too late to get out of the way).
    node = make_commander(adsb_track_file='kcdc_r44_circuits',
                          cbf_intruder_prediction='velocity')
    node.get_logger().set_level(50)
    try:
        log = _fly(node)
        assert log['inside_s'] > 0.5 and log['margin'] < 0.95
    finally:
        node.destroy_node()


def test_transit_cap_outside_the_mission_and_exempt_cap_for_the_helicopter() -> None:
    node = make_commander()
    node.get_logger().set_level(50)
    try:
        sc = node.scenario
        for k, d in enumerate(node.drones):
            d.cmd_pub = _Sink()
            d.state = FlightState.ACTIVE
            d.position = sc.initial_positions()[k] + [3.0, 0.0, 0.0]
            d.velocity = np.zeros(3)
            d.hold_target = sc.initial_positions()[k].copy()
            d.last_odom_time = node.get_clock().now()
        node.control_loop()                               # holding, no mission
        assert node._speed_cap == pytest.approx(3.0)      # cbf_transit_max_speed_mps
        assert np.linalg.norm(node.drones[0].published) > sc.avoider_speed
    finally:
        node.destroy_node()


def test_takeoff_climbs_before_it_moves_sideways() -> None:
    node = make_commander()
    node.get_logger().set_level(50)
    try:
        d = node.drones[0]
        for other in node.drones:
            other.cmd_pub = _Sink()
            other.position = np.array([0.0, 5.0 * node.drones.index(other), 0.07])
            other.velocity = np.zeros(3)
            other.last_odom_time = node.get_clock().now()
        d.state = FlightState.ASCEND
        d.hold_target = np.array([20.0, 0.0, 2.0])
        node.control_loop()
        np.testing.assert_allclose(d.published[:2], 0.0, atol=1e-6)     # straight up
        assert d.published[2] > 0.3
        d.position = np.array([0.0, 0.0, 1.45])                          # off the ground
        d.last_odom_time = node.get_clock().now()
        node.control_loop()
        assert d.published[0] > 1.0
    finally:
        node.destroy_node()


def test_helicopter_keep_out_is_drawn_as_the_cylinder() -> None:
    node = make_commander()
    try:
        sink = _Sink()
        node.viz_pub = sink
        for k, d in enumerate(node.drones):
            d.position = np.array([10.0 * k, 0.0, 2.0])
            d.state = FlightState.ACTIVE
        node.mission_active = True
        node.publish_markers(node.get_clock().now())
        keepouts = {m.id // 10: m for m in sink.messages[-1].markers
                    if m.ns == 'safety_radius'}
        assert keepouts[0].type == Marker.SPHERE
        assert keepouts[2].type == Marker.CYLINDER
        assert keepouts[2].scale.x == pytest.approx(2 * 6.096)
        assert keepouts[2].scale.z == pytest.approx(2 * 3.048)
        # the whole track and one lane per avoider
        assert len([m for m in sink.messages[-1].markers if m.ns == 'path']) == 3
    finally:
        node.destroy_node()
