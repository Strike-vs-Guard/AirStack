"""Commander-level tests for the patrol demo: scenario wiring, the random
seed, the helicopter markers and the yaw-frame velocity output for sim drones.

Constructs the real ``SwarmCommander`` with parameter overrides (no launch
file, no interfaces), like test_runtime_params.py. Run it on a ROS domain no
live commander is using.
"""

from __future__ import annotations

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from rclpy.parameter import Parameter  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from svg_ground_control.swarm_commander import (  # noqa: E402
    HELICOPTER_BODY_MESH, HELICOPTER_ROTOR_MESH, FlightState, SwarmCommander)

PATROL = dict(
    scenario='patrol', drone_modes='sim,sim,sim', helicopter_drones='drone_3',
    arena_low=[-3.6, -4.0, 0.9], arena_high=[4.6, 4.0, 2.4],
    patrol_waypoints=[1.5, -0.6, 1.5, 1.5, 1.6, 1.5, 1.0, 3.0, 1.5, -0.2, 3.0, 1.5,
                      -0.6, 1.0, 1.5, -0.6, -1.2, 1.5, -0.2, -3.0, 1.5, 1.0, -3.0, 1.5],
    patrol_avoider_routes=[-3.2, -1.4, 1.5, 4.2, -1.0, 1.5,
                           -3.2, 1.5, 1.5, 4.2, 1.1, 1.5],
    velocity_heading_kp=1.5, sim_velocity_command_frame='body',
    takeover_twins=False)


@pytest.fixture(scope="module", autouse=True)
def _rclpy_session():
    rclpy.init()
    yield
    rclpy.shutdown()


def make_commander(**params) -> SwarmCommander:
    merged = dict(PATROL)
    merged.update(params)
    return SwarmCommander(
        parameter_overrides=[Parameter(k, value=v) for k, v in merged.items()])


class _Capture:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


def test_patrol_wiring_seed_and_status() -> None:
    node = make_commander(scenario_seed=5)
    try:
        assert node.scenario_name == 'patrol' and node.scenario_seed == 5
        targets = [d.takeoff_target for d in node.drones]
        np.testing.assert_allclose(targets[0], [-3.2, -1.4, 1.5])
        np.testing.assert_allclose(targets[1], [-3.2, 1.5, 1.5])
        status = node.build_status()
        assert status['scenario_seed'] == 5
        assert status['scenario_info']['intruder_index'] == 2
        assert [d['avatar'] for d in status['drones']] == ['drone', 'drone', 'helicopter']
        # the scenario exempts its own intruder while the mission runs
        assert node.scenario.cbf_exempt_indices == [2]
        # operator commands
        node.patrol_callback(String(data='pause'))
        assert node.scenario.paused
        node.patrol_callback(String(data='resume'))
        assert not node.scenario.paused
        before = node.scenario.loop_points(laps=2.0).copy()
        node.patrol_callback(String(data='reseed 99'))
        assert node.scenario_seed == 99
        assert np.abs(node.scenario.loop_points(laps=2.0) - before).max() > 0.05
    finally:
        node.destroy_node()

    same = make_commander(scenario_seed=5)
    other = make_commander(scenario_seed=6)
    try:
        # the intruder's takeoff point is part of the seeded loop
        np.testing.assert_allclose(same.drones[2].takeoff_target, targets[2])
        assert np.linalg.norm(other.drones[2].takeoff_target - targets[2]) > 1e-3
    finally:
        same.destroy_node()
        other.destroy_node()


def test_negative_seed_draws_a_fresh_one_per_launch() -> None:
    a = make_commander(scenario_seed=-1)
    b = make_commander(scenario_seed=-1)
    try:
        assert a.scenario_seed >= 0 and b.scenario_seed >= 0
        assert a.scenario_seed != b.scenario_seed          # 24 bits of os.urandom
        assert a.build_status()['scenario_seed'] == a.scenario_seed
    finally:
        a.destroy_node()
        b.destroy_node()


def test_yawing_sim_drones_requires_the_body_frame_output() -> None:
    with pytest.raises(ValueError, match='sim_velocity_command_frame'):
        make_commander(sim_velocity_command_frame='world')
    with pytest.raises(ValueError, match='world|body'):
        make_commander(sim_velocity_command_frame='sideways')
    # no yaw control -> the plain world-frame output is still allowed
    node = make_commander(velocity_heading_kp=0.0, sim_velocity_command_frame='world')
    node.destroy_node()


def test_sim_velocity_is_rotated_into_the_yaw_frame_and_yaw_follows_the_path() -> None:
    node = make_commander(scenario_seed=5)
    try:
        intruder = node.drones[2]
        capture = _Capture()
        intruder.cmd_pub = capture
        intruder.state = FlightState.ACTIVE
        intruder.position = np.array([1.5, -0.6, 1.5])
        half = np.sqrt(0.5)
        intruder.orientation = (0.0, 0.0, half, half)       # nose on +Y (yaw 90 deg)
        node.scenario._headings[2] = np.pi / 2.0             # ...which is the heading asked
        now = node.get_clock().now()
        node.publish_command(intruder, np.array([1.0, 0.0, 0.2]), np.zeros(3), now)
        msg = capture.messages[-1]
        # world +X is to the RIGHT of a drone facing +Y: body (forward, left) = (0, -1)
        np.testing.assert_allclose(
            [msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z],
            [0.0, -1.0, 0.2], atol=1e-9)
        assert abs(msg.twist.angular.z) < 1e-9               # already on heading
        np.testing.assert_allclose(intruder.published, [1.0, 0.0, 0.2])   # book-keeping stays ENU
        # heading error -> a capped yaw rate toward it
        node.scenario._headings[2] = np.pi
        node.publish_command(intruder, np.zeros(3), np.zeros(3), now)
        assert capture.messages[-1].twist.angular.z == pytest.approx(1.0)  # capped (max 1 rad/s)

        # world frame, no yaw control: the command goes out untouched
        plain = make_commander(velocity_heading_kp=0.0, sim_velocity_command_frame='world')
        try:
            d = plain.drones[2]
            d.cmd_pub = capture
            d.state = FlightState.ACTIVE
            d.position = np.array([1.5, -0.6, 1.5])
            d.orientation = (0.0, 0.0, half, half)
            plain.publish_command(d, np.array([1.0, 0.0, 0.2]), np.zeros(3), now)
            msg = capture.messages[-1]
            np.testing.assert_allclose(
                [msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z],
                [1.0, 0.0, 0.0], atol=1e-9)
        finally:
            plain.destroy_node()
    finally:
        node.destroy_node()


def test_helicopter_drone_is_drawn_with_its_own_mesh_and_a_rotor() -> None:
    node = make_commander(scenario_seed=5)
    try:
        capture = _Capture()
        node.viz_pub = capture
        for k, d in enumerate(node.drones):
            d.position = np.array([float(k), 0.0, 1.5])
            d.state = FlightState.ACTIVE
        node.publish_markers(node.get_clock().now())
        markers = capture.messages[-1].markers
        bodies = {m.id // 10: m for m in markers if m.ns == 'body'}
        assert bodies[2].mesh_resource == HELICOPTER_BODY_MESH
        assert bodies[0].mesh_resource != HELICOPTER_BODY_MESH
        # authored nose +X / up +Z: drawn with the drone's own orientation
        assert bodies[2].pose.orientation.w == pytest.approx(1.0)
        rotors = [m for m in markers if m.ns == 'rotor']
        assert len(rotors) == 1 and rotors[0].mesh_resource == HELICOPTER_ROTOR_MESH
        assert rotors[0].pose.position.z > bodies[2].pose.position.z + 0.2   # on the mast
        # the patrol loop and both avoider routes are drawn
        assert len([m for m in markers if m.ns == 'path']) == 3
    finally:
        node.destroy_node()


def test_sim_velocity_lead_pushes_the_command_ahead_of_its_own_change() -> None:
    node = make_commander(scenario_seed=5, velocity_heading_kp=0.0,
                          sim_velocity_command_frame='world',
                          sim_velocity_lead_s=0.5, sim_velocity_lead_max_mps=1.5)
    try:
        d = node.drones[0]
        capture = _Capture()
        d.cmd_pub = capture
        d.state = FlightState.ACTIVE
        d.position = np.array([-3.2, -1.4, 1.5])
        now = node.get_clock().now()

        def sent(v):
            node.publish_command(d, np.array(v, dtype=float), np.zeros(3), now)
            t = capture.messages[-1].twist.linear
            return np.array([t.x, t.y, t.z])

        # steady command: once the start-up step has faded, nothing is added
        for _ in range(25):
            out = sent([1.0, 0.0, 0.0])
        np.testing.assert_allclose(out, [1.0, 0.0, 0.0], atol=1e-3)
        # the command starts falling at 2 m/s^2 (0.1 m/s per 0.05 s tick): the
        # drone is told to slow down by lead * rate MORE than the command says
        v = 1.0
        for _ in range(8):
            v -= 0.1
            out = sent([v, 0.0, 0.0])
        assert out[0] == pytest.approx(v - 0.5 * 2.0, abs=0.05)
        np.testing.assert_allclose(d.published, [v, 0.0, 0.0])     # book-keeping: un-led
        # a step is capped at sim_velocity_lead_max_mps
        out = sent([v + 3.0, 0.0, 0.0])
        assert out[0] == pytest.approx(v + 3.0 + 1.5, abs=1e-6)
        # live-tunable, and 0 switches it off
        assert node.set_parameters([Parameter('sim_velocity_lead_s', value=0.0)])[0].successful
        d.command_rate[:] = 0.0
        np.testing.assert_allclose(sent([0.3, 0.0, 0.0]), [0.3, 0.0, 0.0], atol=1e-9)
        assert not node.set_parameters(
            [Parameter('sim_velocity_lead_s', value=-1.0)])[0].successful
    finally:
        node.destroy_node()
