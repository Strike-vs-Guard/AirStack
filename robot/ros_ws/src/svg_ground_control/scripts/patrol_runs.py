#!/usr/bin/env python3
"""Fly the patrol demo N times in SIMULATION, one rosbag per run, then plot.

    cd ~/AirStack/robot/ros_ws && sws
    python3 src/svg_ground_control/scripts/patrol_runs.py --runs 8 --duration 75

For every run this starts ground_control.launch.py itself (patrol config, a
different patrol seed, `record_bag:=true`), waits for odometry, calls
~/takeoff and ~/start, lets the mission run for --duration seconds, calls
~/land, waits for touchdown and stops the launch so the bag is closed. At the
end scripts/plot_patrol.py draws every run and the aggregate figure.

Needs the sim and the per-drone interfaces already up (experiment.md A7:
Isaac with NUM_ROBOTS=3, then launch_sim_interfaces.sh 3) and NO other
commander running -- stop yours first.

SIMULATION ONLY. The script takes off without asking, so it refuses to arm
anything unless every drone in the commander's status reports mode "sim".
Fly real drones by hand with the commands in experiment.md.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

HERE = os.path.dirname(os.path.abspath(__file__))


class Operator(Node):
    """Just enough of an operator: the status topic and the lifecycle services."""

    def __init__(self):
        super().__init__('patrol_runs')
        self.status = None
        self.status_time = 0.0
        self.create_subscription(String, '/svg/commander_status', self._on_status, 10)
        self.clients_ = {name: self.create_client(Trigger, f'/swarm_commander/{name}')
                         for name in ('takeoff', 'start', 'land')}

    def _on_status(self, msg: String):
        try:
            self.status = json.loads(msg.data)
            self.status_time = time.time()
        except ValueError:
            pass

    def spin_for(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.1)

    def wait(self, what: str, predicate, timeout: float) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.2)
            if predicate():
                return True
        print(f'    timed out waiting for {what} ({timeout:.0f} s)', flush=True)
        return False

    def fresh_status(self):
        return self.status if time.time() - self.status_time < 1.5 else None

    def call(self, name: str, timeout: float = 10.0):
        client = self.clients_[name]
        if not client.wait_for_service(timeout_sec=timeout):
            return False, f'/swarm_commander/{name} not available'
        future = client.call_async(Trigger.Request())
        end = time.time() + timeout
        while time.time() < end and not future.done():
            rclpy.spin_once(self, timeout_sec=0.1)
        if not future.done():
            return False, 'no reply'
        return bool(future.result().success), future.result().message

    def states(self) -> list:
        s = self.fresh_status()
        return [d['state'] for d in s['drones']] if s else []


def stop_launch(proc, grace: float = 25.0):
    """Ctrl-C the launch (so the bag recorder writes metadata.yaml) and wait."""
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGINT)
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def fly_once(op: Operator, args, seed: int, log_path: str):
    """One run. Returns the bag directory, or None if the run was abandoned."""
    before = set(os.listdir(args.bag_dir)) if os.path.isdir(args.bag_dir) else set()
    cmd = ['ros2', 'launch', 'svg_ground_control', 'ground_control.launch.py',
           f'config:={args.config}', 'use_mocap:=false', 'use_led:=false',
           f'scenario_seed:={seed}', 'record_bag:=true', f'bag_dir:={args.bag_dir}',
           f'bag_prefix:={args.prefix}',
           f'use_foxglove_bridge:={"true" if args.foxglove else "false"}']
    log = open(log_path, 'w')
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    op.status = None
    flew = False
    try:
        def odometry_ready():
            s = op.fresh_status()
            return bool(s) and s.get('pid') and all(d['odom_fresh'] for d in s['drones'])
        if not op.wait('the commander and fresh odometry on every drone',
                       odometry_ready, 60.0):
            return None
        status = op.fresh_status()
        modes = [d['mode'] for d in status['drones']]
        if any(m != 'sim' for m in modes):
            print(f'    REFUSED: drone modes are {modes}; this script only flies an '
                  'all-sim run', flush=True)
            return None
        if status.get('scenario_seed') != seed:
            print(f'    another commander is answering (seed {status.get("scenario_seed")} '
                  f'!= {seed}) — stop it first', flush=True)
            return None

        ok, message = op.call('takeoff')
        print(f'    takeoff: {message}', flush=True)
        if not ok:
            return None
        flew = True
        if not op.wait('every drone holding its takeoff point',
                       lambda: op.states() and all(s == 'ACTIVE' for s in op.states()),
                       90.0):
            return None
        op.spin_for(args.settle)
        ok, message = op.call('start')
        print(f'    start: {message}', flush=True)
        if not ok:
            return None
        end = time.time() + args.duration
        while time.time() < end:
            op.spin_for(min(5.0, max(0.1, end - time.time())))
            s = op.fresh_status()
            if proc.poll() is not None or s is None:
                print('    the commander went away mid-run', flush=True)
                return None
            if s.get('fence_breached'):
                print('    geofence breached — ending this run', flush=True)
                break
        info = (op.fresh_status() or {}).get('scenario_info', {})
        print(f'    flown {args.duration:.0f} s: intruder lap {info.get("lap", "?")}, '
              f'{info.get("encounters", "?")} timed departures', flush=True)
    finally:
        if flew and proc.poll() is None:
            ok, message = op.call('land')
            print(f'    land: {message}', flush=True)
            op.wait('touchdown', lambda: op.states()
                    and all(s == 'IDLE' for s in op.states()), 60.0)
            op.spin_for(1.0)
        stop_launch(proc)
        log.close()
    new = sorted(d for d in set(os.listdir(args.bag_dir)) - before
                 if d.startswith(args.prefix + '_'))
    return os.path.join(args.bag_dir, new[-1]) if new else None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', type=int, default=6)
    parser.add_argument('--duration', type=float, default=75.0,
                        help='seconds of mission per run (after ~/start)')
    parser.add_argument('--settle', type=float, default=2.0,
                        help='seconds to hover between takeoff and start')
    parser.add_argument('--seed', type=int, default=None,
                        help='seed of the first run (then +1 per run); default: '
                             'from the clock, so batches differ')
    parser.add_argument('--config', default=None,
                        help='commander config (default: the installed '
                             'patrol_helicopter.yaml)')
    parser.add_argument('--bag-dir', default=os.path.expanduser(
        '~/AirStack/robot/ros_ws/bags'))
    parser.add_argument('--prefix', default='patrol')
    parser.add_argument('--foxglove', action='store_true',
                        help='also start foxglove_bridge in each run, to watch')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args(argv)

    if args.config is None:
        from ament_index_python.packages import get_package_share_directory
        args.config = os.path.join(get_package_share_directory('svg_ground_control'),
                                   'config', 'patrol_helicopter.yaml')
    os.makedirs(args.bag_dir, exist_ok=True)
    first_seed = args.seed if args.seed is not None else int(time.time()) % 100000

    rclpy.init()
    op = Operator()
    op.spin_for(2.0)
    if op.fresh_status() is not None:
        print('A swarm_commander is already running on this domain — stop it '
              '(Ctrl-C its launch) and try again.', file=sys.stderr)
        return 1

    bags = []
    try:
        for k in range(args.runs):
            seed = first_seed + k
            print(f'run {k + 1}/{args.runs}: seed {seed}', flush=True)
            bag = fly_once(op, args, seed, f'/tmp/patrol_run_{k + 1}.log')
            if bag is None:
                print(f'    no bag from this run (log: /tmp/patrol_run_{k + 1}.log)',
                      flush=True)
            else:
                print(f'    bag: {bag}', flush=True)
                bags.append(bag)
            op.spin_for(3.0)          # let the old commander's nodes leave the graph
    except KeyboardInterrupt:
        print('interrupted', flush=True)
    finally:
        op.destroy_node()
        rclpy.shutdown()

    print(f'{len(bags)} of {args.runs} runs recorded')
    if bags and not args.no_plot:
        return subprocess.call([sys.executable, os.path.join(HERE, 'plot_patrol.py'),
                                '--each'] + bags)
    return 0 if bags else 1


if __name__ == '__main__':
    raise SystemExit(main())
