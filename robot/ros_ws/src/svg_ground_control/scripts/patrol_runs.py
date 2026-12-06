#!/usr/bin/env python3
"""Fly the patrol demo N times in SIMULATION, one rosbag per run, then plot.

    cd ~/AirStack/robot/ros_ws && sws
    python3 src/svg_ground_control/scripts/patrol_runs.py --runs 8 --duration 75

For every run this starts ground_control.launch.py itself (patrol config, a
different patrol seed, `record_bag:=true`), waits for odometry, calls
~/takeoff and ~/start, lets the mission run for --duration seconds, calls
~/land, waits for touchdown and stops the launch so the bag is closed. At the
end scripts/plot_patrol.py draws every run and the aggregate figure.

With --video every run also gets <bag>/patrol_video.mp4: the Isaac view full
screen with the live trajectory dashboard over it (make_patrol_video.py).
For that the Isaac launcher must have been started with
SVG_VIDEO_DIR=/isaac-sim/AirStack/robot/ros_ws/bags/_isaac_frames (and, for
1080p, SVG_VIEWPORT=1920x1080): this script tells it when to record by
writing the `record` file there, which both containers see through the
bind-mounted repo.

Needs the sim and the per-drone interfaces already up (experiment.md A7:
Isaac with NUM_ROBOTS=3, then launch_sim_interfaces.sh 3) and NO other
commander running -- stop yours first.

The same script flies the ADS-B replay demo (experiment.md A8): give it the
replay config and a track, and --duration 0 to fly each run until the
helicopter reaches the end of its recorded track. It then uses
plot_wellclear.py and make_wellclear_video.py instead of the patrol ones.

    python3 src/svg_ground_control/scripts/patrol_runs.py --runs 8 --seed 101 \
        --config src/svg_ground_control/config/adsb_replay.yaml \
        --launch-arg adsb_track:=kcpm_r22_pattern --duration 0 --prefix adsb_kcpm

SIMULATION ONLY. The script takes off without asking, so it refuses to arm
anything unless every drone in the commander's status reports mode "sim".
Fly real drones by hand with the commands in experiment.md.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
        self.patrol_pub = self.create_publisher(String, '/svg/patrol_command', 10)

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


def set_recording(args, name) -> None:
    """Tell the Isaac launcher to record frames into ``name`` (None = stop)."""
    control = os.path.join(args.frames_dir, 'record')
    if name is None:
        try:
            os.remove(control)
        except OSError:
            pass
        return
    os.makedirs(args.frames_dir, exist_ok=True)
    with open(control, 'w') as f:
        f.write(name + '\n')


def fly_once(op: Operator, args, seed: int, log_path: str):
    """One run. Returns (bag directory, frames directory or None), or None if
    the run was abandoned."""
    frames = None
    before = set(os.listdir(args.bag_dir)) if os.path.isdir(args.bag_dir) else set()
    cmd = ['ros2', 'launch', 'svg_ground_control', 'ground_control.launch.py',
           f'config:={args.config}', 'use_mocap:=false', 'use_led:=false',
           f'scenario_seed:={seed}', 'record_bag:=true', f'bag_dir:={args.bag_dir}',
           f'bag_prefix:={args.prefix}',
           f'use_foxglove_bridge:={"true" if args.foxglove else "false"}'] \
        + list(args.launch_arg)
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

        args.scenario = status.get('scenario')
        if args.video:
            if args.camera:
                os.makedirs(args.frames_dir, exist_ok=True)
                with open(os.path.join(args.frames_dir, 'camera'), 'w') as f:
                    f.write(args.camera + '\n')
                op.spin_for(0.6)
            # Film from before the climb to after touchdown: the takeoff and
            # the landing are where the altitude changes.
            frames = os.path.join(args.frames_dir, f'seed{seed}_{int(time.time())}')
            set_recording(args, os.path.basename(frames))
            op.spin_for(1.0)
            if not os.path.exists(os.path.join(frames, 'frames.csv')):
                print('    NO FRAMES are being recorded — was Isaac started with '
                      f'SVG_VIDEO_DIR pointing at {args.frames_dir}? Flying without video.',
                      flush=True)
                set_recording(args, None)
                frames = None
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
        began = time.time()
        # --duration 0: until the scenario says it is finished (adsb_replay:
        # the end of the recorded track), ten minutes at most.
        end = began + (args.duration if args.duration > 0.0 else 600.0)
        while time.time() < end:
            op.spin_for(min(5.0 if args.duration > 0.0 else 1.0,
                            max(0.1, end - time.time())))
            s = op.fresh_status()
            if proc.poll() is not None or s is None:
                print('    the commander went away mid-run', flush=True)
                return None
            if s.get('fence_breached'):
                print('    geofence breached — ending this run', flush=True)
                break
            if args.duration <= 0.0 and s.get('scenario_info', {}).get('finished'):
                op.spin_for(1.5)
                break
        info = (op.fresh_status() or {}).get('scenario_info', {})
        if 'shot_counts' in info:
            print(f'    flown {time.time() - began:.0f} s: "{info.get("track")}" replayed '
                  f'to {info.get("replay_time_s")} of {info.get("replay_duration_s")} s, '
                  f'shots per avoider {info.get("shot_counts")}', flush=True)
        else:
            print(f'    flown {time.time() - began:.0f} s: intruder lap '
                  f'{info.get("lap", "?")}, {info.get("encounters", "?")} timed departures',
                  flush=True)
        if not args.no_home and 'homed' in info:
            # Back over the takeoff points, so the landing comes down where
            # the takeoff went up (into the clearing, not into the trees).
            op.patrol_pub.publish(String(data='home'))
            homed = op.wait('everyone back at its takeoff point', lambda: (
                op.fresh_status() or {}).get('scenario_info', {}).get('homed', False),
                args.home_timeout)
            print('    home: ' + ('all three back at their takeoff points' if homed
                                  else f'not all back in {args.home_timeout:.0f} s — '
                                       'landing anyway'), flush=True)
            op.spin_for(1.0)
    finally:
        if flew and proc.poll() is None:
            ok, message = op.call('land')
            print(f'    land: {message}', flush=True)
            op.wait('touchdown', lambda: op.states()
                    and all(s == 'IDLE' for s in op.states()), 60.0)
            op.spin_for(1.0)
            set_recording(args, None)
        set_recording(args, None)
        stop_launch(proc)
        log.close()
    new = sorted(d for d in set(os.listdir(args.bag_dir)) - before
                 if d.startswith(args.prefix + '_'))
    return (os.path.join(args.bag_dir, new[-1]), frames) if new else None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', type=int, default=6)
    parser.add_argument('--duration', type=float, default=75.0,
                        help='seconds of mission per run (after ~/start); 0 = until '
                             'the scenario reports it is finished (adsb_replay)')
    parser.add_argument('--launch-arg', action='append', default=[],
                        help='extra ground_control.launch.py argument, repeatable '
                             '(e.g. adsb_track:=ktts_ec35_loops)')
    parser.add_argument('--home-timeout', type=float, default=45.0,
                        help='seconds to wait for everyone to be back at its '
                             'takeoff point before landing')
    parser.add_argument('--camera', default='',
                        help='with --video: Isaac camera for these runs, '
                             '"ex,ey,ez,tx,ty,tz[,focal_mm]" (written to the '
                             "launcher's camera control file)")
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
    parser.add_argument('--no-home', action='store_true',
                        help='land where the mission ends instead of flying back '
                             'to the takeoff points first')
    parser.add_argument('--video', action='store_true',
                        help='also record the Isaac viewport and write '
                             '<bag>/patrol_video.mp4 (see the module docstring)')
    parser.add_argument('--frames-dir', default=None,
                        help="the Isaac launcher's SVG_VIDEO_DIR as seen from here "
                             '(default: <bag-dir>/_isaac_frames)')
    parser.add_argument('--keep-frames', action='store_true',
                        help='keep the recorded frames after the video is written')
    args = parser.parse_args(argv)
    if args.frames_dir is None:
        args.frames_dir = os.path.join(args.bag_dir, '_isaac_frames')

    if args.config is None:
        from ament_index_python.packages import get_package_share_directory
        args.config = os.path.join(get_package_share_directory('svg_ground_control'),
                                   'config', 'patrol_helicopter.yaml')
    os.makedirs(args.bag_dir, exist_ok=True)
    first_seed = args.seed if args.seed is not None else int(time.time()) % 100000

    rclpy.init(args=[])     # our own arguments are not ROS remap rules
    op = Operator()
    op.spin_for(2.0)
    if op.fresh_status() is not None:
        print('A swarm_commander is already running on this domain — stop it '
              '(Ctrl-C its launch) and try again.', file=sys.stderr)
        return 1

    bags, videos = [], []
    try:
        for k in range(args.runs):
            seed = first_seed + k
            print(f'run {k + 1}/{args.runs}: seed {seed}', flush=True)
            result = fly_once(op, args, seed, f'/tmp/patrol_run_{k + 1}.log')
            if result is None:
                print(f'    no bag from this run (log: /tmp/patrol_run_{k + 1}.log)',
                      flush=True)
            else:
                bag, frames = result
                print(f'    bag: {bag}', flush=True)
                bags.append(bag)
                replay = getattr(args, 'scenario', '') == 'adsb_replay'
                if frames is not None and not any(
                        name.startswith('frame_') for name in os.listdir(frames)):
                    # frames.csv but no pictures: Isaac is stepping without
                    # rendering (a locked-up GPU does that).
                    print('    Isaac recorded NO pictures (is its renderer alive? '
                          'nvidia-smi)' + ('; drawing the view from the bag instead'
                                           if replay else ''), flush=True)
                    shutil.rmtree(frames, ignore_errors=True)
                    frames = None
                if args.video and frames is None and replay:
                    # No footage: make_wellclear_video.py draws the 3-D view itself.
                    videos.append((bag, None, subprocess.Popen(
                        [sys.executable, os.path.join(HERE, 'make_wellclear_video.py'), bag],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
                if frames is not None:
                    # Build the video while the next run flies (one core's
                    # worth of work; the sim has the rest).
                    composer = ('make_wellclear_video.py'
                                if getattr(args, 'scenario', '') == 'adsb_replay'
                                else 'make_patrol_video.py')
                    videos.append((bag, frames, subprocess.Popen(
                        [sys.executable, os.path.join(HERE, composer), bag, frames],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
            op.spin_for(3.0)          # let the old commander's nodes leave the graph
    except KeyboardInterrupt:
        print('interrupted', flush=True)
    finally:
        op.destroy_node()
        rclpy.shutdown()

    print(f'{len(bags)} of {args.runs} runs recorded', flush=True)
    status = 0 if bags else 1
    for bag, frames, composer in videos:
        output, _ = composer.communicate()
        print(output.strip().splitlines()[-1] if output.strip()
              else f'{bag}: the video composer printed nothing', flush=True)
        if composer.returncode == 0 and frames and not args.keep_frames:
            shutil.rmtree(frames, ignore_errors=True)
        elif composer.returncode != 0:
            print(f'    video failed (frames kept in {frames}):\n{output}', flush=True)
        status = status or composer.returncode
    if bags and not args.no_plot:
        plotter = ('plot_wellclear.py' if getattr(args, 'scenario', '') == 'adsb_replay'
                   else 'plot_patrol.py')
        status = subprocess.call([sys.executable, os.path.join(HERE, plotter),
                                  '--each'] + bags) or status
    return status


if __name__ == '__main__':
    raise SystemExit(main())
