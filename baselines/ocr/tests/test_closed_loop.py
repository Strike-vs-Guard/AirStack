"""Flight (ocr_teleop.py's per-step logic, no ROS) in a closed loop with a point drone in a box room:
the unfiltered pilot hits a wall, the stub-filtered one does not. Checks the wiring between pilot,
virtual heading, scan, filter and disturbance estimator, not OCR's network.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as oc  # noqa: E402
import ocr_teleop as ot  # noqa: E402

KEYS = Path(__file__).resolve().parents[2] / "keys" / "planar_keys.json"
HALF = 4.0  # room half width (m)


def room_points(step=0.05):
    a = np.arange(-HALF, HALF, step)
    z = np.arange(0.0, 8.0, step)
    walls = []
    for sign in (-1, 1):
        y, zz = np.meshgrid(a, z)
        walls.append(np.stack([np.full(y.size, sign * HALF), y.ravel(), zz.ravel()], 1))
        walls.append(np.stack([y.ravel(), np.full(y.size, sign * HALF), zz.ravel()], 1))
    return np.vstack(walls)


def fly(model, tmp_path, lag_s=0.3):
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"governed": {"speed_max": 5.0}, "speed_share": 0.4, "yaw_share": 1.0,
                                    "yaw_rate_max_deg": 45.0, "control_dt": 0.05}))
    args = argparse.Namespace(keys=str(KEYS), settings=str(settings), speed_share=None, model=model, device="cpu")
    f = ot.Flight(args, oc.OCRConfig())
    pts = room_points()
    pos, vel, yaw = np.array([0.0, 0.0, 2.0]), np.zeros(3), 0.0
    f.start(pos, yaw)
    t, closest = 0.0, math.inf
    while not f.done():
        t += f.dt
        rec = f.step(t, pos, vel, yaw, (0, 0, math.sin(yaw / 2), math.cos(yaw / 2)), (t - 0.05, pts))
        target = rec["u"]
        for _ in range(10):  # first-order velocity tracking (PX4 stand-in), 5 ms substeps
            vel = vel + (target - vel) * (0.005 / lag_s)
            pos = pos + vel * 0.005
            closest = min(closest, HALF - np.abs(pos[:2]).max())
        yaw = f.pilot.yaw  # perfect yaw tracking
    return f, closest


def test_unfiltered_pilot_hits_the_wall(tmp_path):
    _, closest = fly("none", tmp_path)
    assert closest < 0.0


def test_stub_filter_keeps_clear(tmp_path):
    pytest.importorskip("torch")
    f, closest = fly("stub", tmp_path)
    inter = np.array([s["intervening"] for s in f.steps])
    dst = np.array([s["dst"] for s in f.steps])
    assert closest > 0.1, closest
    assert 0.05 < inter.mean() < 0.9
    assert np.all(dst[:, 1] < 1e-6) or np.allclose(dst[0], [0.5, 1.0])  # heading disturbance 0 once estimated
    assert dst[-1, 1] < 1e-6
