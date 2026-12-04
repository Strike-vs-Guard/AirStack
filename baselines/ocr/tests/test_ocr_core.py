"""Offline checks of the OCR baseline's pieces (no ROS, no checkpoint).

    python -m pytest baselines/ocr/tests -q
The cvxpy checks (QP and upstream SafetyFilter equivalence) skip without cvxpy; the pilot check skips
without a recorded PixelHJ flight (PIXELHJ_FLIGHT, default ~/Development/PixelHJ/results/flights/k182_net).
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr_core as oc  # noqa: E402

FLIGHT = Path(os.environ.get("PIXELHJ_FLIGHT", Path.home() / "Development/PixelHJ/results/flights/k182_net")) / "flight.npz"


# ---------------------------------------------------------------------------------------- pilot

@pytest.mark.skipif(not FLIGHT.exists(), reason=f"no recorded flight {FLIGHT}")
def test_pilot_reproduces_filtered_teleop():
    """Same keys, pilot velocity, world target and yaw reference as filtered_teleop.py recorded,
    given the recorded measured heading; forced take-off steps hold the key clock (skipped).
    """
    d = np.load(FLIGHT, allow_pickle=True)
    settings = json.loads(str(d["settings_json"]))
    segments = json.loads(str(d["keys_json"]))
    script = oc.KeyScript(tuple(s["keys"] for s in segments), tuple(float(s["seconds"]) for s in segments))
    pilot = oc.Pilot(script, settings["governed"]["speed_max"], settings["speed_share"],
                     math.radians(settings["yaw_rate_max_deg"]), settings["yaw_share"], settings["control_dt"])
    free = ~d["step_forced"]
    pilot.start(float(d["step_yaw_ref"][free][0]))
    n = 0
    for k in np.flatnonzero(free):
        s = pilot.step(float(d["step_heading"][k]))
        assert s.keys == d["step_keys"][k]
        assert s.key_t == pytest.approx(d["step_key_t"][k], abs=1e-9)
        np.testing.assert_allclose(s.axes, d["step_axes"][k])
        np.testing.assert_allclose(s.body_velocity, d["step_pilot_velocity"][k], atol=1e-12)
        np.testing.assert_allclose(s.desired, d["step_desired"][k], atol=1e-9)
        assert s.yaw_ref == pytest.approx(d["step_yaw_ref"][k], abs=1e-9)
        assert s.yaw_rate == pytest.approx(d["step_yaw_rate"][k], abs=1e-12)
        n += 1
    assert n > 1000


def test_planar_keys_drop_vertical():
    script = oc.load_key_script(Path(__file__).resolve().parents[2] / "keys" / "planar_keys.json")
    assert not any(set(k) & set("rf") for k in script.keys)
    run6 = Path.home() / "Development/PixelHJ/scripts/airstack/run6_keys.json"
    if run6.exists():
        r = oc.load_key_script(run6)
        assert script.duration == r.duration - sum(s for k, s in zip(r.keys, r.seconds) if set(k) & set("rf"))


# ----------------------------------------------------------------------------------------- scan

def wall_points(x: float, ys=(-5, 5), zs=(0, 8), step=0.02) -> np.ndarray:
    y, z = np.meshgrid(np.arange(*ys, step), np.arange(*zs, step))
    return np.stack([np.full(y.size, x), y.ravel(), z.ravel()], 1)


def test_scan_wall_ahead_and_heading():
    p = oc.ScanParams(focus_radius=math.inf)
    pts = wall_points(3.0)
    pos = np.array([0.0, 0.0, 2.0])
    thetas = np.linspace(-math.pi, math.pi, p.num_rays, endpoint=False)
    scan = oc.planar_scan(pts, pos, 0.0, p)
    assert scan[50] == pytest.approx(2.8, abs=0.02)  # theta 0, lidar 0.2 m ahead
    assert np.all(scan[np.abs(thetas) > math.pi / 2 + 0.05] == p.max_range)  # behind: nothing
    # rays toward the wall at angle t see 2.8 / cos(t)
    for i in (45, 55, 40):
        assert scan[i] == pytest.approx(min(2.8 / math.cos(thetas[i]), p.max_range), rel=0.03)
    # facing +y the wall is on the right (theta -pi/2, index 25), seen from the lidar at (0, 0.2)
    scan = oc.planar_scan(pts, pos, math.pi / 2, p)
    assert int(np.argmin(scan)) == 25
    assert scan[25] == pytest.approx(3.0, abs=0.02)


def test_scan_band_and_focus():
    p = oc.ScanParams(focus_radius=2.0)
    pos = np.array([0.0, 0.0, 2.0])
    beam_above = np.array([[1.0, y, 2.0 + p.band + 0.05] for y in np.linspace(-1, 1, 200)])
    near = np.array([[0.0, 1.5 + 0.0, 2.1]])  # in band: 1.5 m to the left
    far = wall_points(-6.0)                     # in band, beyond min + focus_radius
    scan = oc.planar_scan(np.vstack([beam_above, near, far]), pos, 0.0, p)
    # seen from the lidar 0.2 m ahead the point is at atan2(1.5, -0.2) = 97.6 deg: ray 50 + 27 = 77
    assert int(np.argmin(scan)) == 77
    assert scan[77] == pytest.approx(math.hypot(0.2, 1.5), abs=1e-9)
    assert np.sum(scan < p.max_range) == 1  # the beam is out of band; the far wall is dropped by focus


def test_cloud_to_world():
    yaw90 = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    pts = np.array([[1.0, 0.0, 0.0], [0.1, 0.0, 0.0], [np.nan, 0, 0]])
    w = oc.cloud_to_world(pts, np.array([5.0, 5.0, 2.0]), yaw90, np.array([0.0, 0.0, 0.025]), 0.3)
    np.testing.assert_allclose(w, [[5.0, 6.0, 2.025]], atol=1e-12)


# ------------------------------------------------------------------------------------------- QP

def test_qp_matches_cvxpy():
    cp = pytest.importorskip("cvxpy")
    rng = np.random.default_rng(0)
    lo, hi = np.array([0.0, -2.0]), np.array([2.0, 2.0])
    worst = 0.0
    for trial in range(400):
        n = rng.uniform([-1, -4], [4, 4])
        a = rng.normal(size=2) * rng.choice([1e-3, 0.1, 1, 10])
        b = rng.normal() * rng.choice([0.01, 1, 5])
        k = rng.choice([1.0, 1e3])
        u, s = oc.solve_filter_qp(n, a, b, lo, hi, k)
        x, sl = cp.Variable(2), cp.Variable(1)
        prob = cp.Problem(cp.Minimize(cp.sum_squares(x - n) + k * cp.square(sl)),
                          [a @ x >= -sl + b, x >= lo, x <= hi, sl >= 0])
        prob.solve(solver=cp.CLARABEL)
        f_ours = float(np.sum((u - n) ** 2) + k * s ** 2)
        assert np.all(u >= lo - 1e-12) and np.all(u <= hi + 1e-12)
        assert f_ours <= prob.value + 1e-6 * max(1.0, abs(prob.value)), (trial, u, x.value)
        worst = max(worst, float(np.max(np.abs(u - x.value))))
    assert worst < 1e-3


# ------------------------------------------------------------------------------- filter + model

def stub_filter(**kw):
    import torch

    p = oc.ScanParams()
    model = oc.StubValue(p.num_rays, p.rel_position)
    return oc.OCRFilter(model, torch.device("cpu"), [0.0, -2.0], [2.0, 2.0], **kw), p


def test_filter_slows_toward_wall_and_not_away():
    f, p = stub_filter(threshold=0.35, calibration_adjustment=0.0)
    pts = wall_points(1.0)
    pos = np.array([0.0, 0.0, 2.0])
    dst = np.array([0.2, 0.0])
    toward = f.filter(oc.planar_scan(pts, pos, 0.0, p), dst, 2.0, 0.0)
    assert toward.intervening and toward.grad[0] < 0
    assert toward.control[0] < 0.1  # 0.8 m from the lidar, 0.35 m radius: barely allowed forward
    away = f.filter(oc.planar_scan(pts, pos, math.pi, p), dst, 2.0, 0.0)
    assert away.control[0] == pytest.approx(2.0)  # gradient points along the heading: no limit
    free = f.filter(oc.planar_scan(wall_points(9.0), pos, 0.0, p), dst, 2.0, 0.5)
    assert not free.intervening
    np.testing.assert_allclose(free.control, [2.0, 0.5])


def test_filter_matches_upstream_safety_filter():
    """Our OCRFilter == upstream SafetyFilter (cvxpy) on the same model, state = lidar state = 0."""
    pytest.importorskip("cvxpy")
    import torch

    oc.import_upstream()
    from utils.dynamics import Dubins3D
    from utils.safety_filter import SafetyFilter

    ours, p = stub_filter(threshold=0.35, calibration_adjustment=-0.5)
    theirs = SafetyFilter(ours.model, Dubins3D(), np.array([0.0, -2.0]), np.array([2.0, 2.0]), 0.35, -0.5, 1e3,
                          device=torch.device("cpu"))
    rng = np.random.default_rng(1)
    for _ in range(50):
        pts = np.vstack([wall_points(rng.uniform(0.6, 4)), wall_points(-rng.uniform(0.6, 4))])
        pts[:, :2] = pts[:, :2] @ np.array([[0, -1], [1, 0]]).T if rng.random() < 0.5 else pts[:, :2]
        heading = rng.uniform(-math.pi, math.pi)
        scan = oc.planar_scan(pts, np.array([0.0, 0.0, 2.0]), heading, p)
        dst = rng.uniform([0, 0], [1, 2])
        nom = rng.uniform([0, -2], [2, 2])
        r = ours.filter(scan, dst, *nom)
        v, u = theirs.filter(np.zeros(3), scan, dst, *nom)
        assert r.value == pytest.approx(v, abs=1e-5)
        np.testing.assert_allclose(r.control, u, atol=2e-3)


# ------------------------------------------------------------------------- adapter + disturbance

def test_virtual_unicycle_snaps_at_rest_and_turns_at_speed():
    vu = oc.VirtualUnicycle(0.0, -2.0, 2.0, oc.AdapterParams())
    v, w, snapped = vu.nominal(np.array([0.0, 1.0]))  # at rest: snap to +y
    assert snapped and vu.phi == pytest.approx(math.pi / 2) and v == pytest.approx(1.0) and w == 0.0
    u = vu.advance(1.0, 0.0, 0.05)
    np.testing.assert_allclose(u, [0.0, 1.0], atol=1e-12)
    v, w, snapped = vu.nominal(np.array([0.0, -1.0]))  # reverse at speed: stop forward, turn at the limit
    assert not snapped and v == pytest.approx(0.0, abs=1e-12) and abs(w) == 2.0
    vu.advance(0.0, w, 0.05)
    v, w, snapped = vu.nominal(np.array([0.0, -1.0]))  # now at rest: snap
    assert snapped and vu.phi == pytest.approx(-math.pi / 2)


def test_disturbance_estimates_drift():
    dt = 0.05
    est = oc.Disturbance(np.zeros(3), dt, oc.DisturbanceParams())
    assert np.allclose(est.bounds(), [0.5, 1.0])  # max / 2 until the horizon fills
    x = np.zeros(3)  # phi unwrapped, as ocr_teleop.py stores it
    drift = np.array([0.3, -0.1])
    for k in range(400):
        u = np.array([1.0, 0.0, 0.5 if k % 50 else math.pi / dt])  # phi turns, with reversal snaps (pi)
        x = x + dt * u
        x[:2] += dt * drift
        est.store(u, dt, x)
    d = est.bounds()
    assert d[0] == pytest.approx(np.linalg.norm(drift), abs=1e-6)
    assert d[1] == pytest.approx(0.0, abs=1e-6)


def test_cloud_to_world_sensor_yaw():
    """Pegasus' lidar frame is yawed 90 deg in base_link: a sensor-x return lies along body +y."""
    w = oc.cloud_to_world(np.array([[2.0, 0.0, 0.0]]), np.zeros(3), (0, 0, 0, 1), np.zeros(3), 0.3, oc.yaw_matrix(90))
    np.testing.assert_allclose(w, [[0.0, 2.0, 0.0]], atol=1e-12)


OPTIONS = Path(oc.UPSTREAM) / "results/training/options.pickle"


@pytest.mark.skipif(not OPTIONS.exists(), reason="no downloaded OCR network")
def test_load_options_real_file():
    o = oc.load_options(str(OPTIONS))
    assert o["num_rays"] == 100 and list(o["rel_lidar_position"]) == [0.2, 0]
    assert tuple(o["input_means"].shape) == (105,)


def test_load_options_rejects_other_globals(tmp_path):
    import pickle

    pytest.importorskip("torch")
    bad = tmp_path / "bad.pickle"
    bad.write_bytes(pickle.dumps({"x": os.getcwd}))  # a global outside the allow-list
    with pytest.raises(pickle.UnpicklingError):
        oc.load_options(str(bad))
