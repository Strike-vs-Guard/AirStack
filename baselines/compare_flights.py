#!/usr/bin/env python3
"""Compare flights of different filters in one PixelHJ room: safety against the room's true geometry,
how much each filter departs from the pilot, and its compute time; one table and one figure.

A flight is a results folder with flight.npz and true_pose.csv, written by PixelHJ's
scripts/airstack/fly.sh (PixelHJ) or baselines/fly_baseline.sh (OCR, none, stub). Clearance is
measured on the simulator's true pose (TruePoseLogger rows, 30 ms) within the flight's control steps,
with PixelHJ's `Room.clearance` (surface distance less the agent radius) of the room drawn from the
seed, so every method is judged by the same geometry.

Run with PixelHJ importable (its utils), e.g.:
    python3 baselines/compare_flights.py --room 39 baselines/results/ocr_39_* ~/Development/PixelHJ/results/flights/k39_net \\
        --out baselines/results/compare_39
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np


PHYSICAL_RADIUS = 0.35
"""m: the sim drone's size. Pegasus' iris.usd has rotor hubs 0.25 m out and a body box of +-0.26 x +-0.24 m
(corners 0.35 m); in smoke_stub_39b the drone fell after passing 0.17 and 0.36 m from a pillar's surface.
`collided` uses the config's agent_radius (PixelHJ's 0.1 m); `contact` uses this."""

DISC_HALF_HEIGHT = 0.10
"""m: half-thickness of the rotor-disc body model (estimate; landing legs and props). `contact` is a
sphere, so flying 0.29 m over a beam counts; `disc_contact` treats the drone as a flat disc of radius
PHYSICAL_RADIUS at its height and counts a touch when any point of the disc is within this of a surface."""


def disc_surface(room, p: np.ndarray, rings=((0.0, 1), (0.5, 8), (1.0, 24))) -> np.ndarray:
    """[N] min surface distance over points of a horizontal disc of radius PHYSICAL_RADIUS at each p."""
    offs = []
    for frac, n in rings:
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        offs += [(frac * PHYSICAL_RADIUS * math.cos(x), frac * PHYSICAL_RADIUS * math.sin(x), 0.0) for x in a]
    offs = np.asarray(offs)
    pts = (p[:, None, :] + offs[None]).reshape(-1, 3)
    return (room.clearance(pts) + room.agent_radius).reshape(len(p), len(offs)).min(1)


def default_config(pixelhj: Path) -> str:
    """net_config_17room_keys.yaml where present (PixelHJ dev 8ed23b0's DeployConfig needs two keys the 17-room
    config lacks; baselines/README.md section 7), else net_config_17room.yaml."""
    keys = pixelhj / "scripts/airstack/net_config_17room_keys.yaml"
    return str(keys if keys.exists() else pixelhj / "scripts/airstack/net_config_17room.yaml")


def load_room(pixelhj: Path, config: str, seed: int, radius: float | None):
    sys.path.insert(0, str(pixelhj))
    from utils.config import load_config
    from utils.experiment_config import ExperimentConfig
    from utils.governed.room import sample_room

    cfg = load_config(ExperimentConfig, config, [])
    room = sample_room(cfg.domain, cfg.room, seed)
    if radius is not None:
        import dataclasses

        room = dataclasses.replace(room, agent_radius=radius)
    return room


def method_of(d: np.lib.npyio.NpzFile, folder: Path) -> str:
    if "method" in d.files:
        return str(d["method"])
    if "step_zeta" in d.files:
        return "pixelhj"
    return folder.name


def scan_surface_error(d, room, every: int = 5) -> float:
    """Frame check of an OCR flight: median |surface distance| of the scans' hits (rays short of max
    range, rebuilt from step_lidar, step_phi, step_p_meas) in the true room. ~0.1 m when the lidar
    frame is right (binning, motion); ~0.7 m with a 90 deg error.
    """
    scan = json.loads(str(d["ocr_json"]))["scan"]
    n, rel, rmax = scan["num_rays"], scan["rel_position"], scan["max_range"]
    th = np.linspace(-math.pi, math.pi, n, endpoint=False)
    hits = []
    for k in range(0, len(d["step_t"]), every):
        s, p, phi = d["step_lidar"][k], d["step_p_meas"][k], d["step_phi"][k]
        m = np.isfinite(s) & (s < rmax - 1e-6)
        if not m.any() or not np.isfinite(phi):
            continue
        c, sn = math.cos(phi), math.sin(phi)
        lidar = p[:2] + np.array([c * rel[0] - sn * rel[1], sn * rel[0] + c * rel[1]])
        xy = lidar + s[m, None] * np.stack([np.cos(th[m] + phi), np.sin(th[m] + phi)], 1)
        hits.append(np.c_[xy, np.full(len(xy), p[2])])
    return float(np.median(np.abs(room.surface_distance(np.vstack(hits))))) if hits else math.nan


def image_surface_error(d, room, every: int = 5) -> float:
    """Frame check of an OCR v3D flight: median |surface distance| of the range images' hits (cells
    short of max range at their centre direction, from step_sensor in the level frame of
    step_heading) in the true room. A few cm plus the cell size when the lidar frame is right.
    """
    scan = json.loads(str(d["network_json"]))["scan"]
    rows, cols, rmax, emax = scan["rows"], scan["cols"], scan["max_range"], math.radians(scan["elev_max_deg"])
    el = emax - (np.arange(rows) + 0.5) * 2 * emax / rows
    az = -math.pi + (np.arange(cols) + 0.5) * 2 * math.pi / cols
    E, A = np.meshgrid(el, az, indexing="ij")
    hits = []
    for k in range(0, len(d["step_t"]), every):
        img = d["step_image"][k].astype(float)
        m = np.isfinite(img) & (img < rmax - 1e-3)
        if not m.any():
            continue
        a = A[m] + float(d["step_heading"][k])
        r = img[m]
        hits.append(d["step_sensor"][k] + np.stack([r * np.cos(E[m]) * np.cos(a), r * np.cos(E[m]) * np.sin(a),
                                                    r * np.sin(E[m])], 1))
    return float(np.median(np.abs(room.surface_distance(np.vstack(hits))))) if hits else math.nan


def flight_metrics(folder: Path, room) -> dict:
    d = np.load(folder / "flight.npz", allow_pickle=True)
    tp = np.genfromtxt(folder / "true_pose.csv", delimiter=",", names=True)
    t_true, xyz = tp["ros_t"], np.stack([tp["x"], tp["y"], tp["z"]], 1)
    t_steps = d["step_t_sim"]
    inside = (t_true >= t_steps[0]) & (t_true <= t_steps[-1] + 0.05)
    t, p = t_true[inside], xyz[inside]
    clear = room.clearance(p)
    disc_surf = disc_surface(room, p)
    disc = disc_surf < DISC_HALF_HEIGHT
    dt = np.diff(t, append=t[-1])
    hit = clear < 0.0
    method = method_of(d, folder)
    # 3D pilots (PixelHJ, OCR v3D and its control fly r/f too): the 3D gap; phase 1's planar flights: x, y
    dims = 3 if (method == "pixelhj" or method.endswith("3d")) else 2
    desired = d["step_desired"][:, :dims]
    v_meas = d["step_v_meas"][:, :dims]
    out = dict(
        name=folder.name, method=method, duration_s=float(t_steps[-1] - t_steps[0]),
        path_m=float(np.sum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))),
        min_clearance_m=float(clear.min()), collided=bool(hit.any()), time_in_collision_s=float(dt[hit].sum()),
        # physical contact: surface distance under the sim Iris' size (body corners ~0.35 m; agent_radius is 0.1)
        min_surface_m=float((clear + room.agent_radius).min()),
        contact=bool((clear + room.agent_radius < PHYSICAL_RADIUS).any()),
        time_in_contact_s=float(dt[clear + room.agent_radius < PHYSICAL_RADIUS].sum()),
        disc_contact=bool(disc.any()), min_disc_surface_m=float(disc_surf.min()),
        time_in_disc_contact_s=float(dt[disc].sum()),
        disc_contacts=int(np.sum(disc & ~np.r_[False, disc[:-1]])),
        first_collision_s=float(t[hit][0] - t_steps[0]) if hit.any() else math.nan,
        z_range_m=(float(p[:, 2].min()), float(p[:, 2].max())),
        pilot_gap_mps=float(np.mean(np.linalg.norm(v_meas - desired, axis=1))),  # measured vs pilot's velocity
        step_ms_median=float(np.median(d["step_ms"])), step_ms_p90=float(np.percentile(d["step_ms"], 90)),
    )
    if "step_v_gt_now" in d.files:  # PixelHJ's reference value at the flown reference state
        vgt = d["step_v_gt_now"].astype(float)
        out.update(gt_value_min=float(vgt.min()), gt_unsafe_steps=int(np.sum(vgt < 0)))
    if method == "pixelhj":
        out.update(intervention=float(np.mean(d["step_changed"])), stuck=float(np.mean(d["step_stuck"])),
                   command_gap_mps=float(np.mean(np.linalg.norm(d["step_u"][:, :dims] - desired, axis=1))))
    elif method.endswith("3d"):
        out.update(command_gap_mps=float(np.mean(np.linalg.norm(d["step_u"][:, :3] - desired, axis=1))))
        if method == "ocr3d":
            out.update(intervention=float(np.mean(d["step_intervening"])), stale_steps=int(np.sum(d["step_stale"])),
                       scan_err_m=image_surface_error(d, room))
    elif "step_u" in d.files:
        out.update(command_gap_mps=float(np.mean(np.linalg.norm(d["step_u"][:, :2] - desired, axis=1))))
        if method in ("ocr", "stub"):
            out.update(intervention=float(np.mean(d["step_intervening"])),
                       stale_steps=int(np.sum(d["step_stale"])), snaps=int(np.sum(d["step_snapped"])),
                       scan_err_m=scan_surface_error(d, room))
    out["_trace"] = dict(t=t - t_steps[0], p=p, clear=clear, disc=disc_surf)
    return out


TABLE = [("method", "{}"), ("name", "{}"), ("collided", "{}"), ("min_clearance_m", "{:.3f}"),
         ("time_in_collision_s", "{:.2f}"), ("contact", "{}"), ("min_surface_m", "{:.3f}"),
         ("time_in_contact_s", "{:.2f}"), ("disc_contacts", "{}"), ("time_in_disc_contact_s", "{:.2f}"),
         ("path_m", "{:.1f}"), ("pilot_gap_mps", "{:.2f}"),
         ("command_gap_mps", "{:.2f}"), ("intervention", "{:.0%}"), ("stuck", "{:.0%}"),
         ("gt_value_min", "{:.3f}"), ("gt_unsafe_steps", "{}"), ("scan_err_m", "{:.3f}"), ("step_ms_median", "{:.1f}")]


def table(rows: list[dict]) -> str:
    head = "| " + " | ".join(k for k, _ in TABLE) + " |"
    sep = "|" + "---|" * len(TABLE)
    lines = [head, sep]
    for r in rows:
        cells = []
        for k, fmt in TABLE:
            v = r.get(k)
            cells.append("" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(rows: list[dict], room, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    z = float(np.median(np.concatenate([r["_trace"]["p"][:, 2] for r in rows])))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.3]})
    hw = room.half_width
    ax.add_patch(Rectangle((-hw, -hw), 2 * hw, 2 * hw, fill=False, lw=2, color="k"))
    grey = dict(color="0.6", alpha=0.6, lw=0)
    for x, y, z0, z1, r in room.pillars:  # obstacles cut at the flight height
        if z0 - r <= z <= z1 + r:
            ax.add_patch(Circle((x, y), r, **grey))
    for axis, off, bz, lo, hi, r in room.beams:
        if abs(bz - z) < r:
            w = math.sqrt(r * r - (bz - z) ** 2)
            ax.add_patch(Rectangle((lo - w, off - w), hi - lo + 2 * w, 2 * w, **grey) if axis == 0
                         else Rectangle((off - w, lo - w), 2 * w, hi - lo + 2 * w, **grey))
    for x, y, sz, r in room.spheres:
        if abs(sz - z) < r:
            ax.add_patch(Circle((x, y), math.sqrt(r * r - (sz - z) ** 2), **grey))
    for r in rows:
        tr = r["_trace"]
        line, = ax.plot(tr["p"][:, 0], tr["p"][:, 1], lw=1.2, label=f"{r['method']}: {r['name']}")
        bx.plot(tr["t"], tr["clear"], lw=1.0, color=line.get_color())
    ax.set_aspect("equal")
    ax.set_xlim(-hw - 0.3, hw + 0.3)
    ax.set_ylim(-hw - 0.3, hw + 0.3)
    ax.set_title(f"top view, obstacles cut at z = {z:.2f} m")
    ax.legend(fontsize=7, loc="lower left")
    bx.axhline(0.0, color="k", lw=0.8)
    bx.set_xlabel("time since the first control step (s)")
    bx.set_ylabel(f"true clearance (m, agent radius {room.agent_radius:g} m)")
    bx.set_ylim(-0.5, None)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("flights", nargs="+", type=Path)
    ap.add_argument("--room", type=int, required=True, help="room seed")
    ap.add_argument("--pixelhj", type=Path, default=Path.home() / "Development/PixelHJ")
    ap.add_argument("--config", default=None, help="PixelHJ config with the room (default scripts/airstack/net_config_17room.yaml)")
    ap.add_argument("--radius", type=float, default=None, help="agent radius (default the config's)")
    ap.add_argument("--physical-radius", type=float, default=PHYSICAL_RADIUS, help="contact radius (m)")
    ap.add_argument("--out", type=Path, default=None, help="folder for report.md, metrics.json, compare.png")
    args = ap.parse_args()
    config = args.config or default_config(args.pixelhj)
    room = load_room(args.pixelhj, config, args.room, args.radius)
    globals()["PHYSICAL_RADIUS"] = args.physical_radius
    rows = [flight_metrics(f, room) for f in args.flights]
    report = (f"room {args.room}: collided = true clearance < 0 at agent radius {room.agent_radius:g} m; "
              f"contact = surface distance < {PHYSICAL_RADIUS:g} m (the sim drone's size); "
              f"disc = a flat {PHYSICAL_RADIUS:g} m disc within {DISC_HALF_HEIGHT:g} m of a surface\n\n{table(rows)}\n")
    print(report)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(report)
        (args.out / "metrics.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "_trace"} for r in rows], indent=1))
        plot(rows, room, args.out / "compare.png")
        print(f"wrote {args.out}/report.md, metrics.json, compare.png")


if __name__ == "__main__":
    main()
