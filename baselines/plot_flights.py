#!/usr/bin/env python3
"""Figures and a GIF of one room's flights: trajectories over the obstacle layout, and OCR's
estimated BRT during the flight.

The estimated BRT is what the filter itself saw: at a logged control step, OCR's value network is
evaluated on a grid of positions around the drone with that step's inputs (its 100-ray scan
`step_lidar`, disturbance bounds `step_dst`) at the step's heading phi (the BRT is 3D in
(x, y, heading); this is the slice at the current heading), plus the calibration adjustment the
filter adds. Shaded: V <= 0, states the network says cannot avoid collision within its 2 s horizon.
Dotted: V = threshold, where the filter starts to act. The grid and the scan are placed at the drone's
true pose (heading phi is in the odometry frame, whose yaw matched the true yaw within a few degrees).

    python3 baselines/plot_flights.py --room 39 --ocr baselines/results/ocr_39_1 \\
        --ctrl baselines/results/ctrl_39_1 --out baselines/results/summary/room_39
Writes trajectories.png, brt_snapshots.png, value_timeline.png, flight.gif.
Needs PixelHJ importable (room geometry), torch and the downloaded OCR network.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "ocr"))
import compare_flights as cf  # noqa: E402
import ocr_core as oc  # noqa: E402

OCR_C, CTRL_C = "#257de0", "#f47230"  # categorical slots 1, 2 (validated pair)
BRT_FILL = "#257de0"
INK, INK2 = "#191919", "#666666"
OBST_SLICE, OBST_PROJ = "#8c8c8c", "#e3e3e3"
GRID_HALF, GRID_STEP = 4.0, 0.1
DISC_R, DISC_H = cf.PHYSICAL_RADIUS, cf.DISC_HALF_HEIGHT


# ------------------------------------------------------------------------------------- geometry

def draw_room(ax, room, z: float | None) -> None:
    """Walls; all obstacles projected top-down (light); their cross-section at height z (dark)."""
    from matplotlib.patches import Circle, Rectangle

    hw = room.half_width
    ax.add_patch(Rectangle((-hw, -hw), 2 * hw, 2 * hw, fill=False, lw=1.5, color=INK, zorder=1))

    def shapes(zcut):
        out = []
        for x, y, z0, z1, r in room.pillars:
            dz = 0.0 if zcut is None or z0 <= zcut <= z1 else min(abs(zcut - z0), abs(zcut - z1))
            if dz < r:
                out.append(Circle((x, y), math.sqrt(r * r - dz * dz)))
        for axis, off, bz, lo, hi, r in room.beams:
            dz = 0.0 if zcut is None else abs(bz - zcut)
            if dz < r:
                w = math.sqrt(r * r - dz * dz)
                out.append(Rectangle((lo - w, off - w), hi - lo + 2 * w, 2 * w) if axis == 0
                           else Rectangle((off - w, lo - w), 2 * w, hi - lo + 2 * w))
        for x, y, sz, r in room.spheres:
            dz = 0.0 if zcut is None else abs(sz - zcut)
            if dz < r:
                out.append(Circle((x, y), math.sqrt(r * r - dz * dz)))
        return out

    walls = Rectangle((-hw, -hw), 2 * hw, 2 * hw, transform=ax.transData)  # the scene cuts obstacles at the walls
    for s in shapes(None):
        s.set(color=OBST_PROJ, lw=0, zorder=1)
        ax.add_patch(s)
        s.set_clip_path(walls)
    if z is not None:
        for s in shapes(z):
            s.set(color=OBST_SLICE, lw=0, zorder=2)
            ax.add_patch(s)
            s.set_clip_path(walls)
    ax.set_xlim(-hw - 0.2, hw + 0.2)
    ax.set_ylim(-hw - 0.2, hw + 0.2)
    ax.set_aspect("equal")
    ax.tick_params(colors=INK2, labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#cccccc")


def room_legend_handles():
    from matplotlib.patches import Patch

    return [Patch(color=OBST_SLICE, label="obstacle at drone height"),
            Patch(color=OBST_PROJ, label="obstacle at other heights")]


# ------------------------------------------------------------------------------------- flights

class Flight:
    def __init__(self, folder: Path, room) -> None:
        self.folder = folder
        self.d = np.load(folder / "flight.npz", allow_pickle=True)
        m = cf.flight_metrics(folder, room)
        self.metrics = {k: v for k, v in m.items() if k != "_trace"}
        tr = m["_trace"]
        self.t, self.p, self.clear = tr["t"], tr["p"], tr["clear"]
        self.disc = tr["disc"]  # rotor disc (radius DISC_R at the drone's height) to the nearest surface
        self.method = self.metrics["method"]
        self.steps_t = self.d["step_t_sim"] - self.d["step_t_sim"][0]
        inside = self.disc < DISC_H
        self.contacts = np.flatnonzero(inside & ~np.r_[False, inside[:-1]])  # entry indices
        low = np.flatnonzero(self.p[:, 2] < 0.5)
        self.fall = int(low[0]) if len(low) else None

    def at(self, t: float) -> int:
        return int(min(np.searchsorted(self.t, t), len(self.t) - 1))


class BRT:
    """OCR's value on an ego grid for logged steps (cached)."""

    def __init__(self, flight: Flight, net_dir: Path, device: str | None, half_width: float) -> None:
        import torch

        self.half_width = half_width
        self.torch = torch
        self.flight = flight
        self.d = flight.d
        cfg = json.loads(str(self.d["ocr_json"]))
        self.adjust, self.threshold = cfg["calibration_adjustment"], cfg["threshold"]
        model, _, self.dev = oc.load_value_network(str(net_dir / "checkpoints/epoch_05000.pth"),
                                                   str(net_dir / "options.pickle"), device)
        self.model = model
        g = np.arange(-GRID_HALF, GRID_HALF + 1e-9, GRID_STEP)
        self.gx, self.gy = np.meshgrid(g, g)
        self.ego = np.stack([self.gx.ravel(), self.gy.ravel(), np.zeros(self.gx.size)], 1)
        self.cache: dict[int, np.ndarray] = {}

    def value(self, k: int) -> np.ndarray | None:
        if k in self.cache:
            return self.cache[k]
        lidar, dst = self.d["step_lidar"][k], self.d["step_dst"][k]
        if not np.all(np.isfinite(lidar)):
            return None
        torch = self.torch
        n = len(self.ego)
        inp = np.concatenate([self.ego, np.repeat(dst[None], n, 0), np.repeat(lidar[None], n, 0)], 1)
        with torch.no_grad():
            v = self.model(torch.as_tensor(inp, dtype=torch.float32, device=self.dev)).cpu().numpy()
        v = v.reshape(self.gx.shape) + self.adjust
        self.cache[k] = v
        return v

    def pos(self, k: int) -> np.ndarray:
        """The drone's true xy at step k. The network's inputs are relative to the drone, so the true pose places
        them right even where odometry drifted (room 39 after a pillar touch at 40.2 s: up to 3 m off)."""
        f = self.flight
        return f.p[f.at(f.steps_t[k]), :2]

    def world_grid(self, k: int):
        p, phi = self.pos(k), float(self.d["step_phi"][k])
        c, s = math.cos(phi), math.sin(phi)
        return p[0] + c * self.gx - s * self.gy, p[1] + s * self.gx + c * self.gy

    def draw(self, ax, k: int) -> None:
        v = self.value(k)
        if v is None:
            return
        from matplotlib.patches import Rectangle

        X, Y = self.world_grid(k)
        lims = ax.get_xlim(), ax.get_ylim()
        hw = self.half_width
        sets = [ax.contourf(X, Y, v, levels=[-1e9, 0.0], colors=[BRT_FILL], alpha=0.28, zorder=3),
                ax.contour(X, Y, v, levels=[0.0], colors=[BRT_FILL], linewidths=1.2, zorder=4),
                ax.contour(X, Y, v, levels=[self.threshold], colors=[BRT_FILL], linewidths=0.9,
                           linestyles=":", zorder=4)]
        for cs in sets:  # outside the walls the drone cannot be: clip to the room
            cs.set_clip_path(Rectangle((-hw, -hw), 2 * hw, 2 * hw, transform=ax.transData))
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])

    def hits(self, k: int, every_ray: bool = True) -> np.ndarray:
        """World xy of the scan's returns (rays short of max range)."""
        scan = json.loads(str(self.d["ocr_json"]))["scan"]
        lidar, p, phi = self.d["step_lidar"][k], self.pos(k), float(self.d["step_phi"][k])
        th = np.linspace(-math.pi, math.pi, scan["num_rays"], endpoint=False)
        m = np.isfinite(lidar) & (lidar < scan["max_range"] - 1e-6)
        c, s = math.cos(phi), math.sin(phi)
        rel = scan["rel_position"]
        o = p[:2] + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
        return o + lidar[m, None] * np.stack([np.cos(th[m] + phi), np.sin(th[m] + phi)], 1)


def nearest_object(room, pts: np.ndarray) -> tuple[str, int, float]:
    """Kind (pillar | beam | sphere | wall | floor | ceiling), index and distance of the surface nearest any of pts."""
    from utils.governed.room import beam_distance, pillar_distance

    cands = [("wall", -1, float(np.min(room.half_width - np.max(np.abs(pts[:, :2]), 1)))),
             ("floor", -1, float(np.min(pts[:, 2]))), ("ceiling", -1, float(np.min(room.height - pts[:, 2])))]
    cands += [("pillar", i, float(pillar_distance(pts, o).min())) for i, o in enumerate(room.pillars)]
    cands += [("beam", i, float(beam_distance(pts, o).min())) for i, o in enumerate(room.beams)]
    cands += [("sphere", i, float((np.linalg.norm(pts - o[:3], axis=1) - o[3]).min())) for i, o in enumerate(room.spheres)]
    return min(cands, key=lambda c: c[2])


def object_z_range(room, kind: str, i: int) -> tuple[float, float]:
    if kind == "pillar":
        x, y, z0, z1, r = room.pillars[i]
        return z0 - r, z1 + r
    if kind == "beam":
        z, r = room.beams[i][2], room.beams[i][5]
        return z - r, z + r
    if kind == "sphere":
        return room.spheres[i][2] - room.spheres[i][3], room.spheres[i][2] + room.spheres[i][3]
    return (-math.inf, math.inf) if kind == "wall" else (0.0, 0.0) if kind == "floor" else (room.height, room.height)


def contact_events(room, f: Flight, band: float) -> list[dict]:
    """One row per rotor-disc contact: when, how long, what it touched, and whether that object crossed
    the scan's height band (|dz| <= band), i.e. whether OCR's 2D scan could see it."""
    inside = f.disc < DISC_H
    starts = np.flatnonzero(inside & ~np.r_[False, inside[:-1]])
    ends = np.flatnonzero(inside & ~np.r_[inside[1:], False])
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    ring = np.c_[DISC_R * np.cos(a), DISC_R * np.sin(a), np.zeros_like(a)]
    disc_pts = np.r_[[[0, 0, 0]], 0.5 * ring, ring]
    rows = []
    for s0, s1 in zip(starts, ends):
        j = s0 + int(np.argmin(f.disc[s0:s1 + 1]))
        z = float(f.p[j, 2])
        kind, i, dist = nearest_object(room, f.p[j] + disc_pts)
        lo, hi = object_z_range(room, kind, i)
        k = step_at(f, f.t[j])
        rows.append(dict(t=float(f.t[s0]), duration=float(f.t[s1] - f.t[s0]), gap=float(f.disc[j]), z=z,
                         kind=kind, xy=(float(f.p[j, 0]), float(f.p[j, 1])),
                         seen=bool(lo <= z + band and hi >= z - band) if kind not in ("floor", "ceiling") else False,
                         keys=str(f.d["step_keys"][k]),
                         intervening=bool(f.d["step_intervening"][k]) if "step_intervening" in f.d.files else None))
    return rows


def step_at(flight: Flight, t: float) -> int:
    return int(min(np.searchsorted(flight.steps_t, t), len(flight.steps_t) - 1))


# ------------------------------------------------------------------------------------- figures

def fig_trajectories(room, ocr: Flight, ctrl: Flight | None, z_hover: float, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    draw_room(ax, room, z_hover)
    flights = [(ctrl, CTRL_C, "--", "no filter"), (ocr, OCR_C, "-", "OCR")]
    for f, col, ls, lab in flights:
        if f is None:
            continue
        ax.plot(f.p[:, 0], f.p[:, 1], ls, color=col, lw=1.6, zorder=5)
        ax.plot(*f.p[0, :2], "o", color=col, ms=8, mec="white", mew=2, zorder=6)
        ax.plot(f.p[f.contacts, 0], f.p[f.contacts, 1], "x", color=col, ms=8, mew=2, zorder=7)
        if f.fall is not None:
            ax.plot(*f.p[f.fall, :2], "v", color=col, ms=11, mec=INK, mew=1, zorder=8)
        bx.plot(f.t, f.p[:, 2], ls, color=col, lw=1.6)
        bx.text(f.t[-1] + 0.6, f.p[-1, 2], lab, color=INK, fontsize=8, va="center")
    handles = [Line2D([], [], color=OCR_C, lw=1.6, label="OCR"),
               Line2D([], [], color=CTRL_C, lw=1.6, ls="--", label="no filter"),
               Line2D([], [], color=INK2, marker="o", ls="", ms=7, label="start"),
               Line2D([], [], color=INK2, marker="x", ls="", ms=7, mew=2, label="contact (rotor disc)"),
               Line2D([], [], color=INK2, marker="v", ls="", ms=8, label="first drop below 0.5 m")]
    fig.legend(handles=handles + room_legend_handles(), fontsize=7.5, loc="lower center",
               ncol=7, frameon=False)
    ax.set_title(f"top view (true pose), cross-section at z = {z_hover:.2f} m", fontsize=9, color=INK)
    bx.axhline(0.5, color=INK2, lw=0.8, ls=":")
    bx.text(0.3, 0.55, "0.5 m", color=INK2, fontsize=7)
    bx.set_xlabel("time since the pilot started (s)", fontsize=8, color=INK)
    bx.set_ylabel("altitude (m)", fontsize=8, color=INK)
    bx.set_ylim(0, None)
    bx.grid(alpha=0.25)
    bx.tick_params(colors=INK2, labelsize=7)
    bx.set_title("altitude", fontsize=9, color=INK)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def snapshot(ax, room, ocr: Flight, brt: BRT, k: int, ctrl: Flight | None = None, trail_s: float = 3.0,
             big: bool = False) -> None:
    t = ocr.steps_t[k]
    i = ocr.at(t)
    draw_room(ax, room, float(ocr.p[i, 2]))
    brt.draw(ax, k)
    h = brt.hits(k)
    if len(h):
        ax.plot(h[:, 0], h[:, 1], ".", color=INK, ms=2.5 if big else 1.8, zorder=5)
    j0 = ocr.at(t - trail_s)
    if ctrl is not None:
        c1, c0 = ctrl.at(t), ctrl.at(t - trail_s)
        ax.plot(ctrl.p[c0:c1 + 1, 0], ctrl.p[c0:c1 + 1, 1], "--", color=CTRL_C, lw=1.2, alpha=0.8, zorder=5)
        ax.plot(*ctrl.p[c1, :2], "o", color=CTRL_C, ms=7 if big else 5, mec="white", mew=1.5, zorder=6)
    ax.plot(ocr.p[j0:i + 1, 0], ocr.p[j0:i + 1, 1], "-", color=OCR_C, lw=1.6, zorder=6)
    ax.plot(*ocr.p[i, :2], "o", color=OCR_C, ms=8 if big else 6, mec="white", mew=1.5, zorder=7)
    phi = float(ocr.d["step_phi"][k])
    ax.annotate("", xy=(ocr.p[i, 0] + 0.6 * math.cos(phi), ocr.p[i, 1] + 0.6 * math.sin(phi)),
                xytext=(ocr.p[i, 0], ocr.p[i, 1]), arrowprops=dict(arrowstyle="->", color=INK, lw=1.2), zorder=8)
    d = ocr.d
    v = float(d["step_value"][k])
    keys = str(d["step_keys"][k]) or "-"
    state = "filtering" if bool(d["step_intervening"][k]) else "pass-through"
    ax.set_title(f"t {t:4.1f} s  keys {keys:<2}  V {v:+.2f}  {state}  z {ocr.p[i, 2]:.2f} m",
                 fontsize=9 if big else 7, color=INK, family="monospace")


def interesting_steps(ocr: Flight, n: int = 8) -> list[int]:
    """n steps spread over the flight: evenly in time, each nudged to the lowest V within +-1 s."""
    ks = []
    times = np.linspace(2.0, ocr.steps_t[-1] - 6.0, n)
    v = np.nan_to_num(ocr.d["step_value"].astype(float), nan=9.0)
    for t in times:
        lo, hi = step_at(ocr, t - 1.0), step_at(ocr, t + 1.0)
        ks.append(lo + int(np.argmin(v[lo:hi + 1])))
    return ks


def fig_brt_snapshots(room, ocr: Flight, brt: BRT, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ks = interesting_steps(ocr)
    fig, axs = plt.subplots(2, 4, figsize=(15, 8.6))
    for ax, k in zip(axs.ravel(), ks):
        snapshot(ax, room, ocr, brt, k)
    handles = [Patch(color=BRT_FILL, alpha=0.28, label="estimated BRT (V ≤ 0), slice at current heading"),
               Line2D([], [], color=BRT_FILL, ls=":", label=f"V = threshold {brt.threshold:g} (filter acts inside)"),
               Line2D([], [], color=INK, marker=".", ls="", label="scan returns (network input)"),
               Line2D([], [], color=OCR_C, lw=1.6, marker="o", label="OCR drone, last 3 s"),
               Line2D([], [], color=INK, marker=r"$\rightarrow$", ls="", ms=10, label="heading φ")] + room_legend_handles()
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.92, bottom=0.11, wspace=0.14, hspace=0.24)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_value_timeline(ocr: Flight, ctrl: Flight | None, brt: BRT, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)
    t = ocr.steps_t
    v = ocr.d["step_value"].astype(float)
    inter = ocr.d["step_intervening"].astype(bool)
    a1.fill_between(t, 0, 1, where=inter, transform=a1.get_xaxis_transform(), color=BRT_FILL, alpha=0.10, lw=0)
    a1.plot(t, v, color=OCR_C, lw=1.2)
    a1.axhline(0.0, color=INK, lw=0.8)
    a1.axhline(brt.threshold, color=INK2, lw=0.8, ls=":")
    a1.text(t[-1] + 0.4, brt.threshold, "threshold", fontsize=7, color=INK2, va="center")
    a1.text(t[-1] + 0.4, 0.0, "BRT edge", fontsize=7, color=INK, va="center")
    a1.set_ylabel("OCR value at the drone\n(calibrated)", fontsize=8, color=INK)
    a1.set_title("OCR's value at its own state (shaded: filter acting)", fontsize=9, color=INK)
    for f, col, ls, lab in ((ctrl, CTRL_C, "--", "no filter"), (ocr, OCR_C, "-", "OCR")):
        if f is None:
            continue
        a2.plot(f.t, f.disc, ls, color=col, lw=1.2)
        a2.text(f.t[-1] + 0.4, f.disc[-1], lab, fontsize=7, color=INK, va="center")
    a2.axhline(DISC_H, color=INK2, lw=0.8, ls=":")
    a2.text(0.2, DISC_H + 0.04, f"contact {DISC_H:g} m", fontsize=7, color=INK2)
    a2.set_ylabel("rotor disc to nearest\nsurface (m)", fontsize=8, color=INK)
    a2.set_xlabel("time since the pilot started (s)", fontsize=8, color=INK)
    a2.set_title(f"ground truth: gap between the drone (a {DISC_R:g} m disc) and the nearest obstacle, wall, floor or ceiling", fontsize=9, color=INK)
    for a in (a1, a2):
        a.grid(alpha=0.25)
        a.tick_params(colors=INK2, labelsize=7)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def gif(room, ocr: Flight, ctrl: Flight | None, brt: BRT, path: Path, title: str, every: int, fps: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(6.4, 6.9))
    ks = list(range(0, len(ocr.steps_t), every))

    def frame(n):
        ax.clear()
        snapshot(ax, room, ocr, brt, ks[n], ctrl=ctrl, big=True)
        ax.text(0.01, -0.07, f"{title} · blue: OCR + its estimated BRT · dashed orange: no filter (same pilot, same time)",
                transform=ax.transAxes, fontsize=7, color=INK2)
        return []

    anim = FuncAnimation(fig, frame, frames=len(ks), blit=False)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=88)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--room", type=int, required=True)
    ap.add_argument("--ocr", type=Path, required=True)
    ap.add_argument("--ctrl", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pixelhj", type=Path, default=Path.home() / "Development/PixelHJ")
    ap.add_argument("--config", default=None)
    ap.add_argument("--net", type=Path, default=Path(oc.UPSTREAM) / "results/training")
    ap.add_argument("--device", default=None)
    ap.add_argument("--every", type=int, default=5, help="GIF: one frame per this many control steps")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    room = cf.load_room(args.pixelhj, args.config or str(args.pixelhj / "scripts/airstack/net_config_17room.yaml"),
                        args.room, None)
    ocr = Flight(args.ocr, room)
    ctrl = Flight(args.ctrl, room) if args.ctrl else None
    brt = BRT(ocr, args.net, args.device, room.half_width)
    args.out.mkdir(parents=True, exist_ok=True)
    band = json.loads(str(ocr.d["ocr_json"]))["scan"]["band"]
    z_hover = float(np.median(ocr.p[: max(1, len(ocr.p) // 4), 2]))
    name = f"room {args.room}"
    fig_trajectories(room, ocr, ctrl, z_hover, args.out / "trajectories.png", f"{name}: flown trajectories")
    fig_brt_snapshots(room, ocr, brt, args.out / "brt_snapshots.png", f"{name}: OCR's estimated BRT during the flight")
    fig_value_timeline(ocr, ctrl, brt, args.out / "value_timeline.png", f"{name}: OCR value vs ground-truth distance")
    if not args.no_gif:
        gif(room, ocr, ctrl, brt, args.out / "flight.gif", name, args.every, args.fps)
    (args.out / "metrics.json").write_text(json.dumps(
        {"ocr": ocr.metrics, "ctrl": ctrl.metrics if ctrl else None,
         "ocr_contacts": len(ocr.contacts), "ctrl_contacts": len(ctrl.contacts) if ctrl else None,
         "ocr_fall_t": float(ocr.t[ocr.fall]) if ocr.fall is not None else None,
         "ctrl_fall_t": float(ctrl.t[ctrl.fall]) if ctrl and ctrl.fall is not None else None,
         "ocr_contact_events": contact_events(room, ocr, band),
         "ctrl_contact_events": contact_events(room, ctrl, band) if ctrl else None,
         "ocr_min_z": float(ocr.p[:, 2].min()), "ctrl_min_z": float(ctrl.p[:, 2].min()) if ctrl else None},
        indent=1, default=float))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
