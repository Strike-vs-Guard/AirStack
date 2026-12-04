#!/usr/bin/env python3
"""Figures and a GIF of one room's OCR v3D flights: trajectories over the obstacle layout, OCR v3D's
estimated BRT during the flight, and its value against PixelHJ's.

The estimated BRT is what the filter saw: at a logged control step, the OCR v3D network is
evaluated with that step's range image (`step_image`) on a horizontal grid of positions through the
drone's height, at the step's reference velocity u and tube zeta, less the calibration margin.
Shaded: V <= 0, positions from which the reference, moving at u with tube zeta, cannot be kept safe
(the BRT is 7D; this is its slice at the drone's height, u and zeta). Dotted: V = threshold, where the
filter acts. The grid and the image's returns are placed at the drone's TRUE pose (the network's
inputs are relative to the drone; odometry can drift after contacts).

    python3 baselines/plot_ocr3d.py --room 39 --ocr baselines/results/ocr3d_39_1 \\
        --ctrl baselines/results/none3d_39_1 --checkpoint baselines/results/ocr_v3d/train/best.pt \\
        --out baselines/results/summary_v3d/room_39
Writes trajectories.png, brt_snapshots.png, value_timeline.png, flight.gif, metrics.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "ocr" / "retrain")]
import plot_flights as pf  # noqa: E402
from plot_flights import BRT_FILL, CTRL_C, DISC_H, DISC_R, INK, INK2, OCR_C  # noqa: E402

GRID_HALF, GRID_STEP = 4.0, 0.1


class BRT3D:
    """The OCR v3D network's value on a horizontal ego grid for logged steps (cached)."""

    def __init__(self, flight: pf.Flight, checkpoint: Path, device: str | None) -> None:
        import torch

        import ocr3d_model as M

        self.torch, self.flight, self.d = torch, flight, flight.d
        args = json.loads(str(self.d["args_json"]))
        self.margin, self.threshold = float(args["margin"]), float(args["threshold"])
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, meta = M.load_checkpoint(str(checkpoint), self.dev)
        self.scan = meta["scan"]
        g = np.arange(-GRID_HALF, GRID_HALF + 1e-9, GRID_STEP)
        self.gx, self.gy = np.meshgrid(g, g)
        self.cache: dict[int, np.ndarray] = {}

    def pos(self, k: int) -> np.ndarray:
        f = self.flight
        return f.p[f.at(f.steps_t[k])]

    def value(self, k: int) -> np.ndarray | None:
        if k in self.cache:
            return self.cache[k]
        img = self.d["step_image"][k].astype(np.float32)
        if not np.all(np.isfinite(img)):
            return None
        torch, d = self.torch, self.d
        yaw = float(d["step_heading"][k])
        c, s = math.cos(-yaw), math.sin(-yaw)
        rel = np.stack([c * self.gx.ravel() - s * self.gy.ravel(), s * self.gx.ravel() + c * self.gy.ravel(),
                        np.zeros(self.gx.size)], 1)  # grid in the drone's yaw frame, at its height
        u = d["step_u"][k]
        u_in = np.array([c * u[0] - s * u[1], s * u[0] + c * u[1], u[2]])
        states = np.c_[rel, np.repeat(u_in[None], len(rel), 0), np.full(len(rel), float(d["step_zeta"][k]))]
        with torch.no_grad():
            lat = self.model.encode(torch.as_tensor(img[None], device=self.dev))
            v = self.model.head(lat.expand(len(states), -1),
                                torch.as_tensor(states, dtype=torch.float32, device=self.dev)).cpu().numpy()
        v = v.reshape(self.gx.shape) - self.margin
        self.cache[k] = v
        return v

    def draw(self, ax, k: int) -> None:
        v = self.value(k)
        if v is None:
            return
        from matplotlib.patches import Rectangle

        p = self.pos(k)
        X, Y = p[0] + self.gx, p[1] + self.gy
        lims = ax.get_xlim(), ax.get_ylim()
        hw = 4.0
        sets = [ax.contourf(X, Y, v, levels=[-1e9, 0.0], colors=[BRT_FILL], alpha=0.28, zorder=3),
                ax.contour(X, Y, v, levels=[0.0], colors=[BRT_FILL], linewidths=1.2, zorder=4),
                ax.contour(X, Y, v, levels=[self.threshold], colors=[BRT_FILL], linewidths=0.9, linestyles=":", zorder=4)]
        for cs in sets:
            cs.set_clip_path(Rectangle((-hw, -hw), 2 * hw, 2 * hw, transform=ax.transData))
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])

    def hits(self, k: int, band: float = 0.5) -> np.ndarray:
        """World xy of the image's returns within `band` of the drone's height."""
        sc = self.scan
        rows, cols, rmax, emax = sc["rows"], sc["cols"], sc["max_range"], math.radians(sc["elev_max_deg"])
        el = emax - (np.arange(rows) + 0.5) * 2 * emax / rows
        az = -math.pi + (np.arange(cols) + 0.5) * 2 * math.pi / cols
        E, A = np.meshgrid(el, az, indexing="ij")
        img = self.d["step_image"][k].astype(float)
        m = np.isfinite(img) & (img < rmax - 1e-3)
        a, r = A[m] + float(self.d["step_heading"][k]), img[m]
        rel = np.stack([r * np.cos(E[m]) * np.cos(a), r * np.cos(E[m]) * np.sin(a), r * np.sin(E[m])], 1)
        rel = rel[np.abs(rel[:, 2]) <= band]
        return self.pos(k)[:2] + rel[:, :2]


def snapshot(ax, room, ocr: pf.Flight, brt: BRT3D, k: int, ctrl: pf.Flight | None = None, trail_s: float = 3.0,
             big: bool = False) -> None:
    t = ocr.steps_t[k]
    i = ocr.at(t)
    pf.draw_room(ax, room, float(ocr.p[i, 2]))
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
    d = ocr.d
    u = d["step_u"][k]
    if np.linalg.norm(u[:2]) > 0.05:  # reference velocity
        ax.annotate("", xy=(ocr.p[i, 0] + 0.3 * u[0], ocr.p[i, 1] + 0.3 * u[1]), xytext=(ocr.p[i, 0], ocr.p[i, 1]),
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1.2), zorder=8)
    keys = str(d["step_keys"][k]) or "-"
    state = "filtering" if bool(d["step_intervening"][k]) else "pass-through"
    ax.set_title(f"t {t:4.1f} s  keys {keys:<2}  V {float(d['step_value'][k]):+.2f}  {state}\n"
                 f"z {ocr.p[i, 2]:.2f} m  |u| {np.linalg.norm(u):.1f} m/s  ζ {float(d['step_zeta'][k]):.2f}",
                 fontsize=9 if big else 7, color=INK, family="monospace")


def fig_brt_snapshots(room, ocr, brt, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ks = pf.interesting_steps(ocr)
    fig, axs = plt.subplots(2, 4, figsize=(15, 9.0))
    for ax, k in zip(axs.ravel(), ks):
        snapshot(ax, room, ocr, brt, k)
    handles = [Patch(color=BRT_FILL, alpha=0.28, label="estimated BRT (V ≤ 0): slice at the drone's height, u and ζ"),
               Line2D([], [], color=BRT_FILL, ls=":", label=f"V = threshold {brt.threshold:g} (filter acts inside)"),
               Line2D([], [], color=INK, marker=".", ls="", label="lidar returns within 0.5 m of the drone's height"),
               Line2D([], [], color=OCR_C, lw=1.6, marker="o", label="OCR v3D drone, last 3 s"),
               Line2D([], [], color=INK, marker=r"$\rightarrow$", ls="", ms=10, label="reference velocity u")] + pf.room_legend_handles()
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.91, bottom=0.11, wspace=0.14, hspace=0.32)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_value_timeline(ocr, ctrl, brt, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6.4), sharex=True)
    t = ocr.steps_t
    d = ocr.d
    inter = d["step_intervening"].astype(bool)
    a1.fill_between(t, 0, 1, where=inter, transform=a1.get_xaxis_transform(), color=BRT_FILL, alpha=0.10, lw=0)
    a1.plot(t, d["step_value"].astype(float), color=OCR_C, lw=1.2)
    a1.plot(t, np.clip(d["step_v_gt_now"].astype(float), -1.5, None), color=INK2, lw=1.0, ls="--")
    a1.text(t[-1] + 0.4, float(d["step_value"][-1]), "OCR v3D", fontsize=7, color=INK, va="center")
    a1.text(t[-1] + 0.4, float(np.clip(d["step_v_gt_now"][-1], -1.5, None)), "PixelHJ GT", fontsize=7, color=INK2, va="center")
    a1.axhline(0.0, color=INK, lw=0.8)
    a1.axhline(brt.threshold, color=INK2, lw=0.8, ls=":")
    a1.set_ylabel("value at the reference\nstate (m)", fontsize=8, color=INK)
    a1.set_title("OCR v3D's value (calibrated) and PixelHJ's reference value (GT, clipped at -1.5) at the flown "
                 "(p, u, ζ); shaded: filter acting", fontsize=9, color=INK)
    for f, col, ls, lab in ((ctrl, CTRL_C, "--", "no filter"), (ocr, OCR_C, "-", "OCR v3D")):
        if f is None:
            continue
        a2.plot(f.t, f.disc, ls, color=col, lw=1.2)
        a2.text(f.t[-1] + 0.4, f.disc[-1], lab, fontsize=7, color=INK, va="center")
    a2.axhline(DISC_H, color=INK2, lw=0.8, ls=":")
    a2.text(0.2, DISC_H + 0.04, f"contact {DISC_H:g} m", fontsize=7, color=INK2)
    a2.set_ylabel("rotor disc to nearest\nsurface (m)", fontsize=8, color=INK)
    a2.set_xlabel("time since the pilot started (s)", fontsize=8, color=INK)
    a2.set_title(f"ground truth: gap between the drone (a {DISC_R:g} m disc) and the nearest surface", fontsize=9, color=INK)
    for a in (a1, a2):
        a.grid(alpha=0.25)
        a.tick_params(colors=INK2, labelsize=7)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def gif(room, ocr, ctrl, brt, path: Path, title: str, every: int, fps: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, ax = plt.subplots(figsize=(6.4, 7.1))
    ks = list(range(0, len(ocr.steps_t), every))

    def frame(n):
        ax.clear()
        snapshot(ax, room, ocr, brt, ks[n], ctrl=ctrl, big=True)
        ax.text(0.01, -0.07, f"{title} · blue: OCR v3D + its BRT slice · dashed orange: no filter",
                transform=ax.transAxes, fontsize=7, color=INK2)
        return []

    FuncAnimation(fig, frame, frames=len(ks), blit=False).save(path, writer=PillowWriter(fps=fps), dpi=88)
    plt.close(fig)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--room", type=int, required=True)
    ap.add_argument("--ocr", type=Path, required=True)
    ap.add_argument("--ctrl", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--pixelhj", type=Path, default=Path.home() / "Development/PixelHJ")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--gif-every", type=int, default=5)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.pixelhj))
    room = pf.cf.load_room(args.pixelhj, str(args.pixelhj / "scripts/airstack/net_config_17room.yaml"), args.room, None)
    args.out.mkdir(parents=True, exist_ok=True)
    ocr = pf.Flight(args.ocr, room)
    ctrl = pf.Flight(args.ctrl, room) if args.ctrl else None
    brt = BRT3D(ocr, args.checkpoint, args.device)
    z = float(np.median(ocr.p[:, 2]))
    title = f"room {args.room}: OCR v3D ({args.ocr.name})" + (f" vs no filter ({args.ctrl.name})" if ctrl else "")
    pf.fig_trajectories(room, ocr, ctrl, z, args.out / "trajectories.png", title)
    fig_brt_snapshots(room, ocr, brt, args.out / "brt_snapshots.png", title)
    fig_value_timeline(ocr, ctrl, brt, args.out / "value_timeline.png", title)
    if not args.no_gif:
        gif(room, ocr, ctrl, brt, args.out / "flight.gif", f"room {args.room}", args.gif_every, args.fps)
    metrics = {"ocr": ocr.metrics, "ctrl": ctrl.metrics if ctrl else None}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
