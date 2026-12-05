#!/usr/bin/env python3
"""The paper's density figure, one column: (a) our filter's and (b) a fixed 2 m/s cap's top-down
paths in one room (shuffled1: open, sparse, gate, dense), coloured by speed, a red x where each collision begins; (c) median
speed against x for ours and fixed 1 and 2 m/s caps.

    python3 baselines/density/plot_density_fig.py --results baselines/results/density/full \
        --out baselines/density/summary/fig_density.pdf
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager, patheffects  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import density_report as R  # noqa: E402
import density_room as D  # noqa: E402

INK, INK2 = "#191919", "#666666"
RED = "#e00000"
CMAP = matplotlib.colors.ListedColormap(plt.get_cmap("plasma")(np.linspace(0.0, 0.88, 256)), name="plasma_cut")
NORM = plt.Normalize(0, 5)


def style() -> None:
    # Times New Roman as TrueType (embeds as Type 42); register it in case matplotlib's font cache predates it
    for path in glob.glob("/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman*.ttf"):
        font_manager.fontManager.addfont(path)
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],
        "mathtext.fontset": "stix", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2,
        "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 1.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.labelcolor": INK, "text.color": INK,
    })


def band_patches(ax, layout: D.Layout, y0: float, y1: float, label_y: "float | None") -> None:
    for kind, x0, x1 in layout.bands():
        if kind != "open":
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color="#000000", lw=0, zorder=0,
                                       alpha={"sparse": 0.04, "dense": 0.10, "gate": 0.07}[kind]))
        if label_y is not None:
            ax.text(0.5 * (x0 + x1), label_y, kind, ha="center", va="top", fontsize=6, color=INK2)


def paths(ax, flights: dict, info: dict, arm: str, room: str, title: str) -> None:
    w = D.HALF_WIDTH
    layout = D.Layout(info["layout"])
    ax.set_aspect("equal")
    band_patches(ax, layout, -w, w, None)  # labelled in (c), which shares the bands
    for px, py, _, _, pr in np.array(info["pillars"]):
        ax.add_patch(plt.Circle((px, py), pr, color="#9c9c9c", lw=0, zorder=1))
    ax.add_patch(plt.Rectangle((-w, -w), 2 * w, 2 * w, fill=False, ec=INK2, lw=0.8, zorder=4))
    for (a, r, _), f in sorted(flights.items()):
        if a != arm or r != room:
            continue
        seg = np.stack([f["p"][:-1, :2], f["p"][1:, :2]], axis=1)
        lc = LineCollection(seg, cmap=CMAP, norm=NORM, linewidths=1.3, zorder=2, capstyle="round")
        lc.set_array(np.clip(f["v"][1:], 0, 5))
        ax.add_collection(lc)
        ax.plot(*f["p"][0, :2], "o", color=INK2, ms=2.2, zorder=3)
        ax.plot(*f["p"][-1, :2], "s", color=INK2, ms=2.2, zorder=3)
        hit = f["c"] < 0
        first = hit & ~np.r_[False, hit[:-1]]
        if first.any():
            ax.plot(f["p"][first, 0], f["p"][first, 1], "x", color=RED, ms=6, mew=1.6, zorder=6, clip_on=False,
                    path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")])
    ax.set_xlim(-w - 0.4, w + 0.4)
    ax.set_ylim(-w - 0.4, w + 0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=7, loc="left", pad=2)


def speed(ax, flights: dict, info: dict, room: str) -> None:
    layout = D.Layout(info["layout"])
    band_patches(ax, layout, 0, 4.9, 4.85)
    grid = np.linspace(-7, 7, 141)
    for arm, color, ls, label in (("none_v1", INK2, (0, (3, 1.5)), "Fixed 1 m/s"), ("none_v2", R.AQUA, "-", "Fixed 2 m/s"),
                                  ("pixelhj", R.BLUE, "-", "Ours")):
        curves = []
        for (a, r, _), f in flights.items():
            if a == arm and r == room:
                order = np.argsort(f["p"][:, 0])
                curves.append(np.interp(grid, f["p"][order, 0], f["v"][order], left=np.nan, right=np.nan))
        ax.plot(grid, np.nanmedian(np.array(curves), axis=0), color=color, ls=ls, lw=1.3, label=label)
    ax.set_xlim(-7, 7)
    ax.set_ylim(0, 4.9)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("$x$ along the room (m)")
    ax.set_ylabel("Speed (m/s)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, handlelength=1.8,
              borderaxespad=0.1, columnspacing=1.0)
    ax.text(-0.1, 1.0, "(c)", transform=ax.transAxes, fontsize=7, va="bottom")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--room", default="shuffled1", help="a room where the fixed 2 m/s cap collides")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    style()
    rooms, flights = R.load(args.results)
    info = rooms[args.room]
    fig = plt.figure(figsize=(3.45, 2.8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.05], height_ratios=[1.0, 0.62], hspace=0.28, wspace=0.06,
                          left=0.1, right=0.9, top=0.95, bottom=0.12)
    paths(fig.add_subplot(gs[0, 0]), flights, info, "pixelhj", args.room, "(a) Ours")
    paths(fig.add_subplot(gs[0, 1]), flights, info, "none_v2", args.room, "(b) No filter, fixed 2 m/s")
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=NORM), cax=cax, ticks=[0, 1, 2, 3, 4, 5])
    cb.set_label("Speed (m/s)", fontsize=6.5, labelpad=1)
    cb.ax.tick_params(labelsize=6, length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    speed(fig.add_subplot(gs[1, :2]), flights, info, args.room)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".png"), dpi=300)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
