#!/usr/bin/env python3
"""Tables and figures for the varying-density rooms (density_fly.py outputs).

Writes into --summary:
- tables.md: per arm, success, collision, the 95 % upper bound on the collision rate, time to goal,
  mean speed; median speed and collisions per band; collisions by where they happened;
- per_route.csv;
- speed_along.png: speed against x on the fixed-layout room, PixelHJ against fixed speed caps;
- paths.png: top-down paths on the fixed-layout room, coloured by speed, collisions marked;
- tradeoff.png: collision rate against mean time to goal, every arm.

    python3 baselines/density/density_report.py --results baselines/results/density/full --summary baselines/density/summary
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from scipy.stats import beta  # noqa: E402

import density_room as D  # noqa: E402

DT = 0.05
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
ARMS = ["pixelhj", "none_v1", "none_v2", "none_v3", "none_v5", "ocr_v1", "ocr_v2", "ocr_v3", "ocr_v5"]
LABEL = {"pixelhj": "PixelHJ", "none_v1": "No filter, 1 m/s", "none_v2": "No filter, 2 m/s", "none_v3": "No filter, 3 m/s",
         "none_v5": "No filter, 5 m/s", "ocr_v1": "OCR, 1 m/s", "ocr_v2": "OCR, 2 m/s", "ocr_v3": "OCR, 3 m/s",
         "ocr_v5": "OCR, 5 m/s"}
BANDS = ["start", "open", "sparse", "dense", "gate", "goal"]


def bound(c: int, n: int) -> float:
    return 1.0 if c == n else float(beta.ppf(0.95, c + 1, n - c))


def load(results: Path) -> "tuple[dict, dict]":
    rooms, flights = {}, {}
    for room_dir in sorted(results.iterdir()):
        if not (room_dir / "room.json").exists():
            continue
        info = json.loads((room_dir / "room.json").read_text())
        rooms[room_dir.name] = info
        layout = D.Layout(info["layout"])
        for f in sorted(room_dir.glob("route*/*.json")):
            arm = f.stem
            res = json.loads(f.read_text())
            r, s = res["record"], res["summary"]
            p = np.array(r["position"], float)
            c = np.array(r["true_clearance"], float)
            v = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1) / DT]
            bands = np.array([D.band_of(x, layout) for x in p[:, 0]])
            flights[(arm, room_dir.name, int(f.parent.name[5:]))] = {
                "p": p, "c": c, "v": v, "bands": bands, "reached_at": s["reached_at"],
                "collided": bool(s["collision_steps"] > 0), "min_clearance": float(s["min_true_clearance"])}
    return rooms, flights


def tables(flights: dict, out: Path) -> dict:
    lines, summary, rows = [], {}, []
    lines.append("| Arm | Flights | Success | Collision | 95 % upper bound on collision rate | Mean time to goal (successes) | Mean speed |")
    lines.append("|---|---|---|---|---|---|---|")
    for arm in ARMS:
        fl = {k: v for k, v in flights.items() if k[0] == arm}
        if not fl:
            continue
        n = len(fl)
        col = sum(f["collided"] for f in fl.values())
        suc = [f for f in fl.values() if f["reached_at"] is not None and not f["collided"]]
        t = float(np.mean([f["reached_at"] for f in suc])) if suc else None
        speed = float(np.mean([np.mean(f["v"][1:]) for f in fl.values()]))
        summary[arm] = {"n": n, "success": len(suc), "collision": col, "bound": bound(col, n), "time": t, "speed": speed,
                        "time_all": float(np.mean([f["reached_at"] if f["reached_at"] is not None else len(f["v"]) * DT for f in fl.values()]))}
        lines.append(f"| {LABEL[arm]} | {n} | {len(suc)}/{n} | {col}/{n} | {bound(col, n):.2f} | "
                     f"{'–' if t is None else f'{t:.1f} s'} | {speed:.2f} m/s |")
        for (a, room, k), f in sorted(fl.items()):
            first = int(np.argmax(f["c"] < 0)) if f["collided"] else None
            rows.append({"arm": a, "room": room, "route": k, "reached_at": f["reached_at"], "collided": f["collided"],
                         "min_clearance": round(f["min_clearance"], 4), "collision_band": f["bands"][first] if first is not None else "",
                         "time_s": round(len(f["v"]) * DT, 2)})
    lines += ["", "Median speed (m/s) per band, all flights; collisions counted in the band of the first colliding step.", ""]
    lines.append("| Arm | " + " | ".join(BANDS) + " | Collisions by band |")
    lines.append("|---|" + "---|" * (len(BANDS) + 1))
    for arm in summary:
        fl = [f for k, f in flights.items() if k[0] == arm]
        cells = []
        for b in BANDS:
            sp = np.concatenate([f["v"][1:][f["bands"][1:] == b] for f in fl])
            cells.append(f"{np.median(sp):.2f}" if len(sp) else "–")
        where = [r["collision_band"] for r in rows if r["arm"] == arm and r["collision_band"]]
        counts = ", ".join(f"{b} {where.count(b)}" for b in BANDS if where.count(b))
        lines.append(f"| {LABEL[arm]} | " + " | ".join(cells) + f" | {counts or 'none'} |")
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    with open(out / "per_route.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))
    return summary


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def shade_bands(ax, layout: D.Layout, y_text: float) -> None:
    for i, (kind, x0, x1) in enumerate(layout.bands()):
        if kind != "open":
            ax.axvspan(x0, x1, color="#000000", alpha={"sparse": 0.04, "dense": 0.10, "gate": 0.07}[kind], lw=0)
        ax.text(0.5 * (x0 + x1), y_text, kind, ha="center", va="top", fontsize=8.5, color=TEXT2)


def speed_along(flights: dict, rooms: dict, out: Path, room: str) -> None:
    layout = D.Layout(rooms[room]["layout"])
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    style(ax)
    shade_bands(ax, layout, 5.9)
    grid = np.linspace(-7, 7, 141)
    for arm, color, label in (("pixelhj", BLUE, "PixelHJ"), ("none_v5", ORANGE, "No filter, 5 m/s"), ("none_v2", AQUA, "No filter, 2 m/s")):
        curves = []
        for (a, r, k), f in flights.items():
            if a != arm or r != room:
                continue
            order = np.argsort(f["p"][:, 0])
            x, v = f["p"][order, 0], f["v"][order]
            curves.append(np.interp(grid, x, v, left=np.nan, right=np.nan))
            hit = f["c"] < 0
            if hit.any():
                ax.plot(f["p"][hit, 0], f["v"][hit], "x", color=color, ms=5, mew=1.2, alpha=0.8)
        if curves:
            ax.plot(grid, np.nanmedian(np.array(curves), axis=0), color=color, lw=2, label=label)
    ax.set_xlim(-7, 7)
    ax.set_ylim(0, 6)
    ax.set_xlabel("x along the room (m)", color=TEXT, fontsize=9.5)
    ax.set_ylabel("Speed (m/s)", color=TEXT, fontsize=9.5)
    n = sum(1 for k in flights if k[0] == "pixelhj" and k[1] == room)
    ax.set_title(f"Speed through the bands (median of {n} route{'s' if n != 1 else ''}; × = in collision)",
                 color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.93))
    fig.tight_layout()
    fig.savefig(out / "speed_along.png")
    plt.close(fig)


def paths(flights: dict, rooms: dict, out: Path, room: str) -> None:
    info = rooms[room]
    layout = D.Layout(info["layout"])
    pillars = np.array(info["pillars"])
    arms = [("pixelhj", "PixelHJ"), ("none_v5", "No filter, 5 m/s"), ("none_v2", "No filter, 2 m/s")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), dpi=160, sharey=True)
    norm = plt.Normalize(0, 5)
    # plasma (purple slow, orange fast), perceptually uniform; its palest yellow cut so fast segments show on white
    cmap = matplotlib.colors.ListedColormap(plt.get_cmap("plasma")(np.linspace(0.0, 0.88, 256)), name="plasma_cut")
    for ax, (arm, title) in zip(axes, arms):
        ax.set_aspect("equal")
        for kind, x0, x1 in layout.bands():
            if kind != "open":
                ax.add_patch(plt.Rectangle((x0, -D.HALF_WIDTH), x1 - x0, 2 * D.HALF_WIDTH, color="#000000", lw=0,
                                           alpha={"sparse": 0.04, "dense": 0.10, "gate": 0.07}[kind]))
            ax.text(0.5 * (x0 + x1), D.HALF_WIDTH - 0.2, kind, ha="center", va="top", fontsize=7.5, color=TEXT2)
        for px, py, _, _, pr in pillars:
            ax.add_patch(plt.Circle((px, py), pr, color="#9c9c9c", lw=0))
        for (a, r, k), f in flights.items():
            if a != arm or r != room:
                continue
            seg = np.stack([f["p"][:-1, :2], f["p"][1:, :2]], axis=1)
            lc = LineCollection(seg, cmap=cmap, norm=norm, linewidths=2)
            lc.set_array(np.clip(f["v"][1:], 0, 5))
            ax.add_collection(lc)
            hit = f["c"] < 0
            first = hit & ~np.r_[False, hit[:-1]]  # one mark where each collision begins
            if first.any():
                ax.plot(f["p"][first, 0], f["p"][first, 1], "x", color="#e00000", ms=10, mew=2.6, zorder=5, clip_on=False,
                        path_effects=[patheffects.withStroke(linewidth=3.5, foreground="white")])
            ax.plot(*f["p"][0, :2], "o", color=TEXT2, ms=3)
            ax.plot(*f["p"][-1, :2], "s", color=TEXT2, ms=3)
        w = D.HALF_WIDTH  # the room's walls, with a margin showing flights that went through them
        ax.add_patch(plt.Rectangle((-w, -w), 2 * w, 2 * w, fill=False, ec=TEXT2, lw=1.2, zorder=4))
        ax.set_xlim(-w - 0.9, w + 0.9)
        ax.set_ylim(-w - 0.9, w + 0.9)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.tick_params(colors=TEXT2, labelsize=8)
        for side in ax.spines.values():
            side.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01, ticks=[0, 1, 2, 3, 4, 5])
    cb.set_label("Speed (m/s)", color=TEXT, fontsize=9)
    cb.ax.tick_params(colors=TEXT2, labelsize=8)
    fig.suptitle("Top-down paths, fixed-layout room (grey: pillars; red ×: a collision begins)", color=TEXT, fontsize=10.5, x=0.02, ha="left")
    fig.savefig(out / "paths.png", bbox_inches="tight")
    plt.close(fig)


def tradeoff(summary: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4), dpi=160)
    style(ax)
    # OCR's points sit on or next to no filter's: label caps once (no filter, right), OCR's to the left
    for prefix, color, label, offset, ha in (("none_v", ORANGE, "No filter, fixed speed cap", (7, 4), "left"),
                                             ("ocr_v", VIOLET, "OCR, fixed speed cap", (-7, -11), "right")):
        pts = sorted((float(a[len(prefix):]), summary[a]) for a in summary if a.startswith(prefix))
        if not pts:
            continue
        xs = [s["time_all"] for _, s in pts]
        ys = [s["collision"] / s["n"] for _, s in pts]
        ax.plot(xs, ys, "-o", color=color, lw=2, ms=6, label=label, mec="white", mew=1.2)
        for (cap, _), x, y in zip(pts, xs, ys):
            ax.annotate(f"{cap:g} m/s", (x, y), textcoords="offset points", xytext=offset, ha=ha, fontsize=8, color=TEXT2)
    if "pixelhj" in summary:
        s = summary["pixelhj"]
        x, y = s["time_all"], s["collision"] / s["n"]
        ax.plot([x], [y], "o", color=BLUE, ms=10, label="PixelHJ (no cap)", mec="white", mew=1.5, zorder=5)
        ax.annotate("PixelHJ", (x, y), textcoords="offset points", xytext=(-4, 12), ha="right", fontsize=8.5, color=TEXT)
    ax.set_xlabel("Mean flight time (s)", color=TEXT, fontsize=9.5)
    ax.set_ylabel("Share of flights with a collision", color=TEXT, fontsize=9.5)
    ax.set_ylim(-0.08, 1.03)
    ax.set_title("Speed against safety, varying-density rooms", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "tradeoff.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--room", default="fixed0", help="the room of the figures")
    args = ap.parse_args()
    args.summary.mkdir(parents=True, exist_ok=True)
    rooms, flights = load(args.results)
    summary = tables(flights, args.summary)
    (args.summary / "summary.json").write_text(json.dumps(summary, indent=1))
    if args.room in rooms:
        speed_along(flights, rooms, args.summary, args.room)
        paths(flights, rooms, args.summary, args.room)
    tradeoff(summary, args.summary)


if __name__ == "__main__":
    main()
