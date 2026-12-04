#!/usr/bin/env python3
"""Route comparison summary: PixelHJ vs OCR v3D vs no filter on PixelHJ's success-rate routes.

Reads the three deploy-run folders (PixelHJ scripts/airstack/route_flight.py batch for PixelHJ,
baselines/ocr/ocr3d_routes.py batch for OCR v3D and no filter) and writes to --out:
- per_route.csv: one row per (method, room, route);
- tables.md: the headline, per-room and blocked/clear tables (pasted into results_summary.md);
- min_clearance.png: each route's least true clearance per method and room.

A route is "blocked" when its straight start-goal line passes through an obstacle (deploy's
blocked_routes: 5 per room), else "clear". Success, collision and timeout are success_table.py's:
collision = the 0.1 m body sphere's true clearance < 0 at some step; success = goal reached (0.2 m)
with no collision; timeout = neither within 50 s.

    python3 baselines/routes_summary.py   # defaults: baselines/results/routes/<method>/deploy
Needs PixelHJ importable (jax stand-ins are registered when jax is missing).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (before PixelHJ's jax stand-ins, which break matplotlib's unit registry)
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
METHODS = (("pixelhj", "PixelHJ", "network_full", "#00b894"),
           ("ocr3d", "OCR v3D", "ocr3d", "#257de0"),
           ("none", "No filter", "none", "#f47230"))
"""(folder, label, flight-file name, colour): categorical slots 3, 1, 2 of the reference palette; OCR v3D
and no filter keep the slots of the earlier summaries (plot_flights.py)."""
ROOMS = (182, 39, 55)
DT = 0.05
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CLIP = -1.5  # m: the figure's left edge; routes beyond it (fly-aways) are drawn at the edge


def blocked_lines(pixelhj: Path, plan: Path) -> dict:
    """{(room, route): (blocked, straight length m)} from the plan's routes and the true room."""
    sys.path.insert(0, str(pixelhj / "scripts" / "airstack"))
    import route_flight as RF

    record = json.loads(plan.read_text())
    cwd = os.getcwd()
    os.chdir(pixelhj)
    try:
        deploy = RF.Deploy(str(pixelhj), record["config"], record["set"], record["network"], "cpu")
        out = {}
        for seed in ROOMS:
            room = deploy.room(seed).room
            for k, r in enumerate(record["rooms"][str(seed)]["routes"]):
                a, b = np.array(r["start"]), np.array(r["goal"])
                line = a + np.linspace(0, 1, 400)[:, None] * (b - a)
                out[(seed, k)] = (bool((room.clearance(line) < 0).any()), float(np.linalg.norm(b - a)))
        return out
    finally:
        os.chdir(cwd)


def rows(root: Path, lines: dict) -> list[dict]:
    out = []
    for folder, label, name, _ in METHODS:
        for seed in ROOMS:
            for k in range(10):
                path = root / folder / "deploy" / f"room{seed}" / f"route{k}" / f"{name}.json"
                s = json.loads(path.read_text())["summary"]
                collided = s["collision_steps"] > 0
                reached = s["reached_at"] is not None
                out.append(dict(method=label, room=seed, route=k, blocked=lines[(seed, k)][0],
                                line_m=round(lines[(seed, k)][1], 2),
                                outcome="success" if reached and not collided else "collision" if collided else "timeout",
                                reached_goal=reached, reached_at_s=s["reached_at"], collided=collided,
                                time_in_collision_s=round(s["collision_steps"] * DT, 2),
                                min_true_clearance_m=round(s["min_true_clearance"], 3),
                                path_m=round(s["path_length"], 2), speed_mps=round(s["path_length"] / (s["steps"] * DT), 2),
                                changed_share=round(s["changed_share"], 3), final_distance_m=round(s["final_distance"], 3)))
    return out


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f} %)" if d else "-"


def tables(r: list[dict]) -> str:
    lines = ["| Method | Success | Collision | Timeout | Reached goal (any) | Mean speed | Mean time to goal (successes) | Least clearance | Median least clearance | Mean time in collision | Commands changed |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, label, _, _ in METHODS:
        x = [a for a in r if a["method"] == label]
        n, succ = len(x), [a for a in x if a["outcome"] == "success"]
        tg = f"{np.mean([a['reached_at_s'] for a in succ]):.1f} s" if succ else "-"
        lines.append(f"| {label} | {pct(len(succ), n)} | {pct(sum(a['collided'] for a in x), n)} "
                     f"| {pct(sum(a['outcome'] == 'timeout' for a in x), n)} | {pct(sum(a['reached_goal'] for a in x), n)} "
                     f"| {np.mean([a['speed_mps'] for a in x]):.2f} m/s | {tg} "
                     f"| {min(a['min_true_clearance_m'] for a in x):+.2f} m | {np.median([a['min_true_clearance_m'] for a in x]):+.2f} m "
                     f"| {np.mean([a['time_in_collision_s'] for a in x]):.1f} s | {100 * np.mean([a['changed_share'] for a in x]):.0f} % |")
    lines += ["", "| Method | " + " | ".join(f"Room {s}" for s in ROOMS) + " | Blocked line (15) | Clear line (15) |",
              "|---|" + "---|" * (len(ROOMS) + 2)]
    for _, label, _, _ in METHODS:
        x = [a for a in r if a["method"] == label]
        cells = []
        for seed in ROOMS:
            y = [a for a in x if a["room"] == seed]
            cells.append(f"{sum(a['outcome'] == 'success' for a in y)}/{len(y)}")
        for b in (True, False):
            y = [a for a in x if a["blocked"] == b]
            cells.append(f"{sum(a['outcome'] == 'success' for a in y)}/{len(y)}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def figure(r: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, len(ROOMS), figsize=(12, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, seed in zip(axes, ROOMS):
        ax.axvline(0.0, color=INK2, lw=1.0, zorder=1)
        for i, (_, label, _, col) in enumerate(METHODS):
            y0 = len(METHODS) - 1 - i
            x = [a for a in r if a["method"] == label and a["room"] == seed]
            c = np.array([a["min_true_clearance_m"] for a in x])
            jit = y0 + rng.uniform(-0.18, 0.18, len(x))
            reached = np.array([a["reached_goal"] for a in x])
            cx = np.maximum(c, CLIP)
            ax.scatter(cx[reached], jit[reached], s=46, color=col, edgecolor="white", linewidth=1.5, zorder=3)
            ax.scatter(cx[~reached], jit[~reached], s=46, facecolor="white", edgecolor=col, linewidth=2.0, zorder=3)
            off = sorted(c[c < CLIP])
            if off:
                ax.text(CLIP + 0.04, y0 + 0.3, "off-scale: " + ", ".join(f"{v:.0f}" for v in off) + " m",
                        fontsize=8, color=INK2, va="center")
        ax.set_title(f"Room {seed}", fontsize=11, color=INK, loc="left")
        ax.set_xlim(CLIP - 0.1, 0.85)
        ax.set_xlabel("least true clearance beyond the 0.1 m body (m)", fontsize=9, color=INK2)
        ax.text(-0.04, -0.62, "collision", ha="right", fontsize=8, color=INK2)
        ax.text(0.04, -0.62, "safe", ha="left", fontsize=8, color=INK2)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_ylim(-0.75, len(METHODS) - 0.4)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(colors=INK2, labelsize=9, left=False)
    axes[0].set_yticks(range(len(METHODS)))
    axes[0].set_yticklabels([m[1] for m in METHODS][::-1], fontsize=10, color=INK)
    for t, (_, _, _, col) in zip(axes[0].get_yticklabels(), METHODS[::-1]):
        t.set_color(INK)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", ls="", markersize=7, color=INK2, markeredgecolor="white", label="reached the goal"),
               Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor="white", markeredgecolor=INK2,
                      markeredgewidth=2, label="did not reach the goal")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("Least true clearance per route (30 routes per method, same path pilot)", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=HERE / "results" / "routes", help="<runs>/<method>/deploy")
    ap.add_argument("--pixelhj", type=Path, default=Path(os.environ.get("PIXELHJ", Path.home() / "Development/PixelHJ")))
    ap.add_argument("--out", type=Path, default=HERE / "results" / "summary_routes")
    ap.add_argument("--lines-only", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.lines_only:  # child process: PixelHJ's imports break matplotlib's unit registry in the same process
        found = blocked_lines(args.pixelhj, args.runs / "none" / "plan.json")
        args.lines_only.write_text(json.dumps([[s, k, b, m] for (s, k), (b, m) in found.items()]))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "routes_lines.json"
    import subprocess

    subprocess.run([sys.executable, __file__, "--runs", str(args.runs), "--pixelhj", str(args.pixelhj),
                    "--lines-only", str(cache)], check=True)
    lines = {(s, k): (b, m) for s, k, b, m in json.loads(cache.read_text())}
    r = rows(args.runs, lines)
    with open(args.out / "per_route.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)
    md = tables(r)
    (args.out / "tables.md").write_text(md)
    figure(r, args.out / "min_clearance.png")
    print(md)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
