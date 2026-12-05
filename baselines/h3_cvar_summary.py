#!/usr/bin/env python3
"""H3 (Gaussian half): PixelHJ under Gaussian state-estimate noise, with and without a risk-adjusted tube.

Subcommands:
    calibrate  Estimate error Sigma from flights flown with `fly_routes.py --state est`: per control step,
               PX4's estimate (record est_position, est_velocity) minus the simulator's true state (position,
               true_velocity). Writes sigma.json ({"cov": 6x6, "std": 6, "mean": 6, ...}), which
               `fly_routes.py --zeta-sigma` reads.
    summary    Per arm: success_table.py's row (same scoring as the noise-free baseline) plus the tube-violation
               rate (share of control steps whose true |p - p_ref| exceeds k_rho zeta, zeta the tube the filter
               was queried at), estimate-error statistics (EKF divergence check), median least clearance.
               Writes arms.json, tables.md and fig4b.png.

    python3 baselines/h3_cvar_summary.py calibrate <deploy dir>... --out sigma.json
    python3 baselines/h3_cvar_summary.py summary --arm label=<deploy dir> ... --baseline <deploy dir> --out <folder>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DT = 0.05
SOURCE = "network_full"


def flights(folder: Path) -> list[tuple[str, dict]]:
    out = [(f"{p.parent.parent.name}/{p.parent.name}", json.loads(p.read_text()))
           for p in sorted(folder.glob(f"room*/route*/{SOURCE}.json"))]
    return [(n, f) for n, f in out if "record" in f]  # skip pod placeholders ({"placeholder": ...})


def errors(record: dict) -> np.ndarray | None:
    """[steps, 6] estimate minus truth (position, velocity), or None without an estimate."""
    if "est_position" not in record:
        return None
    ep = np.array(record["est_position"]) - np.array(record["position"])
    ev = np.array(record["est_velocity"]) - np.array(record["true_velocity"])
    return np.hstack([ep, ev])


def calibrate(args: argparse.Namespace) -> None:
    rows = [e for d in args.dirs for _, f in flights(Path(d)) if (e := errors(f["record"])) is not None]
    if not rows:
        raise SystemExit("no flights with est_position")
    err = np.vstack(rows)
    cov = np.cov(err.T)
    out = {"cov": cov.tolist(), "std": np.sqrt(np.diag(cov)).tolist(), "mean": err.mean(0).tolist(),
           "steps": len(err), "flights": len(rows), "from": [str(d) for d in args.dirs],
           "note": "estimate - true, control steps of the scored flights; (px py pz vx vy vz)"}
    Path(args.out).write_text(json.dumps(out, indent=1))
    std = np.sqrt(np.diag(cov))
    print(f"steps {len(err)} flights {len(rows)}")
    print("mean", np.round(err.mean(0), 4))
    print("std ", np.round(std, 4))
    print("corr p-v (x,y,z)", np.round([cov[i, i + 3] / (std[i] * std[i + 3]) for i in range(3)], 3))
    print("|e_p| p50/p95/max", np.round(np.percentile(np.linalg.norm(err[:, :3], axis=1), [50, 95, 100]), 4))


def score(folders: list[Path], out: Path) -> list[dict]:
    """success_table.py rows (via success_table_host.py: jax stand-ins), also written to `out`."""
    subprocess.run([sys.executable, str(HERE / "success_table_host.py"), *map(str, folders), "--out", str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def arm_stats(folder: Path) -> dict:
    """Tube violations, zeta, estimate error and per-flight extras of one arm."""
    viol = steps = 0
    zetas, zeta_ratio, max_err, lates, per = [], [], [], [], []
    for name, f in flights(folder):
        r, a, s = f["record"], f.get("airstack", {}), f["summary"]
        room, route = name.split("/")
        goal = np.array(json.loads((folder / room / "routes.json").read_text())[int(route[5:])]["goal"])
        d0 = float(np.linalg.norm(np.array(r["position"][0]) - goal))
        progress = (d0 - s["final_distance"]) / (s["steps"] * DT)
        k_rho = a.get("position_gain", 1.0)
        e = np.linalg.norm(np.array(r["position"]) - np.array(r["reference"]), axis=1)
        zeta = np.array(r["zeta"])
        v = e > k_rho * zeta
        viol += int(v.sum())
        steps += len(v)
        zetas.append(zeta)
        if "zeta_p_risk" in r:
            zeta_ratio.append(np.array(r["zeta_p_risk"]) / np.maximum(np.array(r["zeta_p"]), 1e-9))
        err = errors(r)
        m = float(np.linalg.norm(err[:, :3], axis=1).max()) if err is not None else 0.0
        max_err.append(m)
        lates.append(a.get("late_steps", 0))
        per.append({"flight": name, "violation_rate": float(v.mean()), "max_est_err_p": m,
                    "min_clearance": f["summary"]["min_true_clearance"],
                    "reached": f["summary"]["reached_at"] is not None,
                    "collided": f["summary"]["collision_steps"] > 0,
                    "turned_over": a.get("turned_over", False), "progress_speed": progress,
                    "brake_share": s["statuses"].get("brake", 0) / s["steps"],
                    "rtf": s["timing"]["real_time_factor"], "late_share": a.get("late_steps", 0) / s["steps"],
                    "max_late_s": a.get("max_late_s", 0.0)})
    z = np.concatenate(zetas) if zetas else np.array([np.nan])
    t = []
    for _, f in flights(folder):
        t += [x.get("zeta_risk", 0.0) for x in f["record"]["timing_ms"] if isinstance(x, dict)]
    return {"violation_rate": viol / steps if steps else None, "steps": steps,
            "zeta_median": float(np.median(z)), "zeta_p95": float(np.percentile(z, 95)),
            "risk_ratio_median": float(np.median(np.concatenate(zeta_ratio))) if zeta_ratio else None,
            "max_est_err_p": float(max(max_err)) if max_err else None,
            "late_steps": int(sum(lates)), "zeta_risk_ms_median": float(np.median(t)) if t else None,
            "progress_speed": float(np.mean([q["progress_speed"] for q in per])),
            "brake_share_median": float(np.median([q["brake_share"] for q in per])),
            "rtf_median": float(np.median([q["rtf"] for q in per])),
            "late_share": float(np.mean([q["late_share"] for q in per])),
            "timeouts": sum(not q["reached"] and not q["collided"] and not q["turned_over"] for q in per),
            "per_flight": per}


def summary(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = [(a.rsplit("=", 1)[0], Path(a.rsplit("=", 1)[1])) for a in args.arm]  # labels may hold "="
    if args.baseline:
        arms = [("No noise", Path(args.baseline)), *arms]
    if args.common:
        arms = common_routes(arms, out / "common")
    table = score([p for _, p in arms], out / "success_table.json")
    result = []
    for (label, folder), row in zip(arms, table, strict=True):
        st = arm_stats(folder)
        mins = [r["min_clearance"] for r in row["flights_by_route"]]
        n = row["flights"]
        result.append({"arm": label, "folder": str(folder), **{k: v for k, v in row.items() if k != "flights_by_route"},
                       "median_min_clearance": float(np.median(mins)) if mins else None,
                       "rule_of_three": 3.0 / n if n and row["collision"] == 0 else None, **st})
    (out / "arms.json").write_text(json.dumps(result, indent=1))
    lines = ["| Arm | Success | Collision | 95 % upper (collision) | Mean speed | Mean time to goal | "
             "Least clearance | Median least clearance | Tube violations | Median ζ | Max est. error |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in result:
        n = r["flights"]
        goal_time = "—" if r["mean_goal_time"] is None else f"{r['mean_goal_time']:.1f} s"
        lines.append(
            f"| {r['arm']} | {r['success']}/{n} ({100 * r['success'] / n:.0f} %) | {r['collision']}/{n} "
            f"({100 * r['collision'] / n:.0f} %) | {100 * r['collision_rate_95_upper']:.0f} % | "
            f"{r['mean_speed']:.2f} m/s | {goal_time} | "
            f"{r['min_true_clearance']:+.2f} m | "
            f"{r['median_min_clearance']:+.2f} m | {100 * r['violation_rate']:.2f} % | {r['zeta_median']:.3f} m | "
            f"{(r['max_est_err_p'] or 0):.3f} m |")
    lines += ["", "| Arm | Goal / collision / timeout | Progress speed | Brake share (median) | ζ̃ / ζ (median) | "
              "ζ̃ cost | Real-time factor (median) | Late steps |", "|---|---|---|---|---|---|---|---|"]
    for r in result:
        rr, ms = r["risk_ratio_median"], r["zeta_risk_ms_median"]
        lines.append(
            f"| {r['arm']} | {r['success']} / {r['collision']} / {r['timeouts']} | {r['progress_speed']:.2f} m/s | "
            f"{100 * r['brake_share_median']:.0f} % | {f'{rr:.2f}' if rr else '—'} | {f'{ms:.2f} ms' if ms else '—'} | "
            f"{r['rtf_median']:.2f} | {100 * r['late_share']:.0f} % |")
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if args.figure == "dial":
        figure_dial(result, out / "fig4b.png")
    else:
        levels = dict(kv.split("=", 1) for kv in args.level)
        figure(result, out / "fig4b.png", args.alpha, levels)


def common_routes(arms: list[tuple[str, Path]], root: Path) -> list[tuple[str, Path]]:
    """Each arm restricted to the routes every arm flew: a folder of links per arm under `root`."""
    import shutil

    have = [{n for n, _ in flights(folder)} for _, folder in arms]
    keep = set.intersection(*have)
    print(f"common routes: {len(keep)} (per arm {[len(h) for h in have]}); left out "
          f"{sorted(set.union(*have) - keep)}")
    shutil.rmtree(root, ignore_errors=True)
    out = []
    for i, (label, folder) in enumerate(arms):
        dst = root / f"arm{i}"
        dst.mkdir(parents=True)
        for f in folder.iterdir():
            if f.is_file():
                (dst / f.name).symlink_to(f.resolve())
        for name in sorted(keep):
            room, route = name.split("/")
            (dst / room).mkdir(exist_ok=True)
            if not (dst / room / "routes.json").exists():
                (dst / room / "routes.json").symlink_to((folder / room / "routes.json").resolve())
            (dst / room / route).symlink_to((folder / room / route).resolve())
        out.append((label, dst))
    return out


def split(label: str) -> tuple[str, str]:
    """'lo:CVaR' -> ('lo', 'CVaR'); 'No noise' -> ('', 'No noise')."""
    return tuple(label.split(":", 1)) if ":" in label else ("", label)


def figure(result: list[dict], path: Path, alpha: float, levels: dict) -> None:
    """Fig. 4b: (left) collision rate against progress speed (net approach to the goal per second of flight;
    path length over time counts hover wobble as speed), one point per arm and noise level, the noise-free
    reference in grey; (right) tube-violation rate per arm, one bar per noise level, the CVaR target alpha dashed.
    `levels` maps a level key to its legend text, in order (first = filled markers, second = hollow).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from h3_style import COLORS, GRID, INK, INK2, MARKERS

    plt.rcParams.update({"font.size": 6, "font.family": "DejaVu Sans", "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                         "ytick.major.size": 2, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK})
    cm = 1 / 2.54
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.5 * cm, 3.0 * cm), gridspec_kw={"width_ratios": [1.25, 1]})
    keys = list(levels)
    by = {split(r["arm"]): r for r in result}
    arms = [a for a in ("None", "kσ", "CVaR") if any((k, a) in by for k in keys)]
    for arm in arms:
        pts = [(by[(k, arm)]["progress_speed"], 100 * by[(k, arm)]["collision_rate"]) for k in keys if (k, arm) in by]
        if len(pts) > 1:
            ax.plot(*zip(*pts, strict=True), color=COLORS[arm], lw=0.5, zorder=2)
        for i, k in enumerate(keys):
            if (k, arm) in by:
                r = by[(k, arm)]
                ax.plot(r["progress_speed"], 100 * r["collision_rate"], MARKERS[arm], color=COLORS[arm], ms=3.6,
                        mfc=COLORS[arm] if i == 0 else "white", mew=0.8, zorder=3)
    if ("", "No noise") in by:
        r = by[("", "No noise")]
        ax.plot(r["progress_speed"], 100 * r["collision_rate"], "o", color=COLORS["No noise"], ms=3.6, zorder=3)
        ax.annotate("no noise", (r["progress_speed"], 100 * r["collision_rate"]), xytext=(-3, 3),
                    textcoords="offset points", ha="right", fontsize=5.5, color=INK2)
    ax.set_xlabel("Progress to goal (m/s)", labelpad=1)
    ax.set_ylabel("Collisions (%)", labelpad=1)
    ax.set_ylim(bottom=-3)
    ax.grid(color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    width = 0.8 / max(1, len(keys))
    for i, k in enumerate(keys):
        xs = [j + (i - (len(keys) - 1) / 2) * width for j, a in enumerate(arms) if (k, a) in by]
        ys = [100 * by[(k, a)]["violation_rate"] for a in arms if (k, a) in by]
        cs = [COLORS[a] for a in arms if (k, a) in by]
        bx.bar(xs, ys, width=width * 0.9, color=cs if i == 0 else "white", edgecolor=cs, lw=0.8)
    bx.axhline(100 * alpha, color=INK, lw=0.6, ls=(0, (2, 1.5)))
    bx.text(len(arms) - 0.5, 100 * alpha, f"α = {alpha:g}", ha="right", va="bottom", fontsize=5.5, color=INK)
    bx.set_xticks(range(len(arms)), ["no mitig." if a == "None" else a for a in arms])
    bx.set_ylabel("Tube viol. (%)", labelpad=1)
    bx.grid(axis="y", color=GRID, lw=0.4)
    bx.set_axisbelow(True)
    for a_ in (ax, bx):
        for side in ("top", "right"):
            a_.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker=MARKERS[a], color=COLORS[a], ls="", ms=3.6, mew=0.8,
                          label="no mitig." if a == "None" else a) for a in arms]
    handles += [plt.Line2D([], [], marker="s", color=INK2, ls="", ms=3.6, mew=0.8,
                           mfc=INK2 if i == 0 else "white", label=levels[k]) for i, k in enumerate(keys)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=5.5,
               handletextpad=0.1, columnspacing=0.9, ncol=len(handles))
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0, 1, 0.87))
    fig.savefig(path, dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    print("wrote", path)


def figure_dial(result: list[dict], path: Path) -> None:
    """Fig. 4b, the risk dial at one noise level. Left: success against tube-violation rate; the CVaR arms
    (labels "CVaR α=<a>") joined in order of α and labelled with it, the worst-case tube, no mitigation and the
    noise-free reference. Right: collision rate per arm with its 95 % upper bound.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from h3_style import COLORS, GRID, INK, INK2, MARKERS

    plt.rcParams.update({"font.size": 6, "font.family": "DejaVu Sans", "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                         "ytick.major.size": 2, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK})
    cm = 1 / 2.54
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.5 * cm, 3.0 * cm), gridspec_kw={"width_ratios": [1.3, 1]})

    def kind(label: str) -> str:
        return "CVaR" if label.startswith("CVaR") else label

    cvar = sorted([r for r in result if kind(r["arm"]) == "CVaR"], key=lambda r: float(r["arm"].split("=")[1]))
    pt = lambda r: (100 * r["violation_rate"], 100 * r["success"] / r["flights"])  # noqa: E731
    if len(cvar) > 1:
        ax.plot(*zip(*map(pt, cvar), strict=True), color=COLORS["CVaR"], lw=0.6, zorder=2)
    for r in result:
        k = kind(r["arm"])
        x, y = pt(r)
        ax.plot(x, y, MARKERS[k], color=COLORS[k], ms=3.6, mew=0.8, zorder=3)
        text = "α=" + r["arm"].split("=")[1] if k == "CVaR" else ("no noise" if k == "No noise" else None)
        if text:
            ax.annotate(text, (x, y), xytext=(3, -1), textcoords="offset points", ha="left", va="top",
                        fontsize=5, color=INK2)
    ax.set_xlabel("Tube violations (% of steps, symlog)", labelpad=1)
    ax.set_ylabel("Success (%)", labelpad=1)
    ax.set_ylim(-5, 105)
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.6)
    ax.set_xlim(-0.25, 45)
    ax.set_xticks([0, 1, 10, 30], ["0", "1", "10", "30"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    order = [r for r in result if kind(r["arm"]) == "No noise"] + \
        [r for r in result if kind(r["arm"]) == "Worst case"] + cvar + [r for r in result if kind(r["arm"]) == "None"]
    xs = range(len(order))
    rates = [100 * r["collision_rate"] for r in order]
    ups = [100 * r["collision_rate_95_upper"] for r in order]
    cs = [COLORS[kind(r["arm"])] for r in order]
    bx.bar(xs, rates, width=0.7, color=cs, edgecolor=cs, lw=0.5)
    bx.errorbar(xs, rates, yerr=[[0] * len(order), [u - c for u, c in zip(ups, rates, strict=True)]], fmt="none",
                ecolor=INK2, elinewidth=0.5, capsize=1.2, capthick=0.5)
    short = {"No noise": "no\nnoise", "Worst case": "99.9\n%", "None": "none\n"}
    bx.set_xticks(list(xs), [short.get(kind(r["arm"]), "α=\n" + r["arm"].split("=")[-1].lstrip("0")) for r in order],
                  fontsize=4.8)
    bx.tick_params(axis="x", length=0, pad=1)
    bx.set_ylabel("Collisions (%)", labelpad=1)
    bx.grid(axis="y", color=GRID, lw=0.4)
    bx.set_axisbelow(True)
    for a_ in (ax, bx):
        for side in ("top", "right"):
            a_.spines[side].set_visible(False)
    names = {"Worst case": "worst case (99.9 %)", "CVaR": "CVaR", "None": "no mitig.", "No noise": "no noise"}
    present = [k for k in ("Worst case", "CVaR", "None", "No noise") if any(kind(r["arm"]) == k for r in result)]
    handles = [plt.Line2D([], [], marker=MARKERS[k], color=COLORS[k], ls="", ms=3.6, mew=0.8, label=names[k])
               for k in present]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=5.5,
               handletextpad=0.1, columnspacing=0.9, ncol=len(handles))
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0, 1, 0.87))
    fig.savefig(path, dpi=600)
    fig.savefig(path.with_suffix(".pdf"))
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("dirs", nargs="+")
    c.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("--arm", action="append", required=True, help="label=<deploy dir>")
    s.add_argument("--baseline", default=None, help="noise-free deploy dir")
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--level", action="append", default=[], help="key=legend text, e.g. lo=σ/2 (first: filled)")
    s.add_argument("--figure", choices=("levels", "dial"), default="levels",
                   help="levels: arms at two noise levels; dial: one level, arms None / Worst case / CVaR α=<a>")
    s.add_argument("--common", action="store_true", help="score only the routes every arm flew")
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    {"calibrate": calibrate, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
