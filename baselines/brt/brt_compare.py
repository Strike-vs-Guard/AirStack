#!/usr/bin/env python3
"""BRTs of PixelHJ's governed reference vs OFTDA vs DeepReach in one room, at three speeds.

Every method is read on the same 0.05 m grid of positions over the room, with the drone moving at
speed v along +x:

- PixelHJ (ours): the room's reference solve (`reference.npz`, 41^3 x 11^3 x 3) at u = (v, 0, 0)
  and zeta = b = 0.03 m (the tube at steady flight), multilinear as the filter reads it.
- OFTDA: `oftda_room.py`'s solves, heading th = 0 (facing +x), v_max = v; once with no
  disturbance and once with d_xy = 1 m/s.
- DeepReach: `deepreach_room.py`'s network at t = 4 s, the same state as ours.

A position is in the BRT where the value is below 0. Volumes are within the room
([-4, 4]^2 x [0, 8], 512 m^3). The failure set (l < 0: within agent radius + node-gap margin of
a surface) is reported alongside, and "growth" is the BRT outside it.

    python3 baselines/brt/brt_compare.py --room 182 --speeds 1 2 3 --out baselines/results/summary_brt
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

HERE = Path(__file__).resolve().parent
BASELINES = HERE.parent
sys.path.insert(0, str(HERE))
import deepreach_room as DR  # noqa: E402

RES = 0.05
"""Evaluation grid spacing (m)."""
ZETA = 0.03
"""Tube size at which ours and DeepReach are sliced (m): b, the tube at zero acceleration."""
ROOM_VOLUME = 8.0 * 8.0 * 8.0
METHODS = ("ours", "oftda_d0", "oftda_d1", "deepreach")
LABELS = {
    "ours": "Ours (governed reference, grid)",
    "oftda_d0": "OFTDA (d = 0)",
    "oftda_d1": "OFTDA (d = 1 m/s)",
    "deepreach": "DeepReach (ours' 7D problem)",
}
SHORT = {"ours": "Ours", "oftda_d0": "OFTDA d=0", "oftda_d1": "OFTDA d=1", "deepreach": "DeepReach"}


def eval_axes() -> "list[np.ndarray]":
    """Node coordinates of the evaluation grid: x, y in [-4, 4], z in [0, 8]."""
    n = int(round(8.0 / RES)) + 1
    return [np.linspace(-4, 4, n), np.linspace(-4, 4, n), np.linspace(0, 8, n)]


def trilinear(values: np.ndarray, axes: "list[np.ndarray]", targets: "list[np.ndarray]") -> np.ndarray:
    """Read a 3D node grid at the evaluation grid's nodes by trilinear interpolation.

    Args:
        values: [nx, ny, nz] node values.
        axes: Their evenly spaced node coordinates.
        targets: Evaluation axes.

    Returns:
        [mx, my, mz] values.
    """
    index = [(t - a[0]) / (a[1] - a[0]) for t, a in zip(targets, axes, strict=True)]
    mesh = np.meshgrid(*index, indexing="ij")
    return map_coordinates(values.astype(np.float32), mesh, order=1, mode="nearest")


def ours_slices(reference: dict, speeds: "list[float]", targets: "list[np.ndarray]") -> dict:
    """Ours at u = (v, 0, 0), zeta = ZETA, per speed.

    Args:
        reference: The loaded reference.npz.
        speeds: Speeds v (m/s), nodes of the velocity axis.
        targets: Evaluation axes.

    Returns:
        {v: [mx, my, mz] value}.
    """
    axes = [reference[f"axis_{k}"] for k in range(7)]
    rest = int(np.argmin(np.abs(axes[4])))
    weight = (ZETA - axes[6][0]) / (axes[6][1] - axes[6][0])
    out = {}
    for speed in speeds:
        node = int(np.argmin(np.abs(axes[3] - speed)))
        if abs(axes[3][node] - speed) > 1e-4:
            raise ValueError(f"speed {speed} is not a velocity node of the reference")
        block = reference["value"][:, :, :, node, rest, rest, :2].astype(np.float32)
        grid = (1 - weight) * block[..., 0] + weight * block[..., 1]
        out[speed] = trilinear(grid, axes[:3], targets)
    return out


def oftda_slices(folder: Path, speeds: "list[float]", disturbance: float, targets: "list[np.ndarray]") -> dict:
    """OFTDA at heading 0 with v_max = v.

    Args:
        folder: oftda_room.py output.
        speeds: Speeds v.
        disturbance: d_xy of the solve.
        targets: Evaluation axes.

    Returns:
        {v: [mx, my, mz] value}.
    """
    out = {}
    for speed in speeds:
        data = np.load(folder / f"v{speed:g}_d{disturbance:g}.npz")
        heading = int(np.argmin(np.abs(data["headings"])))
        axes = [data[f"axis_{k}"] for k in range(3)]
        out[speed] = trilinear(data["value"][..., heading], axes, targets)
    return out


def load_deepreach(checkpoint: Path, reference: Path, device: str) -> "tuple[torch.nn.Module, DR.GovernedRoom7D]":
    """The trained network and its system.

    Args:
        checkpoint: model_final.pth (a state dict) or model_epoch_*.pth ({'model': ...}).
        reference: The reference whose l the system reads.
        device: Torch device.

    Returns:
        (model in eval mode, system).
    """
    system = DR.GovernedRoom7D(DR.load_clearance(reference))
    system.deepreach_model = "exact"
    model = DR.modules.SingleBVPNet(
        in_features=8, out_features=1, type="sine", mode="mlp", final_layer_factor=1.0,
        hidden_features=512, num_hidden_layers=3,
    )
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device).eval(), system


def deepreach_value(model: torch.nn.Module, system: DR.GovernedRoom7D, states: np.ndarray, device: str) -> np.ndarray:
    """DeepReach's value at t = horizon.

    Args:
        model: The network.
        system: Its system (value scaling, boundary function).
        states: [N, 7] states.
        device: Torch device.

    Returns:
        [N] values.
    """
    out = np.empty(len(states), np.float32)
    for start in range(0, len(states), 400000):
        chunk = torch.as_tensor(states[start : start + 400000], dtype=torch.float32, device=device)
        coords = torch.cat((torch.full((len(chunk), 1), DR.HORIZON_S, device=device), chunk), dim=-1)
        inputs = system.coord_to_input(coords)
        with torch.no_grad():
            output = model({"coords": inputs})["model_out"].squeeze(-1)
            out[start : start + len(chunk)] = system.io_to_value(inputs, output).cpu().numpy()
    return out


def deepreach_slices(model, system, speeds: "list[float]", targets: "list[np.ndarray]", device: str) -> dict:
    """DeepReach at u = (v, 0, 0), zeta = ZETA.

    Returns:
        {v: [mx, my, mz] value}.
    """
    mesh = np.stack(np.meshgrid(*targets, indexing="ij"), -1).reshape(-1, 3)
    out = {}
    for speed in speeds:
        states = np.concatenate(
            [mesh, np.tile([speed, 0.0, 0.0, ZETA], (len(mesh), 1))], axis=1
        ).astype(np.float32)
        out[speed] = deepreach_value(model, system, states, device).reshape([len(t) for t in targets])
    return out


def volume(mask: np.ndarray) -> float:
    """Volume of a mask on the evaluation grid (m^3): its share of the nodes times the room."""
    return float(mask.mean() * ROOM_VOLUME)


def slice_metrics(values: dict, failure: np.ndarray) -> dict:
    """Volumes and agreement with ours per method and speed.

    Args:
        values: {method: {v: value}}.
        failure: Failure set mask (l < 0) on the evaluation grid.

    Returns:
        {method: {v: metrics}}.
    """
    metrics = {}
    for method, per_speed in values.items():
        metrics[method] = {}
        for speed, value in per_speed.items():
            unsafe = value < 0
            truth = values["ours"][speed] < 0
            union = np.logical_or(unsafe, truth)
            metrics[method][speed] = {
                "brt_m3": volume(unsafe),
                "brt_share": float(unsafe.mean()),
                "growth_m3": volume(unsafe & ~failure),
                "iou_vs_ours": float((unsafe & truth).sum() / max(union.sum(), 1)),
                "missed_m3": volume(truth & ~unsafe),
                "missed_share_of_ours": float((truth & ~unsafe).sum() / max(truth.sum(), 1)),
                "extra_m3": volume(unsafe & ~truth),
            }
    return metrics


def reference_interpolator(reference: dict):
    """7D multilinear interpolant of the reference value, for random states.

    Returns:
        A function [N, 7] -> [N].
    """
    from scipy.interpolate import RegularGridInterpolator

    axes = tuple(reference[f"axis_{k}"].astype(np.float64) for k in range(7))
    grid = RegularGridInterpolator(axes, reference["value"].astype(np.float32), method="linear")
    return grid


def random_states(count: int, seed: int) -> np.ndarray:
    """States drawn uniformly in the room, speeds uniform in the 5 m/s ball, zeta in [0, 2.2].

    Args:
        count: Number of states.
        seed: Random seed.

    Returns:
        [count, 7] states.
    """
    rng = np.random.default_rng(seed)
    position = rng.uniform([-4, -4, 0], [4, 4, 8], (count, 3))
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    speed = DR.SPEED_MAX * rng.uniform(size=(count, 1)) ** (1 / 3)
    tube = rng.uniform(0, DR.TUBE_MAX, (count, 1))
    return np.concatenate([position, direction * speed, tube], axis=1).astype(np.float32)


def full_state_metrics(model, system, interpolator, device: str, count: int = 1000000) -> dict:
    """DeepReach against ours over the whole 7D state space (random states, |u| <= 5).

    Returns:
        Sign agreement, false-safe and false-unsafe rates, RMSE overall and near the boundary.
    """
    states = random_states(count, 0)
    truth = interpolator(states.astype(np.float64)).astype(np.float32)
    learned = deepreach_value(model, system, states, device)
    unsafe, said_unsafe = truth < 0, learned < 0
    near = np.abs(truth) < 0.1
    return {
        "states": count,
        "unsafe_share_ours": float(unsafe.mean()),
        "unsafe_share_deepreach": float(said_unsafe.mean()),
        "sign_agreement": float((unsafe == said_unsafe).mean()),
        "false_safe_share_of_unsafe": float((unsafe & ~said_unsafe).sum() / max(unsafe.sum(), 1)),
        "false_unsafe_share_of_safe": float((~unsafe & said_unsafe).sum() / max((~unsafe).sum(), 1)),
        "rmse": float(np.sqrt(np.mean((learned - truth) ** 2))),
        "rmse_near_boundary": float(np.sqrt(np.mean((learned[near] - truth[near]) ** 2))),
    }


def checkpoint_curve(folder: Path, reference: Path, ours: dict, speeds, targets, device: str) -> list:
    """BRT IoU with ours vs DeepReach's training wall time, one point per saved checkpoint.

    Args:
        folder: deepreach_room.py output.
        reference: The reference (for the system's l).
        ours: Ours' slices {v: value}.
        speeds: Speeds v.
        targets: Evaluation axes (subsampled for speed by the caller).
        device: Torch device.

    Returns:
        [{epoch, wall_s, iou: {v: iou}}].
    """
    record = json.loads((folder / "record.json").read_text())
    start = record["start_unix"]
    curve = []
    for path in sorted((folder / "training" / "checkpoints").glob("model_epoch_*.pth")):
        epoch = int(path.stem.split("_")[-1])
        model, system = load_deepreach(path, reference, device)
        slices = deepreach_slices(model, system, speeds, targets, device)
        iou = {}
        for speed in speeds:
            a, b = slices[speed] < 0, ours[speed] < 0
            iou[speed] = float((a & b).sum() / max((a | b).sum(), 1))
        curve.append({"epoch": epoch, "wall_s": path.stat().st_mtime - start, "iou": iou})
    return curve


def obstacle_distance(room_seed: int, points: np.ndarray, pixelhj: Path) -> np.ndarray:
    """Signed distance to the room's obstacles only (no walls, floor or ceiling).

    Args:
        room_seed: Room seed.
        points: [N, 3] positions.
        pixelhj: PixelHJ checkout.

    Returns:
        [N] distances (m).
    """
    sys.path.insert(0, str(pixelhj))
    from utils.config import load_config
    from utils.experiment_config import ExperimentConfig
    from utils.governed.room import beam_distance, pillar_distance, sample_room

    config = load_config(ExperimentConfig, str(pixelhj / "configs/latest.yaml"), [])
    room = sample_room(config.domain, config.room, room_seed)
    distance = np.full(len(points), np.inf)
    for pillar in room.pillars:
        distance = np.minimum(distance, pillar_distance(points, pillar))
    for beam in room.beams:
        distance = np.minimum(distance, beam_distance(points, beam))
    for x, y, z, radius in room.spheres:
        distance = np.minimum(distance, np.linalg.norm(points - [x, y, z], axis=1) - radius)
    return distance


def plot_slices(values: dict, obstacles: np.ndarray, failure: np.ndarray, targets, speeds, height: float, out: Path) -> None:
    """x-y cuts at one height: rows methods, columns speeds; BRT red, obstacles black, ours'
    BRT boundary dashed on the other rows.

    Args:
        values: {method: {v: value}}.
        obstacles: Obstacle distance on the evaluation grid.
        failure: Failure set mask.
        targets: Evaluation axes.
        speeds: Speeds v.
        height: Cut height z (m).
        out: PNG path.
    """
    k = int(np.argmin(np.abs(targets[2] - height)))
    methods = [m for m in METHODS if m in values]
    fig, grid = plt.subplots(len(methods), len(speeds), figsize=(3.2 * len(speeds), 3.2 * len(methods)), squeeze=False)
    extent = [targets[0][0], targets[0][-1], targets[1][0], targets[1][-1]]
    for row, method in enumerate(methods):
        for col, speed in enumerate(speeds):
            ax = grid[row][col]
            unsafe = (values[method][speed][:, :, k] < 0).T
            ax.imshow(unsafe, origin="lower", extent=extent, cmap=ListedColormap(["#f4f4f0", "#e0524a"]), vmin=0, vmax=1, interpolation="nearest")
            ax.contour(targets[0], targets[1], obstacles[:, :, k].T, levels=[0], colors="k", linewidths=0.8)
            ax.contourf(targets[0], targets[1], obstacles[:, :, k].T, levels=[-10, 0], colors=["#333333"])
            ax.contour(targets[0], targets[1], failure[:, :, k].T.astype(float), levels=[0.5], colors="#555555", linewidths=0.5, linestyles=":")
            if method != "ours":
                ax.contour(targets[0], targets[1], (values["ours"][speed][:, :, k] < 0).T.astype(float), levels=[0.5], colors="#1f5fbf", linewidths=1.0, linestyles="--")
            share = (values[method][speed] < 0).mean()
            ax.set_title(f"{SHORT[method]}, v = {speed:g} m/s\nBRT {100 * share:.0f}% of room", fontsize=9)
            ax.annotate("", xy=(-2.6, -3.5), xytext=(-3.6, -3.5), arrowprops={"arrowstyle": "->", "color": "#1f5fbf", "lw": 1.5})
            ax.set_xticks([-4, 0, 4])
            ax.set_yticks([-4, 0, 4])
            ax.tick_params(labelsize=7)
    fig.suptitle(
        f"BRT (red) at z = {targets[2][k]:.2f} m, moving +x (arrow). Black: obstacles; dotted: failure set; "
        "dashed blue: ours' BRT boundary", fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


VIEWS = {
    "iso": ((-11.0, -13.0, 13.0), (0.0, 0.0, 3.5), (0, 0, 1), (-4.1, 0.0, -4.1, 0.0, 4.0, 8.1)),
    "top": ((0.0, 0.0, 22.0), (0.0, 0.0, 4.0), (0, 1, 0), (-4.1, 4.1, -4.1, 4.1, 4.0, 8.1)),
    "front": ((-17.0, -3.0, 6.0), (0.0, 0.0, 3.5), (0, 0, 1), (-4.1, 0.0, -4.1, 4.1, -0.1, 8.1)),
    "side": ((-3.0, -17.0, 6.0), (0.0, 0.0, 3.5), (0, 0, 1), (-4.1, 4.1, -4.1, 0.0, -0.1, 8.1)),
}
"""Camera (position, focal point, up) of each rendered view and the box cut away facing it
(xmin, xmax, ymin, ymax, zmin, zmax); x is the direction of travel."""


def render_views(values: dict, obstacles: np.ndarray, targets, speeds, out: Path) -> None:
    """3D renders of each method's safe set (green, the BRT's complement) with the obstacles (grey),
    from four views, each with the part of the room facing the camera cut away; inside the cut the
    value counts as unsafe, so the safe set closes with flat faces there (its cross-section). One
    PNG per view with rows methods and columns speeds.

    Args:
        values: {method: {v: value}}.
        obstacles: Obstacle distance on the evaluation grid.
        targets: Evaluation axes.
        speeds: Speeds v.
        out: Folder for render_<view>.png.
    """
    import pyvista as pv

    pv.OFF_SCREEN = True
    grid = pv.ImageData(dimensions=[len(t) for t in targets], spacing=(RES, RES, RES), origin=(targets[0][0], targets[1][0], targets[2][0]))
    mesh = np.meshgrid(*targets, indexing="ij")
    methods = [m for m in METHODS if m in values]
    for view, (position, focal, up, cut) in VIEWS.items():
        inside = np.ones(mesh[0].shape, bool)
        for k in range(3):
            inside &= (mesh[k] > cut[2 * k]) & (mesh[k] < cut[2 * k + 1])
        grid.point_data["obstacle"] = np.where(inside, 1.0, obstacles).ravel(order="F")
        obstacle_mesh = grid.contour([0.0], scalars="obstacle")
        plotter = pv.Plotter(shape=(len(methods), len(speeds)), off_screen=True, window_size=(420 * len(speeds), 400 * len(methods)), border=False)
        for row, method in enumerate(methods):
            for col, speed in enumerate(speeds):
                plotter.subplot(row, col)
                grid.point_data["value"] = np.where(inside, -1.0, values[method][speed]).ravel(order="F")
                safe = grid.contour([0.0], scalars="value")
                plotter.add_mesh(obstacle_mesh, color="#7d7d7d", smooth_shading=True)
                if safe.n_points:
                    plotter.add_mesh(safe, color="#2ca25f", smooth_shading=True, specular=0.2)
                plotter.add_mesh(pv.Box(bounds=(-4, 4, -4, 4, 0, 8)), style="wireframe", color="black", line_width=1)
                plotter.add_mesh(pv.Arrow(start=(-4.0, -4.8, 0.0), direction=(1, 0, 0), scale=2.0), color="#1f5fbf")
                share = 100 * (values[method][speed] >= 0).mean()
                plotter.add_text(f"{SHORT[method]}  v={speed:g} m/s (+x)  safe {share:.0f}%", font_size=9, position="upper_left")
                plotter.camera_position = [position, focal, up]
        plotter.screenshot(str(out / f"render_{view}.png"))
        plotter.close()


def write_table(metrics: dict, times: dict, full: "dict | None", speeds, failure_m3: float, out: Path) -> None:
    """Markdown table of the metrics.

    Args:
        metrics: slice_metrics output.
        times: {method: solve/training seconds description}.
        full: full_state_metrics output, or None.
        speeds: Speeds v.
        failure_m3: Failure set volume.
        out: Markdown path.
    """
    lines = [
        f"Room volume {ROOM_VOLUME:.0f} m^3; failure set (l < 0) {failure_m3:.1f} m^3 "
        f"({100 * failure_m3 / ROOM_VOLUME:.0f}%). Slices: moving +x at v, zeta = {ZETA} m.",
        "",
        "| Method | v (m/s) | BRT (m^3) | BRT share | growth beyond failure set (m^3) | IoU with ours | ours' BRT it misses (m^3) | share of ours' BRT missed | unsafe beyond ours (m^3) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for method in [m for m in METHODS if m in metrics]:
        for speed in speeds:
            m = metrics[method][speed]
            lines.append(
                f"| {SHORT[method]} | {speed:g} | {m['brt_m3']:.1f} | {100 * m['brt_share']:.1f}% | {m['growth_m3']:.1f} | "
                f"{m['iou_vs_ours']:.3f} | {m['missed_m3']:.1f} | {100 * m['missed_share_of_ours']:.1f}% | {m['extra_m3']:.1f} |"
            )
    lines += ["", "| Method | compute |", "|---|---|"]
    lines += [f"| {SHORT[k]} | {v} |" for k, v in times.items()]
    if full:
        lines += ["", "DeepReach vs ours over the full 7D state space (1M random states, |u| <= 5 m/s, zeta in [0, 2.2]):", ""]
        lines += [f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in full.items()]
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    """Evaluate, score, plot and render."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", type=int, default=182)
    parser.add_argument("--speeds", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--reference-root", type=Path, default=BASELINES / "results/ocr_v3d/reference")
    parser.add_argument("--brt-root", type=Path, default=BASELINES / "results/brt")
    parser.add_argument("--deepreach-checkpoint", type=Path, default=None, help="default: <brt-root>/deepreach_room<room>/training/checkpoints/model_final.pth if present")
    parser.add_argument("--pixelhj", type=Path, default=Path.home() / "Development/PixelHJ")
    parser.add_argument("--heights", type=float, nargs="+", default=[2.0, 4.0])
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference_path = args.reference_root / f"room{args.room}" / "reference.npz"
    reference = dict(np.load(reference_path))
    targets = eval_axes()
    position_axes = [reference[f"axis_{k}"] for k in range(3)]
    failure = trilinear(reference["l"], position_axes, targets) < 0
    mesh = np.stack(np.meshgrid(*targets, indexing="ij"), -1).reshape(-1, 3)
    obstacles = obstacle_distance(args.room, mesh, args.pixelhj).reshape([len(t) for t in targets])

    values = {"ours": ours_slices(reference, args.speeds, targets)}
    oftda = args.brt_root / f"oftda_room{args.room}"
    values["oftda_d0"] = oftda_slices(oftda, args.speeds, 0.0, targets)
    values["oftda_d1"] = oftda_slices(oftda, args.speeds, 1.0, targets)
    solves = {r["name"]: r for r in json.loads((oftda / "solves.json").read_text())}
    record = json.loads((args.reference_root / f"room{args.room}" / "reference.json").read_text())
    times = {
        "ours": f"{record['solve_s']:.0f} s grid solve (41^3 x 11^3 x 3 = 275M nodes, 4 s horizon) + {record['floor_s']:.1f} s braking floor, one solve gives every velocity (OSMO cluster GPU)",
        "oftda_d0": "per v_max: " + ", ".join(f"{solves[f'v{s:g}_d0']['solve_s']:.1f} s" for s in args.speeds) + " (41^3 x 60 = 4.1M nodes, RTX 5090); one solve per v_max",
        "oftda_d1": "per v_max: " + ", ".join(f"{solves[f'v{s:g}_d1']['solve_s']:.1f} s" for s in args.speeds) + " (same grid)",
    }
    full = None
    folder = args.brt_root / f"deepreach_room{args.room}"
    checkpoint = args.deepreach_checkpoint or folder / "training" / "checkpoints" / "model_final.pth"
    if checkpoint.exists():
        model, system = load_deepreach(checkpoint, reference_path, args.device)
        values["deepreach"] = deepreach_slices(model, system, args.speeds, targets, args.device)
        begin = time.perf_counter()
        full = full_state_metrics(model, system, reference_interpolator(reference), args.device)
        full["eval_s"] = time.perf_counter() - begin
        dr_record = json.loads((folder / "record.json").read_text())
        train_s = dr_record.get("train_s")
        times["deepreach"] = (
            f"{train_s / 3600:.2f} h training ({dr_record['args']['epochs']} epochs x {dr_record['args']['numpoints']} points, RTX 5090), one network gives every velocity"
            if train_s else "training not finished"
        )
        coarse = [t[::4] for t in targets]
        curve = checkpoint_curve(folder, reference_path, {s: v[::4, ::4, ::4] for s, v in values["ours"].items()}, args.speeds, coarse, args.device)
        (args.out / "deepreach_curve.json").write_text(json.dumps(curve, indent=1))
        plot_curve(curve, args.speeds, args.out / "deepreach_convergence.png")

    metrics = slice_metrics(values, failure)
    (args.out / "metrics.json").write_text(json.dumps({"slices": metrics, "full_state_deepreach": full, "compute": times, "failure_m3": volume(failure)}, indent=1))
    write_table(metrics, times, full, args.speeds, volume(failure), args.out / "table.md")
    for height in args.heights:
        plot_slices(values, obstacles, failure, targets, args.speeds, height, args.out / f"slices_z{height:g}.png")
    plot_volumes(metrics, volume(failure), args.speeds, args.out / "volumes.png")
    if not args.no_render:
        render_views(values, obstacles, targets, args.speeds, args.out)
    print((args.out / "table.md").read_text())


def plot_curve(curve: list, speeds, out: Path) -> None:
    """DeepReach's BRT IoU with ours against training time.

    Args:
        curve: checkpoint_curve output.
        speeds: Speeds v.
        out: PNG path.
    """
    if not curve:
        return
    fig, ax = plt.subplots(figsize=(5, 3.2))
    hours = [c["wall_s"] / 3600 for c in curve]
    for speed in speeds:
        ax.plot(hours, [c["iou"][speed] for c in curve], marker="o", ms=3, label=f"v = {speed:g} m/s")
    ax.set_xlabel("DeepReach training time (h)")
    ax.set_ylabel("BRT IoU with ours")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_volumes(metrics: dict, failure_m3: float, speeds, out: Path) -> None:
    """BRT volume against speed per method, with the failure set's volume.

    Args:
        metrics: slice_metrics output.
        failure_m3: Failure set volume.
        speeds: Speeds v.
        out: PNG path.
    """
    fig, ax = plt.subplots(figsize=(5, 3.4))
    styles = {"ours": ("#1f5fbf", "o"), "oftda_d0": ("#e0524a", "s"), "oftda_d1": ("#f0a030", "^"), "deepreach": ("#7a4fb0", "D")}
    for method in [m for m in METHODS if m in metrics]:
        color, marker = styles[method]
        ax.plot(speeds, [metrics[method][s]["brt_m3"] for s in speeds], color=color, marker=marker, label=SHORT[method])
    ax.axhline(failure_m3, color="k", ls=":", lw=1, label="failure set")
    ax.axhline(ROOM_VOLUME, color="#999999", ls="-", lw=0.8, label="whole room")
    ax.set_xlabel("speed v along +x (m/s)")
    ax.set_ylabel("BRT volume (m$^3$)")
    ax.set_xticks(speeds)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
