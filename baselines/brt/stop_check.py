#!/usr/bin/env python3
"""Stopping rollouts on PixelHJ's PX4-cascade drone from the BRT slices' positions.

A check of the BRTs that depends on neither value: from every position on a 0.1 m grid outside
the failure set, the drone flies at v along +x (level, tracking exactly) and then stops, flown on
PixelHJ's numpy model of the AirStack drone (`utils/governed/flight/px4.py`, the gains of
`dynamics.px4`, fitted to AirStack flight logs). Two stops:

- instant: the velocity setpoint drops to 0 (velocity control, no position loop), as OCR's filter
  commands PX4 and as OFTDA's model assumes the drone can stop;
- brake: the governed reference brakes at accel_max = 6 m/s^2 along -x and PX4 tracks it
  (position, velocity and acceleration feed-forward), the braking policy of PixelHJ's floor.

A rollout collides when the body (PixelHJ's agent sphere, 0.1 m) touches the true room within
3 s. Positions are grouped by the BRT slices of `brt_compare.py` (ours, OFTDA with d = 0).

    python3 baselines/brt/stop_check.py --room 182 --speeds 1 2 3 --out baselines/results/summary_brt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import brt_compare as C  # noqa: E402

DURATION_S = 3.0
CHECK_EVERY = 2
"""Physics steps between collision checks (0.02 s: 6 cm at 3 m/s)."""
SPACING = 0.1
"""Grid spacing of the start positions (m)."""


def rollout(room, starts: np.ndarray, speed: float, policy: str, config) -> np.ndarray:
    """Fly every start and return its smallest clearance (surface distance - agent radius).

    Args:
        room: PixelHJ Room (true geometry).
        starts: [N, 3] start positions.
        speed: Initial speed along +x (m/s).
        policy: "instant" or "brake".
        config: PixelHJ experiment config.

    Returns:
        [N] smallest clearance over the rollout (m).
    """
    from utils.governed.flight.plant import Reference, hovering
    from utils.governed.flight.px4 import step_px4

    count = len(starts)
    state = hovering(starts, np.zeros(count))
    state.velocity[:, 0] = speed
    accel = np.zeros((count, 3))
    if policy == "brake":
        accel[:, 0] = -config.governed.accel_max
    reference = Reference(starts.copy(), state.velocity.copy(), accel)
    if policy == "instant":
        reference.velocity[:] = 0.0
    lee, px4 = config.plant.lee, config.dynamics.px4
    yaw_rate = np.zeros(count)
    clearance = room.clearance(state.position)
    for step in range(int(round(DURATION_S / lee.physics_dt))):
        if policy == "instant":
            reference.position = state.position.copy()
        state = step_px4(state, reference, yaw_rate, px4, lee)
        if policy == "brake":
            reference.advance(lee.physics_dt)
            stopped = reference.velocity[:, 0] <= 0.0
            reference.velocity[stopped, 0] = 0.0
            reference.accel[stopped, 0] = 0.0
        if (step + 1) % CHECK_EVERY == 0:
            clearance = np.minimum(clearance, room.clearance(state.position))
    return clearance


def main() -> None:
    """Roll out both stops per speed and score them per BRT group."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--room", type=int, default=182)
    parser.add_argument("--speeds", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--reference-root", type=Path, default=C.BASELINES / "results/ocr_v3d/reference")
    parser.add_argument("--brt-root", type=Path, default=C.BASELINES / "results/brt")
    parser.add_argument("--pixelhj", type=Path, default=Path.home() / "Development/PixelHJ")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.pixelhj))
    from utils.config import load_config
    from utils.experiment_config import ExperimentConfig
    from utils.governed.room import sample_room

    config = load_config(ExperimentConfig, str(args.pixelhj / "configs/latest.yaml"), [])
    room = sample_room(config.domain, config.room, args.room)
    reference = dict(np.load(args.reference_root / f"room{args.room}" / "reference.npz"))
    n = int(round(8.0 / SPACING)) + 1
    targets = [np.linspace(-4, 4, n), np.linspace(-4, 4, n), np.linspace(0, 8, n)]
    axes = [reference[f"axis_{k}"] for k in range(3)]
    free = C.trilinear(reference["l"], axes, targets) >= 0
    ours = C.ours_slices(reference, args.speeds, targets)
    oftda = C.oftda_slices(args.brt_root / f"oftda_room{args.room}", args.speeds, 0.0, targets)
    mesh = np.stack(np.meshgrid(*targets, indexing="ij"), -1)
    starts = mesh[free]
    results = {}
    for speed in args.speeds:
        ours_safe = ours[speed][free] >= 0
        oftda_safe = oftda[speed][free] >= 0
        groups = {
            "ours_safe": ours_safe,
            "oftda_safe_ours_unsafe": oftda_safe & ~ours_safe,
            "oftda_safe": oftda_safe,
        }
        results[speed] = {"starts": int(len(starts))}
        for policy in ("instant", "brake"):
            collided = rollout(room, starts, speed, policy, config) < 0
            for name, mask in groups.items():
                results[speed][f"{policy}_{name}"] = {
                    "positions": int(mask.sum()),
                    "collided": int((collided & mask).sum()),
                    "rate": float((collided & mask).sum() / max(mask.sum(), 1)),
                }
            print(speed, policy, {k: round(v["rate"], 4) for k, v in results[speed].items() if k.startswith(policy)}, flush=True)
    (args.out / "stop_check.json").write_text(json.dumps(results, indent=1))
    lines = [
        "| v (m/s) | stop | ours-safe positions that collide | OFTDA-safe positions that collide | OFTDA-safe but ours-unsafe positions that collide |",
        "|---|---|---|---|---|",
    ]
    for speed in args.speeds:
        for policy in ("instant", "brake"):
            cells = [results[speed][f"{policy}_{g}"] for g in ("ours_safe", "oftda_safe", "oftda_safe_ours_unsafe")]
            lines.append(f"| {speed:g} | {policy} | " + " | ".join(f"{100 * c['rate']:.1f}% ({c['collided']}/{c['positions']})" for c in cells) + " |")
    (args.out / "stop_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
