#!/usr/bin/env python3
"""OFTDA's (OCR's) reachability model solved in one PixelHJ room, for the BRT comparison.

OCR (Lin, Peng, Bansal, "One Filter to Deploy Them All", arXiv:2412.09989) labels its value
network with grid HJ solves of a Dubins car whose speed is a control
(`observation-conditioned-reachability/utils/hj_reachability_utils/dynamics.py: Dubins3D`,
`scripts/generate_value_network_data.py`: v in [0, 2] m/s, w in [-2, 2] rad/s, a disturbance ball
on the planar velocity and on the turn rate, 2 s horizon). Lifted to the room's 3D with a vertical
velocity control and a vertical disturbance:

    state   [x, y, z, th]
    x'  = v cos th + d_x      y' = v sin th + d_y      z' = v_z + d_z      th' = w + d_th
    control  v in [0, v_max], w in [-2, 2], v_z in [-v_max, v_max]    (maximises)
    disturbance  |(d_x, d_y)| <= d_xy, |d_z| <= d_xy, |d_th| <= d_th  (minimises)

The failure set is PixelHJ's l(p) < 0 on the same 41^3 position nodes (OCR has no tube), the
horizon PixelHJ's 4 s, the accuracy PixelHJ's ("high": WENO3, third-order RK). The speed is a
control, so the drone's current velocity is not part of the state: "solving at a velocity" can
only set v_max.

In PixelHJ's image (jax, hj_reachability), as your user:
    docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp \
        -e XLA_PYTHON_CLIENT_PREALLOCATE=false -v $PWD/baselines:/baselines \
        airlab-docker.andrew.cmu.edu/phj/pixelhj:latest python /baselines/brt/oftda_room.py \
        --reference /baselines/results/ocr_v3d/reference/room55/reference.npz \
        --out /baselines/results/brt/oftda_room55 --speeds 1 2 4 --disturbances 0 1
"""

import argparse
import json
import time
from pathlib import Path

import hj_reachability as hj
import jax
import jax.numpy as jnp
import numpy as np
from hj_reachability import dynamics, sets

TURN_MAX = 2.0
"""OCR's turn-rate bound (rad/s)."""
HORIZON_S = 4.0
HEADINGS = 60
"""Heading nodes, OCR's `state_grid_shape` [100, 100, 60]."""


class LiftedDubins(dynamics.ControlAndDisturbanceAffineDynamics):
    """OCR's Dubins3D with a vertical axis: state [x, y, z, th], control [v, w, v_z].

    Attributes:
        planar_disturbance: Ball of the horizontal velocity disturbance.
        vertical_disturbance: Interval of the vertical velocity disturbance.
        turn_disturbance: Interval of the turn-rate disturbance.
    """

    def __init__(self, speed_max: float, disturbance: float, turn_disturbance: float) -> None:
        """Build the model.

        Args:
            speed_max: v_max (m/s): forward speed in [0, v_max], vertical in [-v_max, v_max].
            disturbance: d_xy (m/s), the horizontal ball radius and the vertical bound.
            turn_disturbance: d_th (rad/s).
        """
        self.planar_disturbance = sets.Ball(jnp.zeros(2), disturbance)
        self.vertical_disturbance = sets.Box(jnp.array([-disturbance]), jnp.array([disturbance]))
        self.turn_disturbance = sets.Box(jnp.array([-turn_disturbance]), jnp.array([turn_disturbance]))
        control = sets.Box(jnp.array([0.0, -TURN_MAX, -speed_max]), jnp.array([speed_max, TURN_MAX, speed_max]))
        super().__init__("max", "min", control, None)

    def open_loop_dynamics(self, state: jnp.ndarray, time: float) -> jnp.ndarray:
        """No drift."""
        return jnp.zeros(4)

    def control_jacobian(self, state: jnp.ndarray, time: float) -> jnp.ndarray:
        """Columns v, w, v_z."""
        heading = state[3]
        return jnp.array(
            [
                [jnp.cos(heading), 0.0, 0.0],
                [jnp.sin(heading), 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        )

    def disturbance_jacobian(self, state: jnp.ndarray, time: float) -> jnp.ndarray:
        """Disturbance [d_x, d_y, d_z, d_th] enters each axis directly."""
        return jnp.eye(4)

    def optimal_control_and_disturbance(
        self, state: jnp.ndarray, time: float, grad_value: jnp.ndarray
    ) -> "tuple[jnp.ndarray, jnp.ndarray]":
        """Box control maximising, ball/box disturbance minimising, as upstream Dubins3D."""
        control_direction = grad_value @ self.control_jacobian(state, time)
        against = -grad_value
        disturbance = jnp.concatenate(
            [
                self.planar_disturbance.extreme_point(against[:2]),
                self.vertical_disturbance.extreme_point(against[2:3]),
                self.turn_disturbance.extreme_point(against[3:]),
            ]
        )
        return self.control_space.extreme_point(control_direction), disturbance

    def partial_max_magnitudes(
        self, state: jnp.ndarray, time: float, value: jnp.ndarray, grad_value_box: object
    ) -> jnp.ndarray:
        """Bounds of |dH/dgrad| per axis (overestimate, as upstream)."""
        disturbance = jnp.concatenate(
            [
                self.planar_disturbance.max_magnitudes,
                self.vertical_disturbance.max_magnitudes,
                self.turn_disturbance.max_magnitudes,
            ]
        )
        return jnp.abs(self.control_jacobian(state, time)) @ self.control_space.max_magnitudes + disturbance


def solve(
    terminal: np.ndarray, axes: "list[np.ndarray]", speed_max: float, disturbance: float, turn_disturbance: float
) -> "tuple[np.ndarray, np.ndarray, float]":
    """Solve the BRT of l < 0 over the horizon.

    Args:
        terminal: [nx, ny, nz] l on the position nodes.
        axes: The position axes.
        speed_max: v_max.
        disturbance: d_xy.
        turn_disturbance: d_th.

    Returns:
        ([nx, ny, nz, nth] value, [nth] heading nodes, wall seconds including compilation).
    """
    begin = time.perf_counter()
    domain = sets.Box(
        np.array([a[0] for a in axes] + [-np.pi]), np.array([a[-1] for a in axes] + [np.pi])
    )
    shape = (*(len(a) for a in axes), HEADINGS)
    grid = hj.Grid.from_lattice_parameters_and_boundary_conditions(domain, shape, periodic_dims=3)
    initial = jnp.broadcast_to(jnp.asarray(terminal, jnp.float32)[..., None], shape)
    settings = hj.SolverSettings.with_accuracy("high", hamiltonian_postprocessor=hj.solver.backwards_reachable_tube)
    model = LiftedDubins(speed_max, disturbance, turn_disturbance)
    value = hj.step(settings, model, grid, 0.0, initial, -HORIZON_S, progress_bar=False)
    value = np.asarray(jax.block_until_ready(value))
    return value, np.asarray(grid.coordinate_vectors[3]), time.perf_counter() - begin


def main() -> None:
    """Solve every (v_max, d_xy) pair and write the grids and their wall times."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speeds", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    parser.add_argument("--disturbances", type=float, nargs="+", default=[0.0, 1.0])
    parser.add_argument("--turn-disturbance", type=float, default=0.0)
    args = parser.parse_args()
    data = np.load(args.reference)
    terminal = data["l"].astype(np.float32)
    axes = [np.asarray(data[f"axis_{k}"], np.float64) for k in range(3)]
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for disturbance in args.disturbances:
        for speed in args.speeds:
            value, headings, wall = solve(terminal, axes, speed, disturbance, args.turn_disturbance)
            name = f"v{speed:g}_d{disturbance:g}"
            np.savez_compressed(
                args.out / f"{name}.npz", value=value.astype(np.float32), headings=headings,
                axis_0=axes[0], axis_1=axes[1], axis_2=axes[2],
            )
            record = {
                "name": name, "speed_max": speed, "disturbance": disturbance,
                "turn_disturbance": args.turn_disturbance, "solve_s": wall,
                "device": str(jax.devices()[0]), "unsafe_share": float((value < 0).mean()),
            }
            records.append(record)
            print(json.dumps(record), flush=True)
    (args.out / "solves.json").write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
