#!/usr/bin/env python3
"""DeepReach on PixelHJ's governed-reference problem in one room (BRT comparison baseline).

The value is learned over the same 7D state, dynamics, failure set and horizon as PixelHJ's grid
solve (`utils/governed/dynamics.py`), so the comparison isolates the solver:

    state  x = [p (3), u (3), zeta]          p in [-4, 4]^2 x [0, 8] m, u in [-5, 5]^3 m/s,
                                             zeta in [0, 2.2] m
    x'     = [u, a, -mu zeta + c mu |a| + mu b],   |a| <= 6 m/s^2, the control maximises
    l(x)   = min(l_room(p) - zeta, 10 (5 - |u|))   l_room: the reference's `l` on its 41^3 nodes,
                                                   read by trilinear interpolation, as the grid
                                                   solve's multilinear interpolant reads it
    horizon 4 s, BRT (minWith target)

Hamiltonian (avoid, control maximises): with g = dV/du and s = dV/dzeta,
    H = dV/dp . u + a_max max(0, |g| + c mu s) + s (-mu zeta + mu b),
the maximum of `g . a + c mu s |a|` over the ball (PixelHJ's `optimal_control_and_disturbance`).

DeepReach is the upstream `public_release` code (submodule `deepreach/`), run as its
`run_experiment.py` runs it, with its defaults (sine 3 x 512, lr 2e-5, 65000 points, exact
boundary condition) except the training length.

    python3 baselines/brt/deepreach_room.py --reference REF/room55/reference.npz --out OUT
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "deepreach" / "deepreach"))
from dynamics.dynamics import Dynamics  # noqa: E402
from experiments import experiments  # noqa: E402
from utils import dataio, losses, modules  # noqa: E402

MU = 0.606
"""Kernel tube decay mu (1/s), PixelHJ `plant.tube.kernel.decay`."""
GROWTH = 0.725 * 0.606
"""Tube growth c mu per m/s^2 of reference acceleration."""
OFFSET = 0.606 * 0.03
"""Tube source mu b (m/s): zeta settles at b = 0.03 m at zero acceleration."""
ACCEL_MAX = 6.0
SPEED_MAX = 5.0
SPEED_SLOPE = 10.0
TUBE_MAX = 2.2
HORIZON_S = 4.0


class TrilinearGrid:
    """A scalar on a regular 3D node grid read by trilinear interpolation, differentiable to any
    order in the query point (torch's grid_sample has no double backward, which DeepReach's exact
    boundary condition needs). Points outside the grid read the nearest face.

    Attributes:
        values: [nx, ny, nz] node values.
        origin: [3] first node.
        spacing: [3] node spacing.
    """

    def __init__(self, values: np.ndarray, axes: "list[np.ndarray]") -> None:
        """Store the grid.

        Args:
            values: [nx, ny, nz] node values.
            axes: Node coordinates of each axis (evenly spaced).
        """
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.origin = torch.tensor([float(a[0]) for a in axes])
        self.spacing = torch.tensor([float(a[1] - a[0]) for a in axes])

    def __call__(self, points: torch.Tensor) -> torch.Tensor:
        """Interpolate at points.

        Args:
            points: [..., 3] query points.

        Returns:
            [...] values.
        """
        values = self.values.to(points.device)
        shape = torch.tensor(values.shape, device=points.device)
        index = (points - self.origin.to(points.device)) / self.spacing.to(points.device)
        index = torch.minimum(torch.clamp(index, min=0.0), (shape - 1).float() - 1e-4)
        low = torch.floor(index.detach()).long()
        frac = index - low
        result = torch.zeros(points.shape[:-1], device=points.device)
        for corner in range(8):
            bits = [(corner >> k) & 1 for k in range(3)]
            weight = torch.ones_like(result)
            for k, bit in enumerate(bits):
                weight = weight * (frac[..., k] if bit else 1.0 - frac[..., k])
            node = values[low[..., 0] + bits[0], low[..., 1] + bits[1], low[..., 2] + bits[2]]
            result = result + weight * node
        return result


class GovernedRoom7D(Dynamics):
    """PixelHJ's governed reference in one room as a DeepReach system (avoid, control maximises).

    Attributes:
        clearance: The room's l on the position nodes, interpolated.
    """

    def __init__(self, clearance: TrilinearGrid) -> None:
        """Build the system.

        Args:
            clearance: The room's l on the position nodes.
        """
        self.clearance = clearance
        super().__init__(
            loss_type="brt_hjivi",
            set_mode="avoid",
            state_dim=7,
            input_dim=8,
            control_dim=3,
            disturbance_dim=0,
            state_mean=[0.0, 0.0, 4.0, 0.0, 0.0, 0.0, TUBE_MAX / 2],
            state_var=[4.0, 4.0, 4.0, SPEED_MAX, SPEED_MAX, SPEED_MAX, TUBE_MAX / 2],
            value_mean=0.0,
            value_var=1.0,
            value_normto=0.02,
            deepreach_model="exact",
        )

    def state_test_range(self) -> list:
        """Real ranges of the state axes."""
        return [[-4, 4], [-4, 4], [0, 8], [-5, 5], [-5, 5], [-5, 5], [0, TUBE_MAX]]

    def equivalent_wrapped_state(self, state: torch.Tensor) -> torch.Tensor:
        """No periodic axes."""
        return torch.clone(state)

    def dsdt(self, state: torch.Tensor, control: torch.Tensor, disturbance: torch.Tensor) -> torch.Tensor:
        """[u, a, -mu zeta + c mu |a| + mu b]."""
        del disturbance
        tube = -MU * state[..., 6] + GROWTH * torch.norm(control, dim=-1) + OFFSET
        return torch.cat((state[..., 3:6], control, tube[..., None]), dim=-1)

    def boundary_fn(self, state: torch.Tensor) -> torch.Tensor:
        """Failure margin min(l(p) - zeta, slope (speed_max - |u|))."""
        margin = self.clearance(state[..., :3]) - state[..., 6]
        speed = SPEED_SLOPE * (SPEED_MAX - torch.norm(state[..., 3:6], dim=-1))
        return torch.minimum(margin, speed)

    def sample_target_state(self, num_samples: int) -> torch.Tensor:
        """Not used (num_target_samples 0)."""
        raise NotImplementedError

    def cost_fn(self, state_traj: torch.Tensor) -> torch.Tensor:
        """Smallest failure margin along a trajectory."""
        return torch.min(self.boundary_fn(state_traj), dim=-1).values

    def hamiltonian(self, state: torch.Tensor, dvds: torch.Tensor) -> torch.Tensor:
        """max over |a| <= a_max of dV/dx . x'."""
        slope, tube_slope = dvds[..., 3:6], dvds[..., 6]
        drift = (dvds[..., :3] * state[..., 3:6]).sum(-1) + tube_slope * (-MU * state[..., 6] + OFFSET)
        gain = torch.norm(slope, dim=-1) + GROWTH * tube_slope
        return drift + ACCEL_MAX * torch.clamp(gain, min=0.0)

    def optimal_control(self, state: torch.Tensor, dvds: torch.Tensor) -> torch.Tensor:
        """a_max g / |g| when |g| + c mu s > 0, else 0."""
        slope = dvds[..., 3:6]
        length = torch.norm(slope, dim=-1, keepdim=True)
        gain = length[..., 0] + GROWTH * dvds[..., 6]
        scale = torch.where(gain > 0, ACCEL_MAX / torch.clamp(length[..., 0], min=1e-12), 0.0)
        return scale[..., None] * slope

    def optimal_disturbance(self, state: torch.Tensor, dvds: torch.Tensor) -> float:
        """No disturbance."""
        return 0

    def plot_config(self) -> dict:
        """Training plots: x-y slices at z 2 m, u along x on the z-axis of the plot grid."""
        return {
            "state_slices": [0, 0, 2.0, 0, 0, 0, 0.03],
            "state_labels": ["x", "y", "z", "ux", "uy", "uz", "zeta"],
            "x_axis_idx": 0,
            "y_axis_idx": 1,
            "z_axis_idx": 3,
        }


def load_clearance(reference: Path) -> TrilinearGrid:
    """The reference solve's l on its position nodes.

    Args:
        reference: reference.npz of PixelHJ's room solve.

    Returns:
        The interpolated l.
    """
    data = np.load(reference)
    return TrilinearGrid(data["l"].astype(np.float32), [data[f"axis_{k}"] for k in range(3)])


def main() -> None:
    """Train DeepReach on the room and record wall time per checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200000)
    parser.add_argument("--counter-end", type=int, default=100000, help="curriculum length (epochs to the full horizon)")
    parser.add_argument("--epochs-til-ckpt", type=int, default=10000)
    parser.add_argument("--numpoints", type=int, default=65000)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    system = GovernedRoom7D(load_clearance(args.reference))
    system.deepreach_model = "exact"
    dataset = dataio.ReachabilityDataset(
        dynamics=system, numpoints=args.numpoints, pretrain=False, pretrain_iters=0,
        tMin=0.0, tMax=HORIZON_S, counter_start=0, counter_end=args.counter_end,
        num_src_samples=1000, num_target_samples=0,
    )
    model = modules.SingleBVPNet(
        in_features=system.input_dim, out_features=1, type="sine", mode="mlp",
        final_layer_factor=1.0, hidden_features=512, num_hidden_layers=3,
    ).to(args.device)
    experiment = experiments.DeepReach(model=model, dataset=dataset, experiment_dir=str(args.out), use_wandb=False)
    experiment.init_special()
    record = {"args": {k: str(v) for k, v in vars(args).items()}, "start_unix": time.time()}
    (args.out / "record.json").write_text(json.dumps(record, indent=1))
    begin = time.perf_counter()
    experiment.train(
        device=args.device, batch_size=1, epochs=args.epochs, lr=args.lr,
        steps_til_summary=100, epochs_til_checkpoint=args.epochs_til_ckpt,
        loss_fn=losses.init_brt_hjivi_loss(system, "target", 1.0), clip_grad=0.0,
        use_lbfgs=False, adjust_relative_grads=True,
        val_x_resolution=200, val_y_resolution=200, val_z_resolution=5, val_time_resolution=3,
        use_CSL=False, CSL_lr=2e-5, CSL_dt=0.0025, epochs_til_CSL=10000, num_CSL_samples=1000000,
        CSL_loss_frac_cutoff=0.1, max_CSL_epochs=100, CSL_loss_weight=1.0, CSL_batch_size=1000,
    )
    record["train_s"] = time.perf_counter() - begin
    (args.out / "record.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
