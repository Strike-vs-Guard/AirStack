"""OCR v3D network: upstream's DepthImageValueNN (state_dim 7) with input and output normalization.

Upstream's package is named `utils`, as PixelHJ's is; `upstream_network_class` imports upstream's
class with any loaded `utils` modules set aside and puts them back after, so the flight node can
import both. Set OCR_UPSTREAM to upstream's checkout (default: the submodule next to this folder).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

DEFAULT_UPSTREAM = Path(__file__).resolve().parent.parent / "observation-conditioned-reachability"


def upstream_network_class():
    root = os.environ.get("OCR_UPSTREAM") or str(DEFAULT_UPSTREAM)
    ours = lambda k: k == "utils" or k.startswith("utils.")  # noqa: E731
    saved = {k: v for k, v in sys.modules.items() if ours(k)}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, root)
    try:
        from utils.value_network.models import DepthImageValueNN
    finally:
        sys.path.remove(root)
        for k in [k for k in sys.modules if ours(k)]:
            del sys.modules[k]
        sys.modules.update(saved)
    return DepthImageValueNN


class OCR3D(nn.Module):
    """Upstream's DepthImageValueNN with input and output normalization (buffers)."""

    def __init__(self, latent: int, norms: dict, latent_squash: str = "none", head: str = "siren") -> None:
        super().__init__()
        self.net = upstream_network_class()(latent, 7)
        self.latent_squash, self.head_kind = latent_squash, head
        if head == "relu":  # upstream's head size (512 x 3 hidden) with ReLU in place of sine: see README, OCR v3D
            self.net.mlp = nn.Sequential(nn.Linear(latent + 7, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                         nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        for k, v in norms.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Image latents. latent_squash "tanh" bounds them to (-1, 1), the input range of the SIREN
        head (its first layer is sin(30 W x)); upstream normalizes the state inputs but not the latent,
        and unbounded latents grew until the head fitted a constant (train_no_occlusion_aborted)."""
        lat = self.net.encoder(((images.float() - self.img_mean) / self.img_std).unsqueeze(1))
        if self.latent_squash == "tanh":
            return torch.tanh(lat)
        if self.latent_squash == "layernorm":  # zero mean, unit scale per image, as upstream normalizes its ranges
            return torch.nn.functional.layer_norm(lat, lat.shape[-1:])
        return lat

    def head(self, latents: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        x = torch.cat([latents, (states - self.state_mean) / self.state_std], -1)
        return self.net.mlp(x).squeeze(-1) * self.out_std + self.out_mean

    def forward(self, images: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """images [N, rows, cols], states [N, M, 7] -> values [N, M] (upstream's interface)."""
        n, m, _ = states.shape
        lat = self.encode(images)
        return self.head(lat[:, None].expand(n, m, -1).reshape(n * m, -1), states.reshape(n * m, 7)).view(n, m)


NORM_KEYS = ("img_mean", "img_std", "state_mean", "state_std", "out_mean", "out_std")


def load_checkpoint(path: str, device: torch.device) -> "tuple[OCR3D, dict]":
    """(model in eval mode, meta) from train_ocr3d.py's best.pt / last.pt."""
    c = torch.load(path, map_location=device, weights_only=False)
    norms = {k: c["model"][k].cpu() for k in NORM_KEYS}
    model = OCR3D(int(c["meta"]["latent"]), norms, c["meta"].get("latent_squash", "none"),
                  c["meta"].get("head", "siren")).to(device)
    model.load_state_dict(c["model"])
    model.eval()
    return model, c["meta"]
