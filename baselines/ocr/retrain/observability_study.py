#!/usr/bin/env python3
"""OCR v3D, observability study: how well does each observation predict PixelHJ's value?

One network per variant, trained and scored on identical states and labels: drone poses of the scan
bank, queries around each drone (ocr3d_data.queries, visible in the scan: this favours the scan),
labels from PixelHJ's references resampled to PixelHJ's training density. The head is the same in
every variant (ReLU MLP 512 x 3 on [observation features, normalized state]); only what the
network sees, and how it reads it, changes:

  scan        the OS0 range image of the bank (OCR v3D's input): ResNet -> global latent
  sphere      a full-sphere range image from the same spot (elevation +-90 deg, no airframe block, level),
              64 x 128 cells (the scan's 2.8 deg), rendered once per bank pose: ResNet -> global latent
  map_global  the whole room's clearance l on the solve's 41^3 position grid (PixelHJ's network
              input, complete): 3D CNN -> global latent
  map_local   the same map: 3D U-Net features read at the query's position (PixelHJ's readout)

The scan and sphere states are relative to the drone in its yaw frame; the map states are in the
room frame. Loss: MSE of the value (the gradient weight changed nothing in OCR v3D's runs).
Scores on the validation rooms: RMSE, RMSE within 0.05 m of V = 0 (`band`), PixelHJ's false-safe
rate at the flight threshold 0.08, the margin that brings it to 0.1 %, and the wrong-decision rate
at that margin.

    python3 observability_study.py --reference baselines/results/ocr_v3d/reference \
        --bank baselines/results/ocr_v3d/bank --out baselines/results/ocr_v3d/observability
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ocr3d_data as D  # noqa: E402
import ocr3d_model as M  # noqa: E402
from calibrate_ocr3d import metrics  # noqa: E402

TRAIN = [677, 149, 156, 825, 206, 179, 746, 780, 882, 47, 12, 139, 154, 398, 638, 981, 23]
VAL = [182, 39, 55]
VARIANTS = ("scan", "sphere", "map_global", "map_local")
SPHERE = dict(beams=128, elev_top_deg=90.0, elev_bottom_deg=-90.0, beam_stride=2, occluded_below_deg=-91.0,
              rows=64, elev_max_deg=90.0)  # 64 beams x 256 azimuths, as dense as the scan bank


def unit(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(c_in, c_out, 3, stride, 1), nn.GroupNorm(max(1, c_out // 16), c_out), nn.SiLU())


class MapGlobal(nn.Module):
    def __init__(self, latent: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(unit(1, 32), unit(32, 64, 2), unit(64, 128, 2), unit(128, 256, 2),
                                 nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(256, latent))
        self.out = latent

    def forward(self, maps: torch.Tensor) -> torch.Tensor:  # [R, 1, 41, 41, 41] -> [R, latent]
        return self.net(maps)


class MapLocal(nn.Module):
    """A small 3D U-Net: features on the 41^3 nodes."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.e0, self.e1, self.e2, self.e3 = unit(1, 32), unit(32, 64, 2), unit(64, 128, 2), unit(128, 128, 2)
        self.d2, self.d1, self.d0 = unit(256, 128), unit(192, 64), unit(96, channels)
        self.out = channels

    def forward(self, maps: torch.Tensor) -> torch.Tensor:  # [R, 1, n, n, n] -> [R, C, n, n, n]
        e0 = self.e0(maps)
        e1 = self.e1(e0)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        up = lambda x, ref: F.interpolate(x, size=ref.shape[2:], mode="trilinear", align_corners=True)  # noqa: E731
        d2 = self.d2(torch.cat([up(e3, e2), e2], 1))
        d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        return self.d0(torch.cat([up(d1, e0), e0], 1))


class Study(nn.Module):
    def __init__(self, variant: str, state_mean, state_std, out_mean: float, out_std: float) -> None:
        super().__init__()
        self.variant = variant
        if variant in ("scan", "sphere"):
            self.encoder = M.upstream_network_class()(256, 7).encoder  # upstream's ResNet
            feat = 256
        elif variant == "map_global":
            self.encoder = MapGlobal()
            feat = self.encoder.out
        else:
            self.encoder = MapLocal()
            feat = self.encoder.out
        self.head = nn.Sequential(nn.Linear(feat + 7, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                  nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1))
        for k, v in dict(state_mean=state_mean, state_std=state_std, out_mean=out_mean, out_std=out_std).items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))

    def forward(self, obs: torch.Tensor, which: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """obs: images [U, rows, cols] (normalized) or maps [U, 1, n, n, n]; which [Q] into obs; states [Q, 7]."""
        s = (states - self.state_mean) / self.state_std
        if self.variant == "map_local":
            feats = self.encoder(obs)  # [U, C, n, n, n]
            # node grid: x, y in [-4, 4], z in [0, 8]; grid_sample order (z, y, x) for an [X, Y, Z] volume
            g = torch.stack([(states[:, 2] - 4.0) / 4.0, states[:, 1] / 4.0, states[:, 0] / 4.0], -1)
            local = torch.zeros(len(states), feats.shape[1], device=states.device)
            for u in torch.unique(which):
                m = which == u
                local[m] = F.grid_sample(feats[u:u + 1], g[m].view(1, -1, 1, 1, 3), align_corners=True)[0, :, :, 0, 0].T
            x = torch.cat([local, s], -1)
        else:
            lat = self.encoder(obs.unsqueeze(1) if obs.dim() == 3 else obs)
            x = torch.cat([lat[which], s], -1)
        return self.head(x).squeeze(-1) * self.out_std + self.out_mean


class Data:
    """Rooms of one split: bank, labels, fields (sphere renders) and l maps."""

    def __init__(self, seeds, args, device) -> None:
        rooms = [D.Room(args.reference / f"room{s}", device) for s in seeds]
        self.bank = D.Bank([args.bank / f"room{s}.npz" for s in seeds], device)
        self.labels = D.Labels(rooms)
        self.rooms = rooms
        for r in rooms:
            del r.value
        self.maps = torch.stack([torch.as_tensor(np.load(args.reference / f"room{s}" / "reference.npz")["l"].astype(np.float32))
                                 for s in seeds]).to(device)  # [R, 41, 41, 41]: clearance - agent radius
        self.maps = (self.maps.clamp(-1.0, 2.0) / 2.0)[:, None]
        self.n_rooms = len(seeds)
        self.sphere = None

    def render_spheres(self, renderer) -> None:
        b, dev = self.bank, self.bank.device
        out = []
        for k in range(0, len(b.yaw), 256):
            sl = slice(k, k + 256)
            imgs = []
            for r in torch.unique(b.room[sl]).tolist():
                m = torch.nonzero(b.room[sl] == r)[:, 0] + k
                imgs.append((m, renderer.render(self.rooms[r], b.pos[m], b.yaw[m],
                                                torch.eye(3, device=dev).expand(len(m), 3, 3)).half()))
            block = torch.empty(min(256, len(b.yaw) - k), *imgs[0][1].shape[1:], dtype=torch.float16, device=dev)
            for m, im in imgs:
                block[m - k] = im
            out.append(block)
        self.sphere = torch.cat(out)


def draw(data: Data, args, variant, scan, sphere_renderer, qp, settings, gen, img_stats):
    """One batch: --rooms-per-step rooms, --images egos each; queries, labels resampled."""
    dev = data.bank.device
    rooms = torch.randperm(data.n_rooms, generator=gen, device=dev)[: args.rooms_per_step]
    ego = torch.cat([torch.nonzero(data.bank.room == r)[:, 0][torch.randint(int((data.bank.room == r).sum()),
                     (args.images // args.rooms_per_step,), generator=gen, device=dev)] for r in rooms])
    e, world, inp = D.queries(data.bank, ego, args.queries, qp, settings, scan, gen)
    v, _ = data.labels(data.bank.room[e], world)
    pick = D.value_resample(v, args.keep * len(ego), gen)
    e, world, inp, v = e[pick], world[pick], inp[pick], v[pick]
    if variant in ("scan", "sphere"):
        uniq, which = torch.unique(e, return_inverse=True)
        obs = (data.bank.images if variant == "scan" else data.sphere)[uniq].float()
        obs = (obs - img_stats[0]) / img_stats[1]
        return obs, which, inp, v
    uniq, which = torch.unique(data.bank.room[e], return_inverse=True)
    return data.maps[uniq], which, world, v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rooms-per-step", type=int, default=4)
    ap.add_argument("--images", type=int, default=64)
    ap.add_argument("--queries", type=int, default=512)
    ap.add_argument("--keep", type=int, default=128)
    ap.add_argument("--val-batches", type=int, default=40)
    ap.add_argument("--threshold", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dev = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    scan = D.ScanParams(**json.loads((args.bank / "params.json").read_text())["scan"])
    sphere = replace(scan, **SPHERE)
    renderer = D.Renderer(sphere, dev)
    qp = D.QueryParams()
    settings = {"speed_max": 5.0, "tube_max": 2.2}
    train, val = Data(TRAIN, args, dev), Data(VAL, args, dev)
    if "sphere" in args.variants:
        t0 = time.time()
        train.render_spheres(renderer); val.render_spheres(renderer)
        print(f"sphere images rendered in {time.time() - t0:.0f} s, {float((train.sphere >= scan.max_range).float().mean()):.1%} empty", flush=True)
    results = {}
    for variant in args.variants:
        torch.manual_seed(args.seed)
        gen = torch.Generator(device=dev).manual_seed(args.seed)
        img_stats = (5.97, 4.55) if variant == "scan" else (6.0, 4.5)  # range images: about mean, std (m)
        if variant in ("scan", "sphere"):
            mean, std = [0, 0, 0, 0, 0, 0, 1.1], [1.34] * 3 + [2.24] * 3 + [0.635]
        else:
            mean, std = [0, 0, 4, 0, 0, 0, 1.1], [2.31] * 3 + [2.24] * 3 + [0.635]
        model = Study(variant, mean, std, 0.0, 0.21).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 20)
        t0, curve = time.time(), []
        for step in range(1, args.steps + 1):
            model.train()
            obs, which, states, v = draw(train, args, variant, scan, renderer, qp, settings, gen, img_stats)
            loss = F.mse_loss(model(obs, which, states), v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            if step % 500 == 0:
                curve.append((step, float(loss)))
                print(f"{variant} {step} train {loss.item():.5f} {time.time() - t0:.0f} s", flush=True)
        model.eval()
        vg = torch.Generator(device=dev).manual_seed(12345)
        preds, truths = [], []
        with torch.no_grad():
            for _ in range(args.val_batches):
                obs, which, states, v = draw(val, args, variant, scan, renderer, qp, settings, vg, img_stats)
                preds.append(model(obs, which, states).cpu().numpy()); truths.append(v.cpu().numpy())
        pred, truth = np.concatenate(preds), np.concatenate(truths)
        band = np.abs(truth) < 0.05
        over = np.sort(pred[truth < 0] - args.threshold)[::-1]
        allowed = int(np.floor(1e-3 * len(pred)))
        margin = max(0.0, float(over[allowed]) + 1e-6) if allowed < len(over) else 0.0
        res = {"rmse_mm": float(1e3 * np.sqrt(np.mean((pred - truth) ** 2))),
               "band_rmse_mm": float(1e3 * np.sqrt(np.mean((pred[band] - truth[band]) ** 2))),
               "label_std_mm": float(1e3 * truth.std()),
               "false_safe_at_threshold": float(np.mean((pred >= args.threshold) & (truth < 0))),
               "margin_for_0.1pct": margin, "at_margin": metrics(pred - margin, truth, args.threshold),
               "train_curve": curve, "seconds": time.time() - t0}
        results[variant] = res
        print(f"== {variant}: RMSE {res['rmse_mm']:.0f} mm, band RMSE {res['band_rmse_mm']:.0f} mm (labels std "
              f"{res['label_std_mm']:.0f}), false-safe@{args.threshold} {res['false_safe_at_threshold']:.3%}, margin "
              f"{margin:.3f}, wrong decisions at margin {res['at_margin']['wrong_decision_rate']:.1%}, false-unsafe "
              f"{res['at_margin']['false_unsafe_rate']:.1%}", flush=True)
        (args.out / "results.json").write_text(json.dumps(results, indent=1))
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
