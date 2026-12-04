#!/usr/bin/env python3
"""OCR-depth, training: upstream's DepthImageValueNN on PixelHJ's depth camera (see ocrd.py).

Images are rendered on the GPU each step (scene.DepthCamera, PixelHJ's camera model, exact room
distance) at fresh free poses in the 17 training rooms; queries per image are uniform in a box around
the body plus a share near it (ocrd.QueryParams); labels are the exact value (clearance) and its
gradient. Loss: upstream's, MSE on the value + MSE on its gradient in the query position (weights 1, 1).
Validated on held-out rooms (ocrd.CALIBRATION), never the test rooms (182, 39, 55).

    python3 baselines/ocr/depth/train_ocrd.py --out baselines/results/ocr_depth/train
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import ocrd as O
from scene import DepthCamera, euler_rotation, network_image


def draw(rooms, cam, n_rooms: int, per_room: int, m: int, pose: O.PoseParams, q: O.QueryParams, gen, dev):
    """A batch: images [B, H, W], states [B, m, 7], values [B, m], gradients [B, m, 3]."""
    imgs, states, vals, grads = [], [], [], []
    picks = torch.randint(len(rooms), (n_rooms,), generator=gen, device=dev).tolist()
    for k in picks:
        room = rooms[k]
        pos, yaw, pitch, roll = O.sample_poses(room, per_room, pose, gen)
        origin, rot = cam.pose(pos, euler_rotation(yaw, pitch, roll))
        imgs.append(network_image(cam.render(room, origin, rot), cam.far))
        off = O.sample_offsets(per_room, m, q, gen, dev)
        v, g = O.labels(room, pos, yaw, off)
        dbar = torch.rand(per_room, 2, generator=gen, device=dev) * torch.tensor(O.DBAR_MAX, device=dev)
        states.append(O.state_inputs(off, pitch, roll, dbar))
        vals.append(v)
        grads.append(g)
    return torch.cat(imgs), torch.cat(states), torch.cat(vals), torch.cat(grads)


def predict(model, imgs, states):
    """Values [B, m] and their gradient in the query position [B, m, 3]."""
    n, m, _ = states.shape
    lat = model.encode(imgs)
    st = states.reshape(n * m, -1).detach().clone().requires_grad_(True)
    pred = model.head(lat[:, None].expand(n, m, -1).reshape(n * m, -1), st)
    (pg,) = torch.autograd.grad(pred.sum(), st, create_graph=model.training)
    return pred.view(n, m), pg[:, :3].view(n, m, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pixelhj", default=O.default_pixelhj())
    ap.add_argument("--latent", type=int, default=256)
    ap.add_argument("--head", choices=("siren", "relu"), default="siren")
    ap.add_argument("--latent-squash", choices=("none", "tanh"), default="none")
    ap.add_argument("--rooms-per-batch", type=int, default=8)
    ap.add_argument("--images-per-room", type=int, default=8)
    ap.add_argument("--queries", type=int, default=128)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-weight", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.35, help="for the validation false-safe rate (upstream's)")
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg, camera = O.pixelhj_setup(args.pixelhj)
    cam = DepthCamera(camera, dev)
    train, val = O.torch_rooms(cfg, O.TRAIN, dev), O.torch_rooms(cfg, O.CALIBRATION, dev)
    pose, q = O.PoseParams(), O.QueryParams()
    gen = torch.Generator(device=dev).manual_seed(args.seed)

    imgs, states, v, _ = draw(train, cam, 16, 16, 256, pose, q, gen, dev)
    norms = {"img_mean": imgs.mean().item(), "img_std": imgs.std().item(),
             "state_mean": [0, 0, 0, 0, 0, O.DBAR_MAX[0] / 2, O.DBAR_MAX[1] / 2],
             "state_std": [q.half_xy / math.sqrt(3)] * 2 + [q.half_z / math.sqrt(3)]
                          + [math.radians(pose.tilt_max_deg) / 2] * 2 + [d / math.sqrt(12) for d in O.DBAR_MAX],
             "out_mean": v.mean().item(), "out_std": v.std().item()}
    print("norms", json.dumps(norms), flush=True)
    model = O.OCRDepth(args.latent, norms, args.head, args.latent_squash).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 20)
    start, best = 0, float("inf")
    last = args.out / "last.pt"
    if args.resume and last.exists():
        c = torch.load(last, map_location=dev, weights_only=False)  # our own checkpoint
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        start, best = c["step"], c["best"]
        gen.manual_seed(args.seed + start)
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "pose": asdict(pose), "query": asdict(q),
            "latent": args.latent, "head": args.head, "latent_squash": args.latent_squash,
            "train_rooms": O.TRAIN, "val_rooms": O.CALIBRATION, "v_max": O.V_MAX, "dbar_max": O.DBAR_MAX,
            "camera": {"width": cam.width, "height": cam.height, "far": cam.far,
                       "horizontal_fov_rad": float(camera.horizontal_fov_rad), "offset_body": list(map(float, camera.offset_body))}}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    log = open(args.out / "log.csv", "a")
    if start == 0:
        log.write("step,train_value,train_grad,val_value,val_grad,val_value_near,val_false_safe,val_pred_std,lr,seconds\n")
    mse = nn.MSELoss()
    acc, nacc, t0 = np.zeros(2), 0, time.time()
    for step in range(start + 1, args.steps + 1):
        model.train()
        imgs, states, v, g = draw(train, cam, args.rooms_per_batch, args.images_per_room, args.queries, pose, q, gen, dev)
        pred, pg = predict(model, imgs, states)
        lv, lg = mse(pred, v), mse(pg, g)
        loss = lv + args.grad_weight * lg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        acc += [lv.item(), lg.item()]; nacc += 1
        if step % args.val_every == 0 or step == args.steps:
            model.eval()
            vg = torch.Generator(device=dev).manual_seed(12345)
            vs, near, fs, n, preds = np.zeros(2), [], 0, 0, []
            for _ in range(args.val_batches):
                imgs, states, v, g = draw(val, cam, len(val), 8, args.queries, pose, q, vg, dev)
                pred, pg = predict(model, imgs, states)
                pred, pg = pred.detach(), pg.detach()
                vs += [mse(pred, v).item(), mse(pg, g).item()]
                close = states[..., :3].norm(dim=-1) <= q.near_radius
                near.append(((pred - v)[close] ** 2).mean().item())
                fs += int(((pred > args.threshold) & (v < 0)).sum()); n += v.numel()
                preds.append(pred.std().item())
            vs /= args.val_batches
            tr = acc / max(nacc, 1); acc[:] = 0; nacc = 0
            line = (f"{step},{tr[0]:.5f},{tr[1]:.5f},{vs[0]:.5f},{vs[1]:.5f},{np.mean(near):.5f},{fs / n:.5f},"
                    f"{np.mean(preds):.3f},{sched.get_last_lr()[0]:.2e},{time.time() - t0:.0f}")
            log.write(line + "\n"); log.flush()
            print(line, flush=True)
            val_loss = vs[0] + args.grad_weight * vs[1]
            state = {"model": model.state_dict(), "meta": meta, "step": step, "val": val_loss}
            if val_loss < best:
                best = val_loss
                torch.save(state, args.out / "best.pt")
            torch.save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best}, last)


if __name__ == "__main__":
    main()
