#!/usr/bin/env python3
"""OCR v3D, training: upstream's DepthImageValueNN on lidar range images and PixelHJ's 3D values.

The network is upstream's (ResNet encoder of the image, SIREN MLP 512x3 on [latent, state]) with
state_dim 7: the query [p - p_drone, u, zeta] in the drone's yaw frame. Inputs and output are
normalized by fixed statistics (buffers saved with the weights). The loss is upstream's:
MSE(value) + MSE(gradient with respect to the state), weights 1 and 1, raw units. Each step
draws --images bank images of the training rooms and --queries candidate queries per image
(ocr3d_data.queries), labelled from PixelHJ's reference of that room, and keeps --keep per image
on average, resampled so the true values follow PixelHJ's training density (most at V = 0:
ocr3d_data.value_resample). Validation draws the same way from the three validation rooms' banks
and references and scores PixelHJ's false-safe rate (prediction >= the flight threshold where the
truth is < 0, over all drawn states); the checkpoint with the lowest validation loss is kept.

    python3 train_ocr3d.py --reference baselines/results/ocr_v3d/reference \
        --bank baselines/results/ocr_v3d/bank --out baselines/results/ocr_v3d/train
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ocr3d_data as D  # noqa: E402
from ocr3d_model import OCR3D  # noqa: E402

TRAIN = [677, 149, 156, 825, 206, 179, 746, 780, 882, 47, 12, 139, 154, 398, 638, 981, 23]
VAL = [182, 39, 55]


def batch(model, bank, labels, ego, args, settings, scan, qp, gen, train: bool):
    """Candidates per image (ocr3d_data.queries), labelled, then resampled to PixelHJ's training
    density of the true value (ocr3d_data.value_resample): `keep` queries per image on average."""
    e, world, inp = D.queries(bank, ego, args.queries, qp, settings, scan, gen)
    v, g = labels(bank.room[e], world)
    pick = D.value_resample(v, args.keep * len(ego), gen)
    e, inp, v, g = e[pick], inp[pick], v[pick], g[pick]
    g = D.rotate_grad(g, bank.yaw[e])
    uniq, inv = torch.unique(e, return_inverse=True)
    lat = model.encode(bank.images[uniq])[inv]
    states = inp.detach().clone().requires_grad_(True)
    pred = model.head(lat, states)
    pg = torch.autograd.grad(pred.sum(), states, create_graph=train)[0]
    return pred, pg, v, g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--latent", type=int, default=256)
    ap.add_argument("--head", choices=("siren", "relu"), default="siren", help="siren: upstream's head")
    ap.add_argument("--latent-squash", choices=("none", "tanh", "layernorm"), default="none",
                    help="tanh: bound the image latent to the SIREN head's input range (ocr3d_model.OCR3D.encode)")
    ap.add_argument("--images", type=int, default=64)
    ap.add_argument("--queries", type=int, default=512, help="candidates per image, before the observability cut")
    ap.add_argument("--keep", type=int, default=128, help="queries per image after the value-density resampling")
    ap.add_argument("--flight-threshold", type=float, default=0.08,
                    help="PixelHJ threshold 0.02 + hover_margin 0.06: the validation false-safe rate is scored here")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--grad-weight", type=float, default=1.0)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--val-batches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--train-rooms", type=int, nargs="+", default=None, help="debug: a subset of the training rooms")
    ap.add_argument("--max-images", type=int, default=None, help="debug: the first N bank images per room only")
    args = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    bank_params = json.loads((args.bank / "params.json").read_text())
    scan = D.ScanParams(**bank_params["scan"])
    qp = D.QueryParams()

    def load(seeds):
        rooms = [D.Room(args.reference / f"room{s}", dev) for s in seeds]
        bank = D.Bank([args.bank / f"room{s}.npz" for s in seeds], dev)
        labels = D.Labels(rooms)
        for r in rooms:
            del r.value, r.field
        return bank, labels, rooms[0].axes

    t0 = time.time()
    train_rooms = args.train_rooms or TRAIN
    tbank, tlab, axes = load(train_rooms)
    if args.max_images:  # debug: overfit a few images
        keep = torch.cat([torch.nonzero(tbank.room == k)[: args.max_images, 0] for k in range(len(train_rooms))])
        tbank.images, tbank.pos, tbank.yaw, tbank.room = (tbank.images[keep], tbank.pos[keep], tbank.yaw[keep],
                                                           tbank.room[keep])
    vbank, vlab, _ = load(VAL)
    settings = {"speed_max": float(axes[3][-1]), "tube_max": float(axes[6][-1])}
    print(f"loaded {len(tbank.yaw)} train / {len(vbank.yaw)} val scans in {time.time() - t0:.0f} s, {settings}", flush=True)

    gen = torch.Generator(device=dev).manual_seed(args.seed)
    imgs = tbank.images[torch.randint(len(tbank.yaw), (2000,), generator=gen, device=dev)].float()
    e, w, _ = D.queries(tbank, torch.randint(len(tbank.yaw), (512,), generator=gen, device=dev), 512, qp, settings, scan, gen)
    lv, _ = tlab(tbank.room[e], w)
    lv = lv[D.value_resample(lv, 65536, gen)]
    sm = settings["speed_max"] / math.sqrt(5)
    norms = {
        "img_mean": imgs.mean().item(), "img_std": imgs.std().item(),
        "state_mean": [0, 0, 0, 0, 0, 0, settings["tube_max"] / 2],
        "state_std": [qp.query_radius / math.sqrt(5)] * 3 + [sm] * 3 + [settings["tube_max"] / math.sqrt(12)],
        "out_mean": lv.mean().item(), "out_std": lv.std().item(),
    }
    print("norms", json.dumps(norms), flush=True)
    model = OCR3D(args.latent, norms, args.latent_squash, args.head).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 20)
    start, best = 0, float("inf")
    ckpt_last = args.out / "last.pt"
    if args.resume and ckpt_last.exists():
        c = torch.load(ckpt_last, map_location=dev, weights_only=False)  # our own checkpoint (holds numpy scalars)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        start, best = c["step"], c["best"]
    meta = {"args": {k: str(v) for k, v in vars(args).items()}, "scan": asdict(scan), "query": asdict(qp),
            "settings": settings, "latent": args.latent, "latent_squash": args.latent_squash, "head": args.head, "train_rooms": train_rooms, "val_rooms": VAL,
            "bank_params": bank_params}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    log = open(args.out / "log.csv", "a")
    if start == 0:
        log.write("step,train_value,train_grad,val_value,val_grad,val_false_safe_at_flight_threshold,val_true_safe_share,lr,seconds\n")
    mse = nn.MSELoss()
    acc = np.zeros(2); nacc = 0
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        model.train()
        ego = torch.randint(len(tbank.yaw), (args.images,), generator=gen, device=dev)
        pred, pg, v, g = batch(model, tbank, tlab, ego, args, settings, scan, qp, gen, True)
        lv_, lg_ = mse(pred, v), mse(pg, g)
        loss = args.value_weight * lv_ + args.grad_weight * lg_
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()
        acc += [lv_.item(), lg_.item()]; nacc += 1
        if step % args.val_every == 0 or step == args.steps:
            model.eval()
            vg = torch.Generator(device=dev).manual_seed(12345)
            vs = np.zeros(2); fs = safe = n = 0
            for _ in range(args.val_batches):
                ego = torch.randint(len(vbank.yaw), (args.images,), generator=vg, device=dev)
                pred, pg, v, g = batch(model, vbank, vlab, ego, args, settings, scan, qp, vg, False)
                vs += [mse(pred, v).item(), mse(pg, g).item()]
                fs += int(((pred >= args.flight_threshold) & (v < 0)).sum()); safe += int((v >= 0).sum()); n += len(v)
            vs /= args.val_batches
            tr = acc / max(nacc, 1); acc[:] = 0; nacc = 0
            line = (f"{step},{tr[0]:.5f},{tr[1]:.5f},{vs[0]:.5f},{vs[1]:.5f},{fs / n:.5f},"
                    f"{safe / n:.4f},{sched.get_last_lr()[0]:.2e},{time.time() - t0:.0f}")
            log.write(line + "\n"); log.flush()
            print(line, flush=True)
            val = args.value_weight * vs[0] + args.grad_weight * vs[1]
            state = {"model": model.state_dict(), "meta": meta, "step": step, "val": val}
            if val < best:
                best = val
                torch.save(state, args.out / "best.pt")
            torch.save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best}, ckpt_last)


if __name__ == "__main__":
    main()
