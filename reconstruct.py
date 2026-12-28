"""Reconstruct a retrospectively undersampled central slice with the tuned UAF checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from uaf import UAF, crop, device, metrics, sample

p = argparse.ArgumentParser()
p.add_argument("volume", type=Path)
p.add_argument("checkpoint", type=Path)
p.add_argument("--R", type=int, default=4, choices=[4, 6, 8])
p.add_argument("--offset", type=int, default=0)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", type=Path, default=Path("prediction"))
args = p.parse_args()
ck = torch.load(args.checkpoint, map_location=device, weights_only=True)
model = UAF().to(device)
model.load_state_dict(ck["weights"])
model.eval()
with torch.no_grad():
    d = sample(args.volume, args.seed, args.R, offset=args.offset)
    pred, _, s = model(d)
    t = d[4]
    x = crop(pred.abs(), t)
    sd = (crop(s, t) / 2).exp()
    args.out.mkdir(parents=True, exist_ok=True)
    print("PSNR SSIM NMSE Ek", *metrics(pred, d))
    np.savez(
        args.out / "reconstruction.npz",
        prediction=x.cpu().numpy(),
        sd=sd.cpu().numpy(),
        target=t.cpu().numpy(),
    )
    Image.fromarray((255 * (x / t.max()).clamp(0, 1)).byte().cpu().numpy()).save(
        args.out / "reconstruction.png"
    )
