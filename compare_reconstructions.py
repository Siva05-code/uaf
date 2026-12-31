"""Retrospective 4x reconstruction of a fully sampled fastMRI multicoil volume."""
import argparse
from pathlib import Path

import h5py
import torch
from train_baseline import prepare_volume
from uaf import UAF, device
from sensitivity_refiner import Refiner
from three_slice_baseline import V5, adjacent
from five_slice_attention import V6, predict6
from volume_eval import volume_metrics


def weights(name):
    path = Path(__file__).resolve().parent / "outputs" / name
    return torch.load(path, weights_only=True, map_location="cpu")["weights"]


@torch.inference_mode()
def reconstruct(source, destination, seed=934000):
    with h5py.File(source) as f:
        if "mask" in f or not {"kspace", "reconstruction_rss"} <= set(f):
            raise ValueError("Expected fully sampled kspace and reconstruction_rss")
        n = len(f["kspace"])
    base, control = UAF(), Refiner(False)
    base.load_state_dict(weights("v2/best.pt"))
    control.load_state_dict(weights("v4/control_epoch12.pt"))
    slab, peak = prepare_volume(source, seed, 0, n, base.eval().to(device),
                                control.eval().to(device))
    w = weights("v5/v5_best.pt")
    v5, v6 = V5(), V6(w)
    v5.load_state_dict(w)
    v6.load_state_dict(weights("v6/v6_best.pt"))
    v5.eval().to(device)
    v6.eval().to(device)
    print("Prepared", n, "slices on", device, flush=True)
    v5out = torch.cat([v5(adjacent(slab[:, :5], ids).to(device)).cpu()
                       for ids in torch.arange(n).split(4)])
    outputs = dict(v2=slab[:, 1], v4=slab[:, 0], v5=v5out,
                   v6=predict6(v6, slab)[0], reconstruction=predict6(v6, slab, True)[0])
    target = slab[:, 5]
    with h5py.File(destination, "x") as f:
        f.attrs.update(seed=seed, acceleration=4, model="V6 flip average")
        for key, pred in outputs.items():
            scores = volume_metrics(target.numpy(), pred.numpy())
            ds = f.create_dataset(key, data=(pred * peak).numpy())
            ds.attrs.update(dict(zip(["PSNR","SSIM","NMSE","slice_PSNR"], scores)))
            print(key, ds.shape, "PSNR %.4f SSIM %.5f NMSE %.6f" % scores[:3])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=934000)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    reconstruct(args.source, args.destination, args.seed)
