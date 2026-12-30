"""Run one selected UAF-Net estimator per volume."""
import argparse
import h5py
import torch
from uaf_net import CHECKPOINT, UAFNet


def reconstruct(source, destination, seed=934000, *, single=False, checkpoint=CHECKPOINT):
    model = UAFNet.load(checkpoint)
    image, metrics = model(source, seed, ensemble=not single, return_metrics=True)
    with h5py.File(destination, "x") as f:
        f.attrs.update(seed=seed, acceleration=4, model="UAF-Net",
                       orientations=1 if single else 4)
        ds = f.create_dataset("reconstruction", data=image.numpy())
        ds.attrs.update(dict(zip(("PSNR", "SSIM", "NMSE", "slice_PSNR"), metrics)))
    print(tuple(image.shape), "PSNR %.5f SSIM %.6f NMSE %.7f" % metrics[:3])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--seed", type=int, default=934000)
    parser.add_argument("--single", action="store_true", help="Skip orientation averaging")
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    reconstruct(args.source, args.destination, args.seed, single=args.single,
                checkpoint=args.checkpoint)
