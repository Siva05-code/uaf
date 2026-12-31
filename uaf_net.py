"""One inference module for the frozen 4x UAF-Net pipeline."""
from pathlib import Path

import h5py
import torch
from torch import nn

from train_baseline import prepare_volume
from uaf import UAF, device
from sensitivity_refiner import Refiner
from three_slice_baseline import V5
from five_slice_attention import V6, predict6

CHECKPOINT = Path(__file__).resolve().parent / "outputs/final/uaf_net_final.pt"


class UAFNet(nn.Module):
    """Accept a fully sampled fastMRI HDF5 path and return magnitude in original units."""

    def __init__(self):
        super().__init__()
        self.backbone = UAF()
        self.refiner = Refiner(False)
        # V6's constructor expects an initial state. Strict loading replaces every tensor.
        self.head = V6(V5().state_dict())

    @classmethod
    def load(cls, checkpoint=CHECKPOINT):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = cls()
        model.load_state_dict(state, strict=True)
        return model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, source, seed=934000, *, ensemble=True, return_metrics=False):
        with h5py.File(source) as f:
            if "mask" in f or not {"kspace", "reconstruction_rss"} <= set(f):
                raise ValueError("Expected fully sampled kspace and reconstruction_rss")
            n = len(f["kspace"])
            if not n or len(f["reconstruction_rss"]) != n:
                raise ValueError("Expected matching nonempty volumes")
        slab, peak = prepare_volume(source, seed, 0, n, self.backbone, self.refiner)
        pred, _ = predict6(self.head, slab[:, :5], ensemble)
        image = pred * peak
        if return_metrics:
            from volume_eval import volume_metrics
            return image, volume_metrics(slab[:, 5].numpy(), pred.numpy())
        return image
