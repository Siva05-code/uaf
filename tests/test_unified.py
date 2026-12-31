"""Verify both unified estimators against the original five-output program."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import h5py
import numpy as np
import torch
from inference import reconstruct
from compare_reconstructions import reconstruct as reference
from uaf import transform
from uaf_net import CHECKPOINT


def test_unified():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / "input.h5"
        gen = torch.Generator().manual_seed(42)
        x = torch.randn((5, 4, 64, 64), generator=gen, dtype=torch.complex64)
        with h5py.File(source, "w") as f:
            f["kspace"] = transform(x).numpy()
            f["reconstruction_rss"] = x.norm(dim=1).numpy()
        reference(source, root / "reference.h5")
        for single, key in [(True, "v6"), (False, "reconstruction")]:
            path = root / (key + ".h5")
            with patch("torch.load", wraps=torch.load) as loader:
                reconstruct(source, path, single=single)
                loader.assert_called_once_with(CHECKPOINT, map_location="cpu", weights_only=True)
            with h5py.File(root / "reference.h5") as old, h5py.File(path) as new:
                assert list(new) == ["reconstruction"]
                ds = new["reconstruction"]
                np.testing.assert_array_equal(ds[:], old[key][:])
                assert dict(ds.attrs) == dict(old[key].attrs)


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_unified()
