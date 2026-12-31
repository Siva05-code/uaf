"""Offline synthetic HDF5 integration test using the real trained checkpoints."""
import tempfile
from pathlib import Path
import h5py
import numpy as np
import torch
from compare_reconstructions import reconstruct
from uaf import transform


def test_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = [Path(tmp)/name for name in ("input.h5", "output.h5")]
        gen = torch.Generator().manual_seed(42)
        img = torch.randn((5, 4, 64, 64), generator=gen, dtype=torch.complex64)
        with h5py.File(src, "w") as f:
            f["kspace"] = transform(img).numpy()
            f["reconstruction_rss"] = img.norm(dim=1).numpy()
        reconstruct(src, dst)
        with h5py.File(dst) as f:
            assert set(f) == {"v2","v4","v5","v6","reconstruction"}
            for ds in f.values():
                assert ds.shape == (5, 64, 64)
                assert np.isfinite(ds[:]).all() and ds[:].std() > 0
                assert np.isfinite(ds.attrs["PSNR"])


if __name__ == "__main__":
    torch.set_num_threads(2)
    test_roundtrip()
