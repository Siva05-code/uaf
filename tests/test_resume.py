import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

from train_backbone import CHECKPOINT, CONFIG, train
from uaf import verify

torch.set_num_threads(2)
verify()
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "input"
    folder = src / "fastmri-knee-multicoil"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for i in range(4):
        x = rng.normal(size=(18, 3, 36, 40)) + 1j * rng.normal(size=(18, 3, 36, 40))
        with h5py.File(folder / f"{i}.h5", "w") as f:
            f["kspace"] = np.fft.fftshift(
                np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"),
                axes=(-2, -1),
            ).astype("complex64")
            f["reconstruction_rss"] = np.linalg.norm(x, axis=1)[:, 2:34, 4:36]
    config = dict(CONFIG, epochs=2)
    full = train(src, Path(tmp) / "full", config)
    partial = train(src, Path(tmp) / "partial", config, stop_at=3)
    assert partial["updates"] == 3
    first = train(src, Path(tmp) / "partial", config, segment=1)
    assert not first["complete"]
    (Path(tmp) / "partial" / CHECKPOINT).rename(src / CHECKPOINT)
    resumed = train(src, Path(tmp) / "second", config)
    assert resumed["complete"] and full["history"] == resumed["history"]
    for k, v in full["weights"].items():
        assert torch.equal(v, resumed["weights"][k])
    print(
        "Mid-epoch resume and external checkpoint continuation matched uninterrupted training."
    )
