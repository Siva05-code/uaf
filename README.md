# UAF-Net · Multicoil knee MRI reconstruction

**UAF-Net is the final model for this study.** One [PyTorch module](uaf_net.py) loads one [inference checkpoint](outputs/final/uaf_net_final.pt) for retrospective 4× reconstruction. It combines the physics-based backbone, coil sensitivity refinement and five-slice attention. The model was trained in stages. Four-way averaging reuses the same weights.

![Unified inference path](publication/figures/uaf-net-architecture.png)

| Task | Start here |
|---|---|
| Run inference | [Setup and HDF5 example](#restore-the-models-and-reconstruct-an-hdf5-volume) · [Test results](results/v6/inference_test.md) |
| Locate model weights | [Checkpoint guide](outputs/README.md) · [Checksums](MODEL_SHA256SUMS) |
| Train or evaluate on Kaggle | [Kaggle guide](KAGGLE.md) · [Job builders](kaggle_jobs/) |
| Understand the code | [Developer guide](docs/README.md) · [Module map](docs/module-map.md) |
| Trace development versions | [Experiment history](experiment-history.md) |
| Read the research | [Paper](paper.md) · [Results](results/README.md) · [Offline dashboard](docs/index.html) |
| Revisit earlier experiments | [V1 and V2](docs/legacy.md) · [V3 pilot](outputs/v3/README.md) |

Download the HTML reports and open them locally. This research prototype has no clinical validation.

## Restore the models and reconstruct an HDF5 volume

Use [inference.py](inference.py) for the final estimate. The 44 historical checkpoints remain available for comparisons and training recovery. No historical checkpoint is read by the unified inference command.

From the repository root, with Python 3.11, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
shasum -a 256 -c outputs/final/SHA256SUMS
python inference.py /path/to/volume.h5 prediction.h5 --seed 934000
```

For real data use a fully sampled fastMRI knee file containing complex `kspace` with dimensions (slices, coils, height, width) and `reconstruction_rss` with dimensions (slices, cropped height, cropped width). The program retrospectively masks at 4×. The RSS reference supplies crop dimensions, consistency checks and scores. Already masked acquisitions are unsupported.

Use a new output path. Read the `reconstruction` dataset in original magnitude units. Its attributes include PSNR, SSIM, NMSE and slice_PSNR. Use `--single` for one orientation. The original [comparison program](compare_reconstructions.py) saves all five outputs separately. Run `python -m tests.test_unified` with the historical checkpoints to check both modes against it.

```python
from uaf_net import UAFNet

model = UAFNet.load()
image = model("volume.h5")  # CPU tensor, shape (slices, height, width)
```

Keep predictions private. The model has no clinical validation.

## Full-volume results

At 4× on 19 held-out volumes (711 slices), the three-slice baseline averaged 38.780 dB, single-pass UAF-Net averaged 38.835 dB and UAF-Net with four-way flip averaging reached 38.894 dB. The paired improvement for flip averaging over the baseline was 0.114 dB (95% bootstrap interval 0.087–0.141). Pretrained VarNet reached 40.316 dB on the same masks. These results use equal volume weighting. The two collections have disjoint filenames, with patient overlap unknown.

See the [reproduction guide](results/v6/README.md), [held-out results](results/v6/heldout.md), [paper](paper.md) and [dashboard](docs/index.html). The original [multicoil dataset](https://www.kaggle.com/datasets/arafatshovon/fastmri-knee-multicoil/data) and [additional collection](https://www.kaggle.com/datasets/arafatshovon/knee-multicoil-val) must be obtained separately.

