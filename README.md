# UAF-Net · Multicoil knee MRI reconstruction

**UAF-Net V6 is the final model for this study.** The selected epoch-12 checkpoint reconstructs five-slice neighborhoods at retrospective 4× acceleration. The final HDF5 dataset, `reconstruction`, averages four aligned V6 predictions. The `v6` dataset contains the single-pass comparison.

![V6 reconstruction from multicoil measurements to the final magnitude image](results/v6/architecture.png)

V5 initialized the V6 core during training. The inference script also runs V5 separately to save a baseline. [Cleanup verification](results/v6/inference_test.md) covers the model code, checkpoint checksums and HDF5 outputs.

| Task | Start here |
|---|---|
| Run inference | [Setup and HDF5 example](#restore-the-models-and-reconstruct-an-hdf5-volume) · [Test results](results/v6/inference_test.md) |
| Locate model weights | [Checkpoint guide](outputs/README.md) · [Checksums](MODEL_SHA256SUMS) |
| Train or evaluate on Kaggle | [Kaggle guide](KAGGLE.md) · [Job builders](kaggle_jobs/) |
| Understand the code | [Developer guide](docs/README.md) |
| Read the research | [Paper](paper.md) · [Results](results/README.md) · [Offline dashboard](docs/index.html) |
| Revisit earlier experiments | [V1 and V2](docs/legacy.md) · [V3 pilot](outputs/v3/README.md) |

Download the HTML reports and open them locally. This research prototype has no clinical validation.

## Restore the models and reconstruct an HDF5 volume

Clone this repository with Git. All 44 checkpoint files are ordinary Git objects. [MODEL_INDEX.csv](MODEL_INDEX.csv) maps original copies to their backup locations. Identical files share a backup. Portable training states use a split digest in place of private scan filenames. Use the selected weights in outputs/v2, outputs/v4, outputs/v5 and outputs/v6 for inference. The archive_models directory contains historical experiments and interrupted runs.

From the repository root, with Python 3.11, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
shasum -a 256 -c MODEL_SHA256SUMS
python -m tests.test_reconstruction
python reconstruct_v6.py /path/to/volume.h5 prediction.h5 --seed 934000
```

The first test generates synthetic multicoil data and verifies a complete HDF5 round trip. For real data use a fully sampled fastMRI knee file containing complex `kspace` with dimensions (slices, coils, height, width) and `reconstruction_rss` with dimensions (slices, cropped height, cropped width). The program retrospectively masks at 4×. The RSS reference supplies crop dimensions, consistency checks and scores. Already masked acquisitions are unsupported.

The output must be a new file. Read `reconstruction` for the four-orientation V6 average or `v2`, `v4`, `v5`, `v6` for the respective stages in original magnitude units. Each dataset has PSNR, SSIM, NMSE and slice_PSNR attributes. Keep predictions private. This is research software.


## V6 full-volume results

At 4× on 19 held-out volumes (711 slices), V5 averaged 38.780 dB, single-pass V6 averaged 38.835 dB and V6 with four-way flip averaging reached 38.894 dB. The paired improvement for flip averaging over V5 was 0.114 dB (95% bootstrap interval 0.087–0.141). Pretrained VarNet reached 40.316 dB on the same masks. These results use equal volume weighting. The two collections have disjoint filenames, with patient overlap unknown.

See the [reproduction guide](results/v6/README.md), [held-out results](results/v6/heldout.md), [paper](paper.md) and [dashboard](docs/index.html). The original [multicoil dataset](https://www.kaggle.com/datasets/arafatshovon/fastmri-knee-multicoil/data) and [additional collection](https://www.kaggle.com/datasets/arafatshovon/knee-multicoil-val) must be obtained separately.

