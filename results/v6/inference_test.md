# HDF5 reconstruction check

We ran compare_reconstructions.py on CPU using one fully sampled fastMRI knee volume with 36 slices and 15 coils. The input k-space dimensions were 36 × 15 × 640 × 372. The retrospective sampling rate was 4× with seed 934000. This single-file integration check uses the original dataset and is separate from the 19-volume held-out evaluation.

| Output dataset | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| v2 | 33.1648 | 0.76248 | 0.020790 |
| v4 | 34.7719 | 0.81880 | 0.014360 |
| v5 | 35.9716 | 0.84989 | 0.010894 |
| v6 | 35.9786 | 0.84988 | 0.010876 |
| reconstruction (V6 flip average) | 36.0025 | 0.85027 | 0.010816 |

Each output was reopened and verified to have shape 36 × 320 × 320, finite values and nonzero spatial variance on every slice. Metrics recomputed from on-disk predictions and the original reference agreed with the saved values within a relative tolerance of 0.00001. The raw file and predictions remain private. The synthetic round trip in tests/test_reconstruction.py runs without access to the dataset.

## Repository cleanup verification

We compared clean exports of commits `4879bfc` and `e5998d2`. The network definitions, training and inference code, checkpoint paths and all 44 checkpoint files were unchanged. Each export passed the SHA-256 manifest check.

For a separate CPU regression check we generated the same synthetic five-slice, four-coil 64 × 64 input with PyTorch seed 42 and used sampling seed 934000. Every output array and its metric attributes matched exactly across both commits, including the four-way V6 average in `reconstruction`. The real scan above was evaluated separately. We did not repeat that full scan for the cleanup comparison.

## Unified checkpoint verification

The unified model combines 3,962,202 parameters. Export verified all tensors against the stage checkpoints. On the real 36-slice volume described above, the unified four-orientation output matched the saved research reconstruction pixel for pixel (maximum absolute difference 0). All four metric attributes matched exactly. This checks one volume and does not constitute a new cohort evaluation.

On the five-slice synthetic input, both unified modes matched their original counterparts exactly with two CPU threads. The isolated inference ZIP loaded only the unified checkpoint. Its maximum absolute pixel difference compared with the two-thread reference was zero at two threads and 9.54 × 10⁻⁷ at four threads. Match thread counts when testing exact reproducibility.
