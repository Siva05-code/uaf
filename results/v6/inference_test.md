# HDF5 reconstruction check

We ran reconstruct_v6.py on CPU using one fully sampled fastMRI knee volume with 36 slices and 15 coils. The input k-space dimensions were 36 × 15 × 640 × 372. The retrospective sampling rate was 4× with seed 934000. This single-file integration check uses the original dataset and is separate from the 19-volume held-out evaluation.

| Output dataset | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| v2 | 33.1648 | 0.76248 | 0.020790 |
| v4 | 34.7719 | 0.81880 | 0.014360 |
| v5 | 35.9716 | 0.84989 | 0.010894 |
| v6 | 35.9786 | 0.84988 | 0.010876 |
| reconstruction (V6 flip average) | 36.0025 | 0.85027 | 0.010816 |

Each output was reopened and verified to have shape 36 × 320 × 320, finite values and nonzero spatial variance on every slice. Metrics recomputed from on-disk predictions and the original reference agreed with the saved values within a relative tolerance of 0.00001. The raw file and predictions remain private. The synthetic round trip in tests/test_reconstruction.py runs without access to the dataset.
