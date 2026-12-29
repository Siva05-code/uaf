## Held-out evaluation

We chose 19 volumes from the [additional multicoil knee collection](https://www.kaggle.com/datasets/arafatshovon/knee-multicoil-val) by shuffling sorted paths with seed 20261229 and taking the first 19. Their filenames were disjoint from those in the original 194-volume dataset. This establishes file-level separation only. The collections come from the same data source, and subject identity was not independently verified. Models shared masks within each volume at each acceleration. We used retrospective variable-density sampling with 8% central calibration at every rate. The cohort contains 711 slices.

### Frozen 4× comparison

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V4 control | 37.251 | 0.9077 | 0.00852 |
| V5 | 38.780 | 0.9276 | 0.00579 |
| V6 | 38.835 | 0.9280 | 0.00573 |
| V6 flip average | 38.894 | 0.9284 | 0.00566 |
| VarNet | 40.316 | 0.9401 | 0.00444 |

V6 minus V5 averaged +0.055 dB (paired 95% interval +0.036 to +0.074).

V6 flip average minus V5 averaged +0.114 dB (paired 95% interval +0.087 to +0.141).

V6 minus VarNet averaged -1.481 dB (paired 95% interval -1.900 to -1.082).

We used the [official pretrained fastMRI knee VarNet](https://github.com/facebookresearch/fastMRI/blob/main/fastmri_examples/varnet/run_pretrained_varnet_inference.py) with 12 cascades. Its original training distribution and possible overlap with this cohort limit attribution of any differences to architecture alone.

### Acceleration and neighboring-slice sensitivity

We applied the 4× V5 weights without retraining at higher accelerations. Repeating each central slice three times tests sensitivity to adjacent information at inference. It is not a separately trained single-slice model.

**4×**

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V5 | 38.780 | 0.9276 | 0.00579 |
| V5 repeated center | 38.605 | 0.9264 | 0.00599 |
| VarNet | 40.316 | 0.9401 | 0.00444 |

**6×**

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V5 | 36.060 | 0.8983 | 0.01054 |
| V5 repeated center | 36.014 | 0.8977 | 0.01067 |
| VarNet | 38.746 | 0.9247 | 0.00595 |

**8×**

| Model | PSNR (dB) | SSIM | NMSE |
|---|---:|---:|---:|
| V5 | 33.869 | 0.8635 | 0.01731 |
| V5 repeated center | 33.833 | 0.8627 | 0.01747 |
| VarNet | 37.525 | 0.9105 | 0.00754 |

At 4× on a Tesla T4, median inference time per slice was 1054.0 ms for V5 and 558.8 ms for pretrained VarNet. V6 timing was not measured. Timing used synchronized GPU forward calls, excluding disk access, input preprocessing and host transfers. The V5 refinement head used batches of up to four slices. Memory values are incremental peak allocations above the input and loaded model footprint.

Across held-out volumes, mean flip-dispersion correlation with absolute error was 0.341. The mean fraction of reference pixels within 1.96 standard deviations was 11.6%. Flip dispersion is an exploratory diagnostic, not a calibrated error distribution.
