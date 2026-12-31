# UAF-Net V3 validation pilot

This experiment starts at the V2 epoch-46 checkpoint. The private Kaggle GPU draft completed two epochs, 156 updates each, in 375 seconds including evaluation. The original V2 checkpoint remains the image-quality reference. No test volumes entered this run.

## Design

The reconstruction network was fine-tuned with AdamW at 0.00001 and a measured-residual loss weight of 0.55 instead of 0.25. Each training volume supplied a slice at offset −5 and then +5, using varying masks and nominal accelerations 4, 6 and 8. A separate CNN trained at 0.002 predicts a log variance from image magnitude, adjoint magnitude, correction magnitude and backprojected residual magnitude. Detached inputs and residual targets prevent its likelihood gradients from changing the reconstruction weights. The original internal gate remains active. This experiment cannot isolate the effects of additional training from the new loss weighting.

Epoch 0 is the frozen V2 baseline. Each validation pass used the same five slices from each of 19 volumes. The mixed mean includes 57 slices at 4× and 19 each at 6× and 8×. Comparing acceleration groups directly is confounded by their different offsets.

| Metric | V2 | V3 epoch 2 |
|---|---:|---:|
| PSNR (dB) | 31.0340 | 30.9748 |
| SSIM | 0.74229 | 0.74186 |
| NMSE | 0.015727 | 0.016044 |
| Measured error | 0.146511 | 0.142911 |
| SD versus error correlation | 0.0641 | 0.1190 |
| RMS predicted SD / RMSE | 1.551 | 1.108 |
| Selection objective | 0.048771 | 0.048682 |

The measured error fell in all 19 volumes. PSNR fell in 15. The selection objective improved slightly, but the exploratory 95% paired bootstrap interval for the change spans zero. The uncertainty head still has weak spatial correlation with errors and underestimates error at 8× (ratio 0.757). Do not claim calibrated uncertainty or overall superiority.

## Files

The private notebook includes the starting checkpoint. Run it on Kaggle GPU with the same fastMRI knee multicoil dataset. The CPU-only synthetic test exercised the code path before submission. Load v3candidate.pt with weights_only=True. The weights entry holds the reconstructed model state and head holds the separate variance estimator. The gate output returned by the base UAF module is not the separate SD estimate. See predict in uncertainty_pilot.py for the exact calculation. Run `python -m analysis.compare_pilot` at the archive root to verify the records and regenerate the tables. The paired intervals use 10,000 resamples of the 19 volume averages and are descriptive because selection used these data.
