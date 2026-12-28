# UAF-Net V2 final outputs

Use [best.pt](../best.pt) for reconstruction. It contains the epoch 46 weights selected by validation score. The [portable training state](uaf_v2_resume.pt) contains epoch 50 weights, optimizer, scheduler, random states, history, configuration and the best weights. It marks training as complete. The input filename list was replaced by a digest of the ordered split manifest. The repository trainer checks that digest against the attached dataset before restoring the state.

| Nominal rate | PSNR (dB) | SSIM | NMSE | Relative measured error | PSNR gain vs adjoint (dB, 95% interval) |
|---|---:|---:|---:|---:|---:|
| 4× | 32.46 | 0.7809 | 0.01105 | 0.16577 | 4.35 (4.04–4.64) |
| 6× | 30.83 | 0.7443 | 0.01517 | 0.12141 | 3.64 (3.32–3.96) |
| 8× | 29.55 | 0.7199 | 0.01999 | 0.09048 | 2.79 (2.53–3.07) |

[Per-slice measurements](test.csv) include all 513 evaluations. [Volume averages](volume_metrics.csv) contain 171 method and rate combinations across 19 volumes. Numbered labels replace source filenames. The reused split limits generalization claims. Image quality improved over both baselines while measured error increased. Uncertainty had weak correlation with absolute error.

![Validation history](../../../results/v2/validation.png)

[Aggregate scores and training history](../../../results/v2) · [Reproduction guide](../../../KAGGLE.md)

Run `shasum -a 256 -c outputs/v2/public/SHA256SUMS` from the repository root to verify downloads. Reference scans and image galleries stay local. This research model is not for clinical use.
