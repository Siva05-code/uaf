# UAF-Net for multicoil knee MRI

UAF-Net reconstructs knee MRI from retrospectively undersampled complex k-space. Four learned correction blocks combine frequency attention and a variance head with conjugate-gradient data consistency. The model estimates coil sensitivities from central calibration lines. This is a research prototype with no clinical validation.

[Dataset](https://www.kaggle.com/datasets/arafatshovon/fastmri-knee-multicoil/data) · [Standalone training notebook](UAF_V2.ipynb) · [Kaggle links and reproduction guide](KAGGLE.md) · [All V2 metrics](results/v2/summary.csv)

**UAF-Net** stands for Uncertainty-Aware Frequency-Adaptive Physics-Constrained Unrolled Network. This Phase 2 project extends earlier single-coil diffusion research to complex multicoil data.

[Interactive HTML results](docs/index.html) · Download the file and open it in your browser to explore all three acceleration factors and 50 validation epochs offline.

## Download the trained model

[Best V2 weights](outputs/v2/best.pt) · [Final report and detailed outputs](outputs/v2/public/README.md) · [Portable training state](outputs/v2/public/uaf_v2_resume.pt)

After installing the dependencies, run `python reconstruct.py scan.h5 outputs/v2/best.pt --R 4` with an authorized fully sampled scan. No retraining is required.

## Versions

- **V1** has completed training and evaluation. The [training record](reproducibility/v1/TRAINING.md) describes the experiment.
- **V2** completed 50 epochs (31,200 updates). [Epoch 46](results/v2/history.csv) had the lowest selection score over 95 mixed-acceleration validation slices. Mean PSNR was 31.034 dB, SSIM 0.7423, NMSE 0.01573 and relative measured error 0.14651. These are validation metrics. The notebook trains from scratch unless a compatible V2 checkpoint is present. The evaluation below used the frozen epoch 46 model.

## V2 retrospective evaluation

Three slices per volume from 19 previously examined volumes were evaluated at each acceleration. The 513 method-level measurements used matched sampling masks. This is an exploratory evaluation on a reused split. It cannot establish independent generalization.

| Acceleration | UAF PSNR (dB) | SSIM | NMSE | Relative measured error |
|---|---:|---:|---:|---:|
| 4× | 32.46 | 0.7809 | 0.01105 | 0.16577 |
| 6× | 30.83 | 0.7443 | 0.01517 | 0.12141 |
| 8× | 29.55 | 0.7199 | 0.01999 | 0.09048 |

Mean image metrics improved over the adjoint and CG-SENSE at each rate, while measured error was higher. Predicted standard deviation correlated weakly with absolute error. See [baseline metrics](results/v2/summary.csv), [paired volume bootstrap](results/v2/paired.csv) and [CPU timing and uncertainty diagnostics](results/v2/diagnostics.csv).

![V2 validation curves across 50 epochs with epoch 46 marked](results/v2/validation.png)

See [Kaggle runs and reproduction](KAGGLE.md) for the private experiment links, checkpoint verification and report generation instructions.

## V1 results

The filename-level holdout contained 19 volumes. Each metric averages three slices per volume and then weights volumes equally. These measurements use retrospective masks, with acceleration calculated from stored width. Subject independence and official split membership are unverified.

| Acceleration | Adjoint PSNR | CG-SENSE PSNR | UAF PSNR | UAF SSIM | UAF NMSE | UAF measured error |
|---|---:|---:|---:|---:|---:|---:|
| 4× | 28.11 | 28.55 | 31.28 | 0.7634 | 0.01544 | 0.17159 |
| 6× | 27.19 | 27.57 | 29.69 | 0.7230 | 0.02064 | 0.13335 |
| 8× | 26.76 | 27.09 | 28.71 | 0.7016 | 0.02511 | 0.10889 |

UAF-Net improved mean PSNR (dB), SSIM and NMSE relative to both baselines, with higher measured k-space error at all three accelerations. Uncertainty correlated weakly with absolute error. See [all aggregate metrics](results/v1/summary.csv) and [paired PSNR differences](results/v1/paired.csv). The single-coil Phase 1 experiment used a different measurement model. Its scores are not directly comparable.

## Train on Kaggle

1. Import [UAF_V2.ipynb](UAF_V2.ipynb) into a private Kaggle notebook.
2. Attach the [fastMRI multicoil knee dataset](https://www.kaggle.com/datasets/arafatshovon/fastmri-knee-multicoil). Use data you are authorized to access and follow its terms.
3. Select a GPU and enable file persistence for interactive sessions. Run the notebook. Outputs go to the Kaggle working directory.

The V2 configuration allows up to 50 epochs and four distinct slices per training volume per epoch, rotating through 16 central slices. The 156 training volumes yield 624 updates per epoch. Training uses AdamW, an initial learning rate of 0.0002, cosine decay, gradient clipping at 1 and mixed 4×, 6× and 8× masks. The measured consistency loss weight is 0.25, up from 0.08 in V1. The variance head still needs calibration testing.

Checkpoint selection uses 95 slices across 19 validation volumes. Each volume contributes three 4× slices, one 6× slice and one 8× slice. The objective is NMSE + 0.06 × (1 − SSIM) + 0.12 × relative measured k-space error. Early stopping requires at least 15 completed epochs and 10 epochs without improvement. The old test split stays out of model selection. Use a new independent cohort for strong generalization claims after V2 tuning.

### Recovery

The trainer atomically replaces `uaf_v2_resume.pt` every 25 optimizer steps and at epoch boundaries. This contains the current and best model weights, optimizer, learning-rate schedule, RNG states, volume manifest, epoch history and progress within the epoch. Sample order, offsets and masks are deterministic. The script retries runtime and I/O exceptions three times. It refuses mismatched split manifests or training configurations.

To continue a new session, retain the working directory or attach exactly one prior output containing the restart file. A local restart file takes priority. Re-running a completed checkpoint does not train more epochs. If validation is interrupted, the validation pass repeats. If the entire runtime disappears, only persisted or separately backed-up files can be restored. Keep private backups. An inference-only `best.pt` does not contain the optimizer.

## Local use

Use a Python 3.11 environment with the dependencies below. The synthetic test exercises the encoding operators, mid-epoch interruption and cross-session continuation. CUDA may exhibit numerical differences across runs.

```bash
python -m pip install -r requirements.txt
python test_resume.py
```

For a fully sampled multicoil HDF5 file with a matching reconstruction_rss target and your own trained checkpoint, run the following command.

```bash
python reconstruct.py scan.h5 best.pt --R 4 --offset 0 --out prediction
```

This saves a reconstruction PNG and an NPZ with prediction, target and predicted standard deviation. It also prints PSNR, SSIM, NMSE and relative measured error.

## Repository layout

| Path | Purpose |
|---|---|
| [uaf.py](uaf.py) | Multicoil operators, masks, image metrics and model |
| [train_v2.py](train_v2.py) | Restartable trainer and validation |
| [build_kaggle.py](build_kaggle.py) | Generate the notebook and private CLI payload with KAGGLE_OWNER set |
| [prepare_v2.py](prepare_v2.py) | Checkpoint verification and private evaluation script generator |
| [report_v2.py](report_v2.py) | Volume metrics, uncertainty analysis and reconstruction gallery |
| [reconstruct.py](reconstruct.py) | Single-slice reconstruction |
| [test_resume.py](test_resume.py) | Synthetic interruption and recovery test |
| [results/v2](results/v2) | V2 training curves, evaluation and uncertainty metrics |
| [reproducibility/v1](reproducibility/v1) | Earlier training, evaluation and reporting code |
| [results/v1](results/v1) | Aggregate metrics and training records |

The public source tree excludes scans, private manifests, intermediate checkpoints, generated reports with MRI images, and account-specific configuration. The local workspace keeps these under `outputs/` and `.private/`. Do not commit generated frozen scripts containing embedded model weights.
