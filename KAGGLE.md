# Kaggle runs and reproduction

Start with the [fastMRI Knee Multicoil dataset on Kaggle](https://www.kaggle.com/datasets/arafatshovon/fastmri-knee-multicoil/data) and the [fastMRI project](https://fastmri.med.nyu.edu/). Follow the dataset provider's access and usage terms. The repository contains no patient scans. Use a private notebook for training and evaluation.

## Current V6 workflow

Use [V6 training](https://www.kaggle.com/code/sivakarthick0801/uaf-v6-five-slice/output?scriptVersionId=390068889), [held-out evaluation](https://www.kaggle.com/code/sivakarthick0801/uaf-v6-held-out/output?scriptVersionId=390080555) and the [V5 benchmark](https://www.kaggle.com/code/sivakarthick0801/uaf-v5-benchmark) as run references. These notebooks may require account access. Evaluation also uses the [additional multicoil collection](https://www.kaggle.com/datasets/arafatshovon/knee-multicoil-val).

Run from the repository root. Each command builds a local script and metadata under .private/ in the selected mode folder. Building does not submit a job.

```sh
python -m kaggle_jobs.build_attention v6
python -m kaggle_jobs.build_attention external6
```

Edit the generated kernel-metadata.json to use your account and authorized private inputs. Attach the [V4 pilot](outputs/v4/pilot_resume.pt) and [V5 weights](outputs/v5/v5_best.pt). For external6 also attach [V6 weights](outputs/v6/v6_best.pt). The V2 weights are embedded during assembly. Inspect the dataset and kernel sources before running job.py on a Kaggle GPU.

The separate command `python -m kaggle_jobs.build_attention bench6` requires the original private outputs/v2/evaluation/volumes.json to verify file separation and internet access on Kaggle for VarNet. [The coded results](results/README.md) can be analyzed without those inputs.

## Earlier experiment links

The owner's Kaggle notebooks require permission. All V2 source needed for a new run is in this repository. The private output notebook embeds recovered weights, so keep it private.

| Run | Purpose |
|---|---|
| [V2 training](https://www.kaggle.com/code/sivakarthick0801/uaf-v2-training) | Interactive Tesla T4 training. The duplicate queued submission was cancelled. The editor encountered a draft revision conflict. |
| [V2 verified outputs](https://www.kaggle.com/code/sivakarthick0801/uaf-v2-verified-outputs) | Recovered epoch 46 weights, complete epoch 50 state, history and validation chart. Downloads were checked against local file hashes. |
| [V2 final evaluation](https://www.kaggle.com/code/sivakarthick0801/uaf-v2-final-evaluation) | Frozen weights evaluated on CPU. The successful run is version 2. |
| [Data checks](https://www.kaggle.com/code/sivakarthick0801/uaf-knee-data-check) | Early baseline and training checks |
| [Component study](https://www.kaggle.com/code/sivakarthick0801/uaf-knee-validation-study) | Small exploratory ablations and noise experiments |
| [V1 GPU training](https://www.kaggle.com/code/sivakarthick0801/uaf-tuned-gpu) · [CPU pilot](https://www.kaggle.com/code/sivakarthick0801/uaf-tuned-cpu) · [V1 evaluation](https://www.kaggle.com/code/sivakarthick0801/uaf-frozen-evaluation) | Earlier experiments documented in [V1 notes](reproducibility/v1/TRAINING.md) |

## Reproduce V2

1. Import [UAF_V2.ipynb](UAF_V2.ipynb), attach the dataset and enable a GPU. Run all cells. The included notebook is standalone. To change the model, edit [uaf.py](uaf.py) and [train_backbone.py](train_backbone.py), then rebuild the notebook with the commands below.
2. Download the same run's **best.pt**, **uaf_v2_resume.pt** and **history.csv** into the local outputs/v2 directory. The repository includes the selected weights and a portable checkpoint with a split digest instead of filenames. To reproduce the recorded evaluation, skip training and use the checked-in files. If you have access to the verified outputs, you can use those instead of training. The recorded best.pt SHA-256 is `273c774575d0ad7f9e7e3c36f9a15e5ce95e5c2765d7c759fbd11f20234efe71`.
3. Generate the private evaluation script. It embeds the selected checkpoint, checks the split against the saved manifest and verifies the checkpoint digest. A different dataset version, mounting path or file list can fail this check. Investigate mismatches before evaluating.
4. Run the script in a private CPU notebook with the same dataset. Download the outputs including the log, then build the local report. The report expects the recorded split size of 19 reserved volumes.

### Commands

Use Python 3.11 with the dependencies in [requirements.txt](requirements.txt). For the optional CLI steps install and authenticate the Kaggle CLI under your own account. Run from the repository root.

```bash
export KAGGLE_OWNER=your_kaggle_username
python -m kaggle_jobs.build_kaggle
mkdir -p outputs/v2/evaluation
# After downloading the training files into outputs/v2
python -m tools.prepare_backbone
kaggle kernels push -p .private/eval_v2
kaggle kernels status "$KAGGLE_OWNER/uaf-v2-final-evaluation"
# After Kaggle reports COMPLETE
kaggle kernels output "$KAGGLE_OWNER/uaf-v2-final-evaluation" -p outputs/v2/evaluation
python -m reporting.report_backbone
```

Open outputs/v2/Final_Evaluation.html locally. The report contains private MRI images. The per-volume metrics, diagnostics, bootstrap intervals and nine panels are in outputs/v2/evaluation. The repository includes only [aggregate results](results/v2).

## Methods

The dataset snapshot contained 194 HDF5 volumes with complex k-space in slice, coil, height, width order and reconstruction_rss targets. For the flat file layout the split uses sorted filenames and seeded shuffles, reserving 19 for evaluation and 19 for validation. The evaluator averages center slices and offsets −3 and +3 within volumes. For each rate, every method uses identical undersampled measurements.

Masks retain approximately 8% of the stored width as a central calibration band. Remaining columns are sampled without replacement with exponentially decreasing probability away from the center. The code scales measurements and reference together using the zero-filled RSS peak. It estimates sensitivity maps from the calibration band and preserves phase on the native grid. Each stage uses spectral attention, a variance-gated complex correction and a single conjugate-gradient iteration. The classical CG-SENSE baseline uses 12 iterations and regularization 0.01.

PSNR and SSIM use the cropped reference peak. NMSE is squared image error divided by squared reference norm. Ek is the relative norm of the sampled complex k-space residual. Confidence intervals use 10,000 paired volume bootstrap resamples. CPU timing excludes file loading and sensitivity estimation. The uncertainty diagnostics compare predicted standard deviation with absolute error. No additional noise was injected for final evaluation.
