# Developer guide

Run commands from the repository root after [installing dependencies](../README.md). Python modules at the root are shared by the local CLI and Kaggle job builders.

## Unified inference

[The CLI](../inference.py) calls [UAFNet.load()](../uaf_net.py) once and runs the frozen estimator on an HDF5 path. The default orientation average and optional single pass share weights. The RSS channel is excluded from the head inputs. See [the checkpoint guide](../outputs/README.md) for export instructions.

## Follow a comparison run

1. [compare_reconstructions.py](../compare_reconstructions.py) loads the four selected checkpoints and creates a new HDF5 output.
2. [uaf.py](../uaf.py) samples k-space, estimates sensitivities and runs the unrolled network. [sensitivity_refiner.py](../sensitivity_refiner.py) refines the complex estimate.
3. [train_baseline.py](../train_baseline.py) prepares volume features. [three_slice_baseline.py](../three_slice_baseline.py) uses adjacent slices. [five_slice_attention.py](../five_slice_attention.py) combines five slices and optionally averages four orientations.
4. [volume_eval.py](../volume_eval.py) computes metrics. [test_reconstruction.py](../tests/test_reconstruction.py) checks synthetic input and output without downloading scans.

## Work on experiments

- [Kaggle builds](../KAGGLE.md) assemble standalone scripts in .private/. Update the module lists in the builders if you add imports.
- [Training](../train_attention.py) selects checkpoints on validation volumes. Keep [held-out evaluation](../evaluate_attention.py) separate from model selection.
- [Benchmarking](../benchmark_acceleration.py) applies V5 and pretrained VarNet at three accelerations. [Results](../results/README.md) explain the cohorts.
- [Model storage](../outputs/README.md) separates selected weights, resume states and archived runs.

## Run local checks

The [tests](../tests/) use synthetic data. The V5 and V6 tests exercise generated Kaggle scripts, so build those scripts first. The builders write under `.private/` without submitting a job.

```sh
python -m tests.test_unified
python -m tests.test_reconstruction
python -m tests.test_resume
python -m kaggle_jobs.build_baseline
python -m kaggle_jobs.build_attention v6
python -m tests.test_baseline
python -m tests.test_attention
```

[Analysis modules](../analysis/) compute metrics, comparisons and model costs. [Maintenance tools](../tools/) handle checkpoint audits and packaging. Some historical audits need private Kaggle outputs. For a local integrity check run `shasum -a 256 -c MODEL_SHA256SUMS`.

## Regenerate the public reports

Run the following in order in a clean checkout. These commands rewrite tracked tables, figures, the [experiment history](../experiment-history.md) and the HTML files. Edit [the publication manuscript](../paper.md) separately. Inspect the diff before committing.

```sh
python -m analysis.analyze_attention
python -m reporting.report_attention
python -m reporting.report_heldout
python -m reporting.report_refiner
python -m reporting.render_study
```

Open [the dashboard](index.html) and [the paper](paper.html) offline. Original scan panels require private inputs and are excluded from Git. See [the earlier studies](legacy.md) for V1 and V2.
