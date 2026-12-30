# Developer guide

Run commands from the repository root after [installing dependencies](../README.md). Python modules at the root are shared by the local CLI and Kaggle job builders.

## Unified inference

[The CLI](../inference.py) calls [UAFNet.load()](../uaf_net.py) once and runs the frozen estimator on an HDF5 path. The default orientation average and optional single pass share weights. The RSS channel is excluded from the head inputs. See [the checkpoint guide](../outputs/README.md) for export instructions.

## Follow a comparison run

1. [reconstruct_v6.py](../reconstruct_v6.py) loads the four selected checkpoints and creates a new HDF5 output.
2. [uaf.py](../uaf.py) samples k-space, estimates sensitivities and runs the unrolled network. [v4.py](../v4.py) refines the complex estimate.
3. [train_v5.py](../train_v5.py) prepares volume features. [v5.py](../v5.py) uses adjacent slices. [v6.py](../v6.py) combines five slices and optionally averages four orientations.
4. [volume_eval.py](../volume_eval.py) computes metrics. [test_reconstruction.py](../tests/test_reconstruction.py) checks synthetic input and output without downloading scans.

## Work on experiments

- [Kaggle builds](../KAGGLE.md) assemble standalone scripts in .private/. Update the module lists in the builders if you add imports.
- [Training](../train_v6.py) selects checkpoints on validation volumes. Keep [held-out evaluation](../evaluate_v6.py) separate from model selection.
- [Benchmarking](../bench6.py) applies V5 and pretrained VarNet at three accelerations. [Results](../results/README.md) explain the cohorts.
- [Model storage](../outputs/README.md) separates selected weights, resume states and archived runs.

## Run local checks

The [tests](../tests/) use synthetic data. The V5 and V6 tests exercise generated Kaggle scripts, so build those scripts first. The builders write under `.private/` without submitting a job.

```sh
python -m tests.test_unified
python -m tests.test_reconstruction
python -m tests.test_resume
python -m kaggle_jobs.build_v5
python -m kaggle_jobs.build_v6 v6
python -m tests.test_v5
python -m tests.test_v6
```

[Analysis modules](../analysis/) compute metrics, comparisons and model costs. [Maintenance tools](../tools/) handle checkpoint audits and packaging. Some historical audits need private Kaggle outputs. For a local integrity check run `shasum -a 256 -c MODEL_SHA256SUMS`.

## Regenerate the public reports

Run the following in order in a clean checkout. These commands rewrite tracked tables, figures, the paper and the HTML files. Inspect the diff before committing.

```sh
python -m analysis.analyze_v6
python -m reporting.report_v6
python -m reporting.report_heldout
python -m reporting.report_v4
python -m reporting.render_study
```

Open [the dashboard](index.html) and [the paper](paper.html) offline. Original scan panels require private inputs and are excluded from Git. See [the earlier studies](legacy.md) for V1 and V2.
