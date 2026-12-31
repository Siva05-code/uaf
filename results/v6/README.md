# V6 results and reproduction

Start with docs/index.html for volume-level comparisons and docs/paper.html for the manuscript. The version saved on Kaggle is [V6 Version 2](https://www.kaggle.com/code/sivakarthick0801/uaf-v6-five-slice/output?scriptVersionId=390068889). The [held-out Quick Save](https://www.kaggle.com/code/sivakarthick0801/uaf-v6-held-out/output?scriptVersionId=390080555) contains the 711-slice results and three examples. The [V5 benchmark](https://www.kaggle.com/code/sivakarthick0801/uaf-v5-benchmark) covers three accelerations. Private Kaggle outputs require account access.

## Data and model selection

The 19 original validation volumes were used to select epoch 12. Treat these as development results. The additional knee multicoil collection uses a separate filename list. The first 19 files after shuffling sorted paths with seed 20261229 define the held-out evaluation. This does not establish patient-level separation. The V5 and V6 models use the same input scale, estimated per volume from undersampled data.

## Checkpoints

Use outputs/v2/best.pt followed by outputs/v4/control_epoch12.pt to build inputs. V5 uses outputs/v5/v5_best.pt. V6 loads V5 for initialization and then outputs/v6/v6_best.pt for inference. The resume file contains training state at epoch 17. Flip averaging runs the V6 head four times on the same cached features. The raw uncertainty diagnostic estimates disagreement between orientations and is not a clinical confidence score.

## Reproduction

Install requirements.txt, matplotlib and Markdown. The official pretrained VarNet benchmark additionally uses fastmri 0.3.0. See kaggle_jobs/build_attention.py for private data and notebook source dependencies. Use the v6, bench6 and external6 modes to assemble separate jobs. The benchmark requires the original ordered volume manifest under outputs/v2/evaluation to check filename disjointness. It is excluded from distribution. Set account-specific sources in the metadata before submission. For the original checkpoint audit, place the saved Kaggle outputs in .private/saved6 and run `python -m tools.verify_attention`.

Run `python -m analysis.analyze_attention` to compute volume-weighted means and paired bootstrap intervals from the included coded CSVs. Follow the [reporting commands](../../docs/README.md) to render the dashboard and manuscript. Private scan panels are generated locally only when the original arrays are present. The archive excludes scans, raw k-space, original filenames, credentials and individual reconstruction panels.
