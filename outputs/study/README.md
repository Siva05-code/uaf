# UAF-Net study materials

Open docs/paper.html offline to read the manuscript and view the figures. The separate docs/index.html report covers the original V2 experiment. The three private reconstruction figures remain outside this archive.

## Models

Use outputs/v2/best.pt for the primary reconstruction model. Follow KAGGLE.md to attach the dataset. The two reduced models are under outputs/study. Within each folder epoch16.pt corresponds to the fixed training budget in the paper. The best.pt file follows the validation selection rule, which may select a different epoch. Set uaf.variant to the folder name before constructing uaf.UAF for reduced models. The frequency folder omits uncertainty gating and its auxiliary objective. The uncertainty folder omits frequency guidance.

## Reproducing the studies

Install requirements.txt, matplotlib and Markdown in Python. The jobs directory contains the standalone scripts used for the ablations. Run each separately in a fresh Kaggle GPU session with the fastMRI knee multicoil dataset attached. Leave prior checkpoints detached to start from scratch. Each job stops after the first 16 epochs of the 50-epoch cosine schedule. The resume state retains complete=false to allow continuation of that schedule. No continuation is needed to reproduce the comparison.

The local verification script expects original private checkpoints with full manifests. Those manifests are excluded here. Resume files contain a digest checked by the trainer. Run python -m analysis.paired_baselines and python -m reporting.render_study from the archive root to regenerate the figures and HTML using the included aggregate histories and coded volume metrics. Run shasum -a 256 -c SHA256SUMS to check listed artifacts.

## Interpretation

The ablation results use the same validation slices at epoch 16. The retrospective evaluation uses a different, previously examined split and the epoch-46 V2 model. The V3 notebook documents a separate two-epoch pilot. No clinical validation or independent external testing was performed.
