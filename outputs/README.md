# Model checkpoints

For [HDF5 reconstruction](../reconstruct_v6.py), keep these paths relative to the repository root.

| Stage | File | Purpose |
|---|---|---|
| V2 | [best.pt](v2/best.pt) | Physics-based reconstruction |
| V4 | [control_epoch12.pt](v4/control_epoch12.pt) | Frozen control |
| V5 | [v5_best.pt](v5/v5_best.pt) | Three-slice baseline and V6 initialization |
| V6 | [v6_best.pt](v6/v6_best.pt) | Selected five-slice model, epoch 12 |

Run `shasum -a 256 -c MODEL_SHA256SUMS` at the repository root before loading. [The inventory](../MODEL_INDEX.csv) maps duplicate source copies to one stored file. Load only trusted checkpoints with PyTorch weights_only enabled.

Training states such as [V6 resume](v6/v6_resume.pt) include optimizer state and may represent a later epoch than the best model. The V6 training run ended at epoch 17. Historical pilot and recovery files are in [archive_models](archive_models/). The [V2 portable state](v2/public/README.md) uses a digest of the split manifest. Datasets, private manifests and scan predictions must be supplied separately.
