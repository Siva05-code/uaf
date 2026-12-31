# Model checkpoints

The [unified V6 checkpoint](final/uaf_net_final.pt) is sufficient for [final inference](../inference.py). It contains the backbone, refiner and complete V6 head, including the learned core. Verify with `shasum -a 256 -c outputs/final/SHA256SUMS` from the project root. Rebuild with `python -m tools.export_final` from the selected V2, V4 and V6 files below. The export checks every tensor against the source modules.

For [historical comparisons](../compare_reconstructions.py), keep these paths relative to the repository root.

| Stage | File | Purpose |
|---|---|---|
| V2 | [best.pt](v2/best.pt) | Physics-based reconstruction |
| V4 | [control_epoch12.pt](v4/control_epoch12.pt) | Frozen control |
| V5 | [v5_best.pt](v5/v5_best.pt) | Three-slice baseline and V6 initialization |
| V6 | [v6_best.pt](v6/v6_best.pt) | Selected five-slice model, epoch 12 |

Run `shasum -a 256 -c MODEL_SHA256SUMS` at the repository root before loading. [The inventory](../MODEL_INDEX.csv) maps duplicate source copies to one stored file. Load only trusted checkpoints with PyTorch weights_only enabled.

Training states such as [V6 resume](v6/v6_resume.pt) include optimizer state and may represent a later epoch than the best model. The V6 training run ended at epoch 17. Historical pilot and recovery files are in [archive_models](archive_models/). The [V2 portable state](v2/public/README.md) uses a digest of the split manifest. Datasets, private manifests and scan predictions must be supplied separately.

Build a standalone distribution with `python -m tools.package_inference`. The resulting `outputs/UAF-Net-Inference.zip` includes only inference dependencies, one checkpoint, its checksum and setup instructions.
