# Python module migration

Use the new paths for current checkouts. Historical commits, checkpoint directories, dataset keys and Kaggle job identifiers retain their original names. For a backend pinned to an earlier revision, update the source revision, imports and checksum manifest together when upgrading.

| Previous path | Current path |
|---|---|
| `analysis/analyze_v4.py` | [analysis/analyze_refiner.py](../analysis/analyze_refiner.py) |
| `analysis/analyze_v6.py` | [analysis/analyze_attention.py](../analysis/analyze_attention.py) |
| `analysis/compare_v3.py` | [analysis/compare_pilot.py](../analysis/compare_pilot.py) |
| `analysis/profile_v6.py` | [analysis/profile_inference.py](../analysis/profile_inference.py) |
| `bench6.py` | [benchmark_acceleration.py](../benchmark_acceleration.py) |
| `evaluate_v4.py` | [evaluate_refiner.py](../evaluate_refiner.py) |
| `evaluate_v6.py` | [evaluate_attention.py](../evaluate_attention.py) |
| `kaggle_jobs/build_v4.py` | [kaggle_jobs/build_refiner.py](../kaggle_jobs/build_refiner.py) |
| `kaggle_jobs/build_v5.py` | [kaggle_jobs/build_baseline.py](../kaggle_jobs/build_baseline.py) |
| `kaggle_jobs/build_v6.py` | [kaggle_jobs/build_attention.py](../kaggle_jobs/build_attention.py) |
| `reconstruct_v6.py` | [compare_reconstructions.py](../compare_reconstructions.py) |
| `reporting/report_v2.py` | [reporting/report_backbone.py](../reporting/report_backbone.py) |
| `reporting/report_v4.py` | [reporting/report_refiner.py](../reporting/report_refiner.py) |
| `reporting/report_v5.py` | [reporting/report_baseline.py](../reporting/report_baseline.py) |
| `reporting/report_v6.py` | [reporting/report_attention.py](../reporting/report_attention.py) |
| `research_v3.py` | [uncertainty_pilot.py](../uncertainty_pilot.py) |
| `tests/test_v5.py` | [tests/test_baseline.py](../tests/test_baseline.py) |
| `tests/test_v6.py` | [tests/test_attention.py](../tests/test_attention.py) |
| `tools/package_v6.py` | [tools/package_study.py](../tools/package_study.py) |
| `tools/prepare_v2.py` | [tools/prepare_backbone.py](../tools/prepare_backbone.py) |
| `tools/verify_v6.py` | [tools/verify_attention.py](../tools/verify_attention.py) |
| `train_v2.py` | [train_backbone.py](../train_backbone.py) |
| `train_v4.py` | [train_refiner.py](../train_refiner.py) |
| `train_v5.py` | [train_baseline.py](../train_baseline.py) |
| `train_v6.py` | [train_attention.py](../train_attention.py) |
| `v4.py` | [sensitivity_refiner.py](../sensitivity_refiner.py) |
| `v5.py` | [three_slice_baseline.py](../three_slice_baseline.py) |
| `v6.py` | [five_slice_attention.py](../five_slice_attention.py) |
