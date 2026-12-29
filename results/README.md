# Experiment results

Start with [V6 held-out results](v6/heldout.md). Mean volume PSNR gives each scan equal weight. Slice PSNR and the best individual volume answer different questions.

| Study | Scope |
|---|---|
| [V6](v6/README.md) | [Development scores](v6/validation_summary.csv), [held-out comparison](v6/heldout_summary.csv), [paired intervals](v6/heldout_paired.csv), [HDF5 test](v6/inference_test.md) |
| [V5](v5/report.md) | Adjacent slices and frozen V5 [4×](v6/benchmark_4_summary.csv), [6×](v6/benchmark_6_summary.csv) and [8×](v6/benchmark_8_summary.csv) benchmarks |
| [V4](v4/README.md) | Matched control and guided refinement |
| [V3](../outputs/v3/README.md) | Refinement pilot |
| [V1 and V2](../docs/legacy.md) | Historical training and retrospective evaluation |
| [Ablations](ablation/) | Component experiments |

Selection used 19 validation volumes. The additional 19 held-out volumes had disjoint filenames. Patient-level independence is unverified. The [single-file test](v6/inference_test.md) checks software behavior and is separate from these comparisons.
