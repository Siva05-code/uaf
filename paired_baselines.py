"""Paired bootstrap over volumes. Input remains local."""
import csv
from pathlib import Path

import numpy as np

rows = list(csv.DictReader(Path("outputs/v2/public/volume_metrics.csv").open()))
assert len(rows) == 171
rng = np.random.default_rng(2026)
with open("results/ablation/paired_baselines.csv", "w") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["R","comparator","metric","mean_change","lower95","upper95","positive","negative"])
    for rate in "468":
        groups = {method:{r["volume"]:r for r in rows if r["R"]==rate and r["method"]==method}
                  for method in ("UAF","adjoint","CG-SENSE")}
        ids = sorted(groups["UAF"])
        assert len(ids)==19 and all(sorted(g)==ids for g in groups.values())
        indices = rng.integers(19, size=(10000,19))
        for baseline in ("adjoint","CG-SENSE"):
            for metric in ("PSNR","SSIM","NMSE","Ek"):
                d = np.array([float(groups["UAF"][i][metric])-float(groups[baseline][i][metric]) for i in ids])
                limits = np.percentile(d[indices].mean(axis=1), [2.5,97.5])
                writer.writerow([rate,baseline,metric,*np.round([d.mean(),*limits],7),sum(d>0),sum(d<0)])
