"""Verify the matched validation cohort and select by the existing V2 objective."""

import csv
from pathlib import Path
import numpy as np
import torch
from uaf import UAF

root = Path("outputs/v3")
rows = list(csv.DictReader((root / "v3metrics.csv").open()))
keys = {
    (int(r["epoch"]), int(r["volume"]), int(r["offset"]), int(r["R"])) for r in rows
}
assert len(rows) == 285 and keys == {
    (e, i, j, r)
    for e in range(3)
    for i in range(19)
    for j, r in zip([-4, -2, 0, 2, 4], [4, 6, 4, 8, 4])
}
fields = ["PSNR", "SSIM", "NMSE", "Ek", "corr", "ratio"]
summary = []
for epoch in range(3):
    for rate in ["all", "4", "6", "8"]:
        vals = np.array(
            [
                [float(r[k]) for k in fields]
                for r in rows
                if int(r["epoch"]) == epoch and rate in ["all", r["R"]]
            ]
        )
        assert np.isfinite(vals).all()
        m = dict(zip(fields, vals.mean(0)))
        score = m["NMSE"] + 0.06 * (1 - m["SSIM"]) + 0.12 * m["Ek"]
        summary.append(dict(epoch=epoch, R=rate, n=len(vals), **m, score=score))
with (root / "validation_summary.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
overall = summary[::4]
baseline = list(csv.DictReader(open("results/v2/history.csv")))[45]
for k in fields[:4]:
    assert abs(float(baseline[k]) - overall[0][k]) < 0.001
ck = torch.load(root / "v3candidate.pt", map_location="cpu", weights_only=True)
assert abs(ck["score"] - min(r["score"] for r in overall[1:])) < 1e-6
model = UAF()
model.load_state_dict(ck["weights"])
assert all(
    torch.isfinite(t).all() for t in [*ck["weights"].values(), *ck["head"].values()]
)
for r in overall:
    print({k: round(float(v), 6) for k, v in r.items() if k != "R"})
print(
    "Selected epoch (0 = original V2)", min(overall, key=lambda r: r["score"])["epoch"]
)


# Bootstrap by volume to preserve within-scan dependence.
def aggregate(epoch, metric):
    def value(r):
        if metric == "score":
            return (
                float(r["NMSE"]) + 0.06 * (1 - float(r["SSIM"])) + 0.12 * float(r["Ek"])
            )
        return float(r[metric])

    return np.array(
        [
            np.mean(
                [
                    value(r)
                    for r in rows
                    if int(r["epoch"]) == epoch and int(r["volume"]) == i
                ]
            )
            for i in range(19)
        ]
    )


pairs = []
for key in fields + ["score"]:
    delta = aggregate(ck["epoch"], key) - aggregate(0, key)
    dist = np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(1)
    lo, hi = np.quantile(dist, [0.025, 0.975])
    pairs.append(
        dict(
            metric=key,
            change=delta.mean(),
            lower=lo,
            upper=hi,
            volumes_increased=int((delta > 0).sum()),
        )
    )
with (root / "paired.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(pairs[0]))
    w.writeheader()
    w.writerows(pairs)
