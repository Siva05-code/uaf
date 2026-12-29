"""Short V2 warm-start study. The original V2 weights stay unchanged on disk."""

import time, csv, json, io, hashlib, base64
from pathlib import Path
import torch, numpy as np
from torch import nn
from uaf import UAF, device, verify, sample, split_files, crop, metrics, norm


def run(root, out, payload, epochs=2):
    start = time.monotonic()
    verify()
    groups = split_files(root)
    ck = torch.load(io.BytesIO(payload), map_location=device, weights_only=True)
    assert ck["epoch"] == 46
    torch.manual_seed(2026)
    model = UAF().to(device)
    model.load_state_dict(ck["weights"])
    head = nn.Sequential(
        nn.Conv2d(4, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 16, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(16, 1, 1),
    ).to(device)
    opt = torch.optim.AdamW(
        [
            dict(params=model.parameters(), lr=1e-5),
            dict(params=head.parameters(), lr=0.002),
        ],
        weight_decay=1e-4,
    )

    def predict(d, base=False):
        A, H, y, b, t, m = d
        x, _, s = model(d)
        r = A(x) - y
        if base:
            return x, r, crop(s, t)
        with torch.no_grad():
            feat = (
                torch.stack([x.abs(), b.abs(), (x - b).abs(), H(r.detach()).abs()]) * 10
            )
        v = crop(head(feat)[0].clamp(-5, 5) - 7, t)
        return x, r, v

    history = []
    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch:
            model.train()
            for i, p in enumerate(groups["train"]):
                d = sample(
                    p,
                    900000 + epoch * 1000 + i,
                    [4, 6, 4, 8][(epoch + i) % 4],
                    offset=[-5, 5][epoch - 1],
                )
                t = d[4]
                opt.zero_grad(set_to_none=True)
                x, r, v = predict(d)
                err = crop(x.abs(), t) - t
                nll = 0.5 * (v + (-v).exp() * err.detach().square()).mean()
                loss = (
                    err.abs().mean()
                    + 0.1 * err.square().mean() / t.square().mean()
                    + 0.55 * (norm(r) / norm(d[2])).square()
                )
                (loss + 0.02 * nll).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
                opt.step()
                if (i + 1) % 50 == 0:
                    print("training", epoch, i + 1, flush=True)
        model.eval()
        rows = []
        with torch.no_grad():
            for i, p in enumerate(groups["val"]):
                for j, offset in enumerate([-4, -2, 0, 2, 4]):
                    R = [4, 6, 4, 8, 4][j]
                    d = sample(p, 600000 + 10 * i + j, R, offset=offset)
                    x, r, v = predict(d, epoch == 0)
                    err = (crop(x.abs(), d[4]) - d[4]).abs()
                    sd = (v / 2).exp()
                    corr = float(
                        torch.corrcoef(torch.stack([err.flatten(), sd.flatten()]))[0, 1]
                    )
                    rows.append(
                        [
                            epoch,
                            i,
                            offset,
                            R,
                            *metrics(x, d),
                            corr,
                            float(norm(sd) / norm(err)),
                        ]
                    )
        assert np.isfinite(rows).all()
        history.extend(rows)
        with open(out / "v3metrics.csv", "w") as f:
            w = csv.writer(f)
            w.writerow("epoch volume offset R PSNR SSIM NMSE Ek corr ratio".split())
            w.writerows(history)
        ps, ss, n, e, c, q = np.mean(rows, axis=0)[4:]
        score = float(n + 0.06 * (1 - ss) + 0.12 * e)
        if epoch == 0:
            baseline = score
        if epoch and score < best:
            best = score
            torch.save(
                dict(
                    weights=model.state_dict(),
                    head=head.state_dict(),
                    epoch=epoch,
                    score=score,
                    baseline=baseline,
                ),
                out / "v3candidate.pt",
            )
        print(
            "Validation",
            epoch,
            "PSNR %.4f SSIM %.5f NMSE %.6f Ek %.6f corr %.4f ratio %.4f score %.7f"
            % (ps, ss, n, e, c, q, score),
            flush=True,
        )
    print("FINISHED", len(history), round(time.monotonic() - start), flush=True)


if __name__ == "__main__":
    # Use the V2 epoch-46 weights from the repository in a private Kaggle session.
    path = Path("outputs/v2/best.pt")
    if not path.is_file():
        matches = list(Path("/kaggle/input").rglob("best.pt"))
        if len(matches) != 1:
            raise ValueError("Attach one V2 best.pt")
        path = matches[0]
    data = path.read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == "273c774575d0ad7f9e7e3c36f9a15e5ce95e5c2765d7c759fbd11f20234efe71"
    )
    run(Path("/kaggle/input"), Path("/kaggle/working"), data)
