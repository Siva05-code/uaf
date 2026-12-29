"""Multicoil encoding, data pipeline and UAF-Net reconstruction."""

import random

import h5py
import numpy as np
import torch
from skimage.metrics import structural_similarity
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"


def split_files(root):
    files = sorted(p for p in root.rglob("*.h5") if "fastmri-knee-multicoil" in p.parts)
    assert len(files) >= 3, "Attach fastmri-knee-multicoil and verify root"
    assert len(set(p.name for p in files)) == len(files)

    def partition(p):
        return next(
            (
                s
                for s in ["test", "val", "train"]
                if any(d.lower() in (s, "multicoil_" + s) for d in p.parts)
            ),
            None,
        )

    groups = {
        s: [p for p in files if partition(p) == s]
        for s in ["train", "val", "test", None]
    }
    pool = groups.pop(None)
    if pool:
        assert len(pool) == len(files), "Review mixed split labels"
        groups["train"] = pool
    for split in ["test", "val"]:
        if not groups[split]:
            pool = groups["train"]
            random.Random(42 if split == "test" else 43).shuffle(pool)
            n = max(1, len(pool) // (10 if split == "test" else 9))
            groups[split], groups["train"] = pool[:n], pool[n:]
    assert all(groups.values())
    return groups


def transform(x, inverse=False):
    dims = (-2, -1)
    fn = torch.fft.ifft2 if inverse else torch.fft.fft2
    return torch.fft.fftshift(
        fn(torch.fft.ifftshift(x, dim=dims), norm="ortho"), dim=dims
    )


def operators(s, m):
    def A(x):
        return m * transform(s * x)

    def AH(y):
        return (s.conj() * transform(m * y, True)).sum(0)

    return A, AH


def dot(x, y):
    return (x.conj() * y).sum()


def norm(x):
    return torch.linalg.vector_norm(x)


def cg(A, AH, b, z, mu, steps):
    x = z
    r = b - AH(A(x))
    p = r
    rr = dot(r, r).real
    for _ in range(steps):
        q = AH(A(p)) + mu * p
        alpha = rr / dot(p, q).real.clamp_min(1e-20)
        x = x + alpha * p
        r = r - alpha * q
        new = dot(r, r).real
        p = r + new / rr.clamp_min(1e-20) * p
        rr = new
    return x


def verify():
    s = torch.randn(4, 65, 64, dtype=torch.complex64, device=device)
    s = s / s.norm(dim=0)
    x = torch.randn_like(s[0])
    y = torch.randn_like(s)
    A, AH = operators(s, torch.arange(64, device=device) % 3 == 0)
    torch.testing.assert_close(transform(transform(x), True), x)
    torch.testing.assert_close(dot(A(x), y), dot(x, AH(y)), rtol=2e-5, atol=1e-4)
    b = AH(A(x))
    fit = cg(A, AH, b, torch.zeros_like(x), 0.001, 12)
    assert norm(A(fit) - A(x)) < norm(A(x)) * 0.1
    F, H = operators(s, 1)
    torch.testing.assert_close(H(F(x)), x)
    print("Physics checks passed")


# %% 3 · Check full RSS against the reference before retrospective masking
def crop(x, t):
    h, w = t.shape
    i, j = (x.shape[-2] - h) // 2, (x.shape[-1] - w) // 2
    assert min(i, j) >= 0
    return x[..., i : i + h, j : j + w]


def sample(path, seed, R=4, snr=None, offset=0, *, details=False):
    with h5py.File(path) as f:
        k = f["kspace"]
        assert k.ndim == 4 and k.shape[1] > 1 and k.dtype.kind == "c"
        assert "mask" not in f and "reconstruction_rss" in f, path
        i = len(k) // 2 + offset
        assert 0 <= i < len(k), (path, offset)
        t = torch.as_tensor(
            f["reconstruction_rss"][i], device=device, dtype=torch.float32
        )
        k = torch.as_tensor(k[i], device=device, dtype=torch.complex64)
    rss = transform(k, True).norm(dim=0)
    mismatch = norm(crop(rss, t) - t) / norm(t)
    assert mismatch < 0.005, (path, float(mismatch))
    w = k.size(-1)
    a = round(0.08 * w)
    cols = np.arange(w)
    acs = abs(cols - (w // 2 - a // 2 + (a - 1) / 2)) <= (a - 1) / 2
    weights = (~acs) * np.exp(-4 * abs(cols - w // 2) / w)
    chosen = np.random.default_rng(seed).choice(
        w, round(w / R) - a, replace=False, p=weights / weights.sum()
    )
    mask = acs.copy()
    mask[chosen] = True
    m = torch.tensor(mask, device=device)
    y = k * m
    if snr is not None:
        g = torch.Generator(device=device).manual_seed(seed + 900000)
        noise = torch.randn(y.shape, dtype=y.dtype, device=device, generator=g) * m
        y = y + noise * (norm(y) / norm(noise)) * 10 ** (-snr / 20)
    scale = transform(y, True).norm(dim=0).amax().clamp_min(1e-12)
    y = y / scale
    low = transform(y * torch.tensor(acs, device=device), True)
    s = low / low.norm(dim=0).clamp_min(1e-8)
    A, AH = operators(s, m)
    data = A, AH, y, AH(y), t / scale, m
    return (data, scale, s) if details else data


def metrics(x, data):
    A, _, y, _, t, _ = data
    u = crop(x.abs(), t)
    e = (u - t).square()
    peak = t.max()
    return [
        float(10 * torch.log10(peak.square() / e.mean())),
        float(
            structural_similarity(
                t.cpu().numpy(), u.cpu().numpy(), data_range=float(peak)
            )
        ),
        float(e.sum() / t.square().sum()),
        float(norm(A(x) - y) / norm(y)),
    ]


variant = "full"
K = 4
steps = 1


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.freq = variant in ("frequency", "full")
        self.unc = variant in ("uncertainty", "full")
        if self.freq:
            self.att = nn.Sequential(
                nn.Conv2d(5, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 1), nn.Sigmoid()
            )
        self.net = nn.Sequential(
            nn.Conv2d(4 if self.freq else 2, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 3 if self.unc else 2, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_mu = nn.Parameter(torch.tensor(-0.69314718))

    def forward(self, x, m):
        features = [x.real, x.imag]
        if self.freq:
            f = transform(x)
            h, w = x.shape
            r = torch.hypot(
                (torch.arange(h, device=device)[:, None] - h // 2) / h,
                (torch.arange(w, device=device) - w // 2) / w,
            )
            bands = torch.stack(
                [
                    f.abs().log1p(),
                    m.expand_as(r),
                    r < 0.12,
                    (r >= 0.12) & (r < 0.3),
                    r >= 0.3,
                ]
            )
            guide = transform(f * self.att(bands)[0] * (~m), True)
            features.extend([guide.real, guide.imag])
        a = self.net(torch.stack(features))
        s = a[2].clamp(-5, 5) - 6.5 if self.unc else None
        gate = torch.sigmoid(-s - 5.5) if self.unc else 1.0
        return x + gate * torch.complex(a[0], a[1]), s


class UAF(nn.Module):
    def __init__(self):
        super().__init__()
        self.use_dc = variant != "no_dc"
        self.blocks = nn.ModuleList(Block() for _ in range(K))

    def forward(self, data):
        A, H, y, b, t, m = data
        x = b
        aux = 0.0
        for block in self.blocks:
            z, s = block(x, m)
            x = cg(A, H, b, z, block.log_mu.exp(), steps) if self.use_dc else z
            if s is not None:
                v = crop(s, t)
                aux = (
                    aux
                    + 0.5
                    * (v + (-v).exp() * (crop(x.abs(), t) - t).detach().square()).mean()
                    / K
                )
        return x, aux, s
