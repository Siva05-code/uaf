"""Kaggle training, with deterministic task order and restartable updates."""

import csv
import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from uaf import UAF, crop, device, metrics, norm, sample, split_files, verify

CONFIG = dict(
    version=2,
    epochs=50,
    lr=2e-4,
    patience=10,
    minimum=15,
    slices=4,
    seed=42,
    dc_weight=0.25,
    variance_weight=0.003,
)
CHECKPOINT = "uaf_v2_resume.pt"


def atomic_save(state, path):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def train(root, out, config=CONFIG, segment=50, stop_at=None):
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(config["seed"])
    groups = split_files(root)
    manifest = {k: [str(p.relative_to(root)) for p in v] for k, v in groups.items()}
    (out / "volumes.json").write_text(json.dumps(manifest, indent=2))
    path = out / CHECKPOINT
    external = list(root.rglob(CHECKPOINT))
    if len(external) > 1:
        raise ValueError("Attach just the latest V2 output")
    source = path if path.exists() else next(iter(external), None)
    model = UAF().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, config["epochs"], eta_min=1e-5
    )
    state = dict(
        config=config,
        manifest=manifest,
        history=[],
        losses=[],
        best=None,
        updates=0,
        complete=False,
    )
    if source:
        state = load(source)
        if "manifest" not in state:
            digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
            if state.pop("manifest_sha256", None) != digest:
                raise ValueError("Dataset split does not match portable checkpoint")
            state["manifest"] = manifest
        if state["config"] != config or state["manifest"] != manifest:
            raise ValueError(
                "Refusing to resume with a different split or configuration"
            )
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        print("Resuming at update", state["updates"], flush=True)
    history = state["history"]

    def save():
        state.update(
            weights=model.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
        )
        atomic_save(state, path)

    def export():
        if state["best"] is not None:
            atomic_save(state["best"], out / "best.pt")
            with (out / "history.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
        (out / "progress.json").write_text(
            json.dumps(
                dict(
                    epochs=len(history),
                    updates=state["updates"],
                    complete=state["complete"],
                    best_epoch=state["best"]["epoch"] if state["best"] else None,
                )
            )
        )

    save()
    export()
    end = min(config["epochs"], len(history) + segment)
    while not state["complete"] and len(history) < end:
        epoch = len(history)
        model.train()
        tasks = []
        for i, p in enumerate(groups["train"]):
            # Four distinct slices per volume, cycling over the central 16.
            offsets = list(range(-8, 8))
            random.Random(40000 + i + 1000 * (epoch // 4)).shuffle(offsets)
            for j in range(config["slices"]):
                idx = epoch % 4 * 4 + j
                tasks.append(
                    (
                        p,
                        offsets[idx],
                        [4, 4, 6, 8][(i + j + epoch) % 4],
                        1000000 + epoch * 10000 + 4 * i + j,
                    )
                )
        random.Random(900 + epoch).shuffle(tasks)
        for p, offset, R, seed in tasks[len(state["losses"]) :]:
            d = sample(p, seed, R, offset=offset)
            opt.zero_grad(set_to_none=True)
            x, aux, _ = model(d)
            t = d[4]
            err = crop(x.abs(), t) - t
            dc = norm(d[0](x) - d[2]) / norm(d[2])
            loss = (
                err.abs().mean()
                + 0.1 * err.square().mean() / t.square().mean()
                + config["dc_weight"] * dc.square()
                + config["variance_weight"] * aux
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            state["losses"].append(float(loss.detach()))
            state["updates"] += 1
            if state["updates"] % 25 == 0 or state["updates"] == stop_at:
                save()
                export()
                print("Epoch", epoch + 1, "update", state["updates"], flush=True)
                if state["updates"] == stop_at:
                    return state
        save()
        model.eval()
        vals = []
        with torch.no_grad():
            for i, p in enumerate(groups["val"]):
                for j, offset in enumerate([-4, -2, 0, 2, 4]):
                    d = sample(
                        p, 600000 + 10 * i + j, [4, 6, 4, 8, 4][j], offset=offset
                    )
                    x, _, s = model(d)
                    error = (crop(x.abs(), d[4]) - d[4]).abs()
                    sd = (crop(s, d[4]) / 2).exp()
                    vals.append(
                        metrics(x, d) + [float(norm(sd) / norm(error).clamp_min(1e-9))]
                    )
        psnr, ssim, nmse, ek, ratio = map(float, np.mean(vals, axis=0))
        score = nmse + 0.06 * (1 - ssim) + 0.12 * ek
        if not np.isfinite(vals).all():
            raise ValueError("Non-finite validation metrics")
        row = dict(
            epoch=epoch + 1,
            lr=opt.param_groups[0]["lr"],
            n=len(tasks),
            loss=float(np.mean(state["losses"])),
            PSNR=psnr,
            SSIM=ssim,
            NMSE=nmse,
            Ek=ek,
            score=score,
            sd_rmse_ratio=ratio,
        )
        history.append(row)
        state["losses"] = []
        sched.step()
        if state["best"] is None or score < state["best"]["score"]:
            state["best"] = dict(
                epoch=epoch + 1,
                score=score,
                config=config,
                weights={
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
            )
        state["complete"] = epoch + 1 >= config["epochs"] or (
            epoch + 1 >= config["minimum"]
            and epoch + 1 - state["best"]["epoch"] >= config["patience"]
        )
        save()
        export()
        print(row, flush=True)
    return state


def run():
    root = Path("/kaggle/input")
    out = Path("/kaggle/working")
    if device != "cuda":
        raise RuntimeError("GPU required for V2 training")
    print(torch.cuda.get_device_name(), flush=True)
    verify()
    for attempt in range(4):
        try:
            train(root, out, segment=int(os.getenv("UAF_SEGMENT", "50")))
            return
        except (RuntimeError, OSError) as exc:
            if attempt == 3:
                raise
            print("Retry after", str(exc)[:300], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(15 * (attempt + 1))


if __name__ == "__main__":
    run()
