from pathlib import Path
import csv, statistics, json, math, base64, io
import numpy as np
from PIL import Image, ImageDraw

folder = Path("outputs/v2/evaluation")
import torch, hashlib

g = folder.parent
read = lambda p: list(csv.DictReader(p.open()))
rows = read(folder / "test.csv")
manifest = json.load(open(folder / "volumes.json"))
names = [Path(p).name for p in manifest["test"]]
assert len(names) == 19 and len(rows) == 513
resume_path = g / "uaf_v2_resume.pt"
if not resume_path.exists():
    resume_path = g / "public/uaf_v2_resume.pt"
resume = torch.load(resume_path, map_location="cpu", weights_only=True)
if "manifest" in resume:
    assert manifest == resume["manifest"]
else:
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest() == resume["manifest_sha256"]
keys = {(r["volume"], int(r["offset"]), int(r["R"]), r["method"]) for r in rows}
methods = ["adjoint", "CG-SENSE", "UAF"]
assert keys == {
    (name, j, R, m)
    for name in names
    for j in [-3, 0, 3]
    for R in [4, 6, 8]
    for m in methods
}
for r in rows:
    assert int(r["seed"]) == 750000 + int(r["R"]) * 1000 + names.index(
        r["volume"]
    ) * 10 + [-3, 0, 3].index(int(r["offset"]))
fields = ["PSNR", "SSIM", "NMSE", "Ek"]
summary = []
byvol = []
diff = []
for R in [4, 6, 8]:
    for m in methods:
        for name in names:
            rr = [
                r
                for r in rows
                if r["R"] == str(R) and r["method"] == m and r["volume"] == name
            ]
            byvol.append(
                dict(
                    R=R,
                    method=m,
                    volume=name,
                    **{k: statistics.mean(float(r[k]) for r in rr) for k in fields},
                )
            )
        a = byvol[-len(names) :]
        summary.append(
            dict(
                R=R,
                method=m,
                **{k: round(statistics.mean(r[k] for r in a), 5) for k in fields},
            )
        )
        assert all(math.isfinite(r[k]) for k in fields for r in a)
    val = lambda m: np.array(
        [r["PSNR"] for r in byvol if r["method"] == m and r["R"] == R]
    )
    d = val("UAF") - val("adjoint")
    boot = np.random.default_rng(42).choice(d, (10000, len(d))).mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    diff.append(
        dict(
            R=R,
            delta_dB=round(d.mean(), 3),
            lower=round(lo, 3),
            upper=round(hi, 3),
            wins=int((d > 0).sum()),
        )
    )
for name, values in [("summary", summary), ("volume_metrics", byvol), ("paired", diff)]:
    with (folder / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def table(rows):
    return (
        "<table><tr>"
        + "".join("<th>" + k + "</th>" for k in rows[0])
        + "</tr>"
        + "".join(
            "<tr>" + "".join("<td>" + str(v) + "</td>" for v in r.values()) + "</tr>"
            for r in rows
        )
        + "</table>"
    )


from PIL import ImageFont
from uaf import UAF

ck = torch.load(g / "best.pt", map_location="cpu", weights_only=True)
model = UAF()
model.load_state_dict(ck["weights"])
digest = hashlib.sha256((g / "best.pt").read_bytes()).hexdigest()
assert digest in (folder / "uaf-v2-final-evaluation.log").read_text()
diag = []
for R in [4, 6, 8]:
    rr = [r for r in rows if r["method"] == "UAF" and r["R"] == str(R)]
    assert all(
        np.isfinite(float(r[k])) for r in rr for k in ["corr", "ratio", "ms"] + fields
    )
    diag.append(
        dict(
            R=R,
            correlation=round(statistics.mean(float(r["corr"]) for r in rr), 4),
            SD_RMSE_ratio=round(statistics.mean(float(r["ratio"]) for r in rr), 4),
            CPU_median_ms=round(statistics.median(float(r["ms"]) for r in rr), 1),
        )
    )
with open(folder / "diagnostics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(diag[0]))
    w.writeheader()
    w.writerows(diag)
print(summary, diff, diag)


def font(size, bold=False):
    for name in (
        ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def paint(a, scale, hot=False):
    x = np.clip(a / scale, 0, 1)
    if not hot:
        return Image.fromarray((255 * x).astype("uint8")).convert("RGB")
    colors = np.array(
        [
            [8, 12, 28],
            [56, 29, 104],
            [151, 44, 112],
            [228, 86, 71],
            [252, 163, 62],
            [255, 245, 180],
        ]
    )
    rgb = np.stack(
        [np.interp(x, np.linspace(0, 1, len(c)), c) for c in colors.T], axis=-1
    )
    return Image.fromarray(rgb.astype("uint8"))


def embed(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def figure(i, R):
    d = np.load(folder / f"case{i}_{R}.npz")
    t = d["target"]
    peak = t.max()
    assert t.shape == (320, 320) and all(np.isfinite(d[k]).all() for k in d.files)
    np.testing.assert_allclose(abs(t - d["prediction"]), d["error"])
    im = Image.new("RGB", (1392, 902), "#0d1b28")
    draw = ImageDraw.Draw(im)

    def label(x, y, s, n=21, color="#edf6fc", bold=False):
        draw.text((x, y), s, font=font(n, bold), fill=color)

    label(32, 17, f"UAF-Net V2    /    {R}× acceleration", 32, bold=True)
    label(972, 25, f"Volume {i + 1:02} of 19   ·   Central slice", 22, "#83dfd1")
    for j, (key, title, method) in enumerate(
        [
            ("target", "Reference RSS", None),
            ("adjoint", "Adjoint", "adjoint"),
            ("sense", "CG-SENSE", "CG-SENSE"),
            ("prediction", "UAF-Net V2", "UAF"),
        ]
    ):
        x = 32 + j * 336
        label(x, 72, title, 23, bold=True)
        im.paste(paint(d[key], peak), (x, 108))
        if method:
            row = next(
                r
                for r in rows
                if r["volume"] == names[i]
                and r["offset"] == "0"
                and r["method"] == method
                and int(r["R"]) == R
            )
            p = 10 * np.log10(peak**2 / np.mean((d[key] - t) ** 2))
            assert abs(p - float(row["PSNR"])) < 0.001
            label(
                x,
                438,
                f"{p:.2f} dB    ·    SSIM {float(row['SSIM']):.3f}",
                19,
                "#83dfd1",
            )
        else:
            label(x, 438, "Common image scale", 19, "#83dfd1")
    for j, (key, title) in enumerate(
        [
            ("adjoint", "Adjoint error"),
            ("sense", "CG-SENSE error"),
            ("prediction", "UAF-Net error"),
            ("sd", "Predicted SD"),
        ]
    ):
        x = 32 + j * 336
        label(x, 489, title, 22, bold=True)
        a = d[key] if key == "sd" else abs(t - d[key])
        im.paste(paint(a, peak * 0.2, True), (x, 523))
    label(32, 859, "Absolute error and SD", 19)
    im.paste(paint(np.tile(np.linspace(0, 1, 300), (16, 1)), 1, True), (300, 864))
    label(273, 859, "0", 18)
    label(613, 859, "20% of reference peak or higher", 19)
    label(1037, 859, "SD is experimental", 19, "#f7cc87")
    im.save(folder / f"case{i}_{R}.png")
    return im


html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>UAF-Net V2 | Final evaluation</title>
<style>body{max-width:1140px;margin:3% auto;padding:0 3%;font:17px/1.55 system-ui;color:#142d40}h1{letter-spacing:-.04em;font-size:2.2em}h2{margin-top:2em}table{border-collapse:collapse;width:100%;font:clamp(11px,2vw,16px) system-ui;font-variant-numeric:tabular-nums}td,th{padding:9px 4px;text-align:right;border-bottom:1px solid #dae5ec}th{background:#123246;color:white}td:first-child,th:first-child{text-align:left}tr:has(td:nth-child(2):last-child){color:#097866}button{padding:9px 16px;margin:0 5px 12px 0;background:#edf4f5;border:0;border-radius:6px;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#12665f;color:white}img{width:100%;border-radius:8px}small{color:#13695e;font-weight:bold}section{padding:1em;background:#eaf6f5}</style>
<small>FASTMRI KNEE · MULTICOIL · EPOCH 46</small><h1>UAF-Net V2 reconstruction results</h1>
<p>19 reserved volumes · 57 slices · 3 acceleration factors · 513 method-level measurements. This is a retrospective evaluation on a previously examined split. Patient independence is unverified. Compare both image quality and measured error in the table below.</p>
"""
html += f"<section>At 4×, UAF-Net averaged {summary[2]['PSNR']:.2f} dB PSNR, {summary[2]['SSIM']:.4f} SSIM and {summary[2]['NMSE']:.5f} NMSE. Relative measured error was {summary[2]['Ek']:.4f} versus {summary[0]['Ek']:.4f} for the adjoint and {summary[1]['Ek']:.4f} for CG-SENSE.</section>"
html += "<h2>Reconstruction gallery</h2><p>Choose an example and acceleration. The top row uses the same intensity range across methods. The bottom row shows absolute errors and predicted standard deviation on a shared scale. Bright areas in the SD panel indicate higher predicted uncertainty.</p>"
for k, opts in [
    ("volume", [(0, "Volume 01"), (6, "Volume 07"), (12, "Volume 13")]),
    ("rate", [(4, "4×"), (6, "6×"), (8, "8×")]),
]:
    html += (
        "<div>"
        + "".join(
            f'<button data-key="{k}" data-value="{v}" aria-pressed="{str(idx == 0).lower()}">{label}</button>'
            for idx, (v, label) in enumerate(opts)
        )
        + "</div>"
    )
for i in [0, 6, 12]:
    for R in [4, 6, 8]:
        im = figure(i, R)
        html += f'<img id="v{i}r{R}" alt="Volume {i + 1} at {R}x, reconstructions, errors and uncertainty" {"" if i == 0 and R == 4 else "hidden"} src="{embed(im)}">'
html += """
<script>const state={volume:0,rate:4};document.querySelectorAll('button').forEach(b=>b.onclick=()=>{state[b.dataset.key]=b.dataset.value;document.querySelectorAll('button').forEach(t=>t.setAttribute('aria-pressed',state[t.dataset.key]==t.dataset.value));document.querySelectorAll('img[id]').forEach(i=>i.hidden=i.id!='v'+state.volume+'r'+state.rate)})</script>
<h2>Image quality and data consistency</h2><p>Higher PSNR (dB) and SSIM are better. Lower NMSE and relative measured k-space error (Ek) are better. Scores average three slices per volume and weight the 19 volumes equally.</p>"""
html += (
    table(summary)
    + "<h2>PSNR difference from the adjoint</h2><p>Paired volume bootstrap with 10,000 resamples and 95% percentile intervals. Wins count volumes with higher mean PSNR.</p>"
    + table(diff)
)
html += (
    "<h2>Uncertainty and inference</h2><p>Correlation compares predicted SD to absolute error within each image. SD_RMSE_ratio compares RMS predicted SD to observed RMSE. A ratio above one indicates overestimation. These diagnostics do not establish clinical reliability.</p>"
    + table(diag)
)
html += f"<p>{sum(p.numel() for p in model.parameters()):,} trainable parameters. Median Kaggle CPU time per forward call excludes file loading, sensitivity estimation and metrics. GPU timing was not measured.</p>"
html = html.replace("EPOCH 46", f"EPOCH {ck['epoch']}")
if (g / "validation.png").exists():
    html += '<h2>Training history</h2><img alt="Validation metrics" src="' + embed(Image.open(g / "validation.png")) + '">'
html += "<p>Central slices and offsets ±3 were sampled at nominal 4×, 6× and 8× using matched masks, with no added noise. Each model image is compared with the center-cropped RSS reference. The selected examples are the central slices of volumes 1, 7 and 13 in the saved split. For research use only.</p></html>"
(g / "Final_Evaluation.html").write_text(html)
