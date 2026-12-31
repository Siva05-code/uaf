"""Build a portable, inference-only distribution from an explicit allowlist."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

if __name__ == "__main__":
    files = ["inference.py", "uaf_net.py", "uaf.py", "sensitivity_refiner.py", "three_slice_baseline.py", "five_slice_attention.py",
             "train_baseline.py", "volume_eval.py", "requirements.txt",
             "outputs/final/uaf_net_final.pt", "outputs/final/SHA256SUMS"]
    with ZipFile("outputs/UAF-Net-Inference.zip", "w", ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path)
        archive.writestr("README.md", """# UAF-Net V6 inference

Use Python 3.11 from the extracted directory. Install dependencies in a virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c outputs/final/SHA256SUMS
python inference.py input.h5 output.h5 --seed 934000
```

Supply a fully sampled fastMRI multicoil knee volume with complex kspace and reconstruction_rss.
Sampling is retrospective at 4×. Use a new output path. The reconstruction dataset contains
the final four-orientation estimate in original magnitude units. Add --single to use one orientation.
The included train_baseline.py provides feature preparation. No training or other weights are required.
Keep scans and outputs private. Research use only.
""")
