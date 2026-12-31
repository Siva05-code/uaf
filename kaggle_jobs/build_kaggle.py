"""Build an uploadable notebook and a private Kaggle script."""

import json
import os
from pathlib import Path


def build(folder, owner, slug, segment=50, previous=None):
    folder.mkdir(exist_ok=True, parents=True)
    src = (
        Path("uaf.py").read_text()
        + "\n"
        + "".join(
            line
            for line in Path("train_backbone.py").read_text().splitlines(True)
            if not line.startswith("from uaf import")
        )
    )
    compile(src, "training.py", "exec")
    script = f'import os\nos.environ["UAF_SEGMENT"]="{segment}"\n' + src
    (folder / "training.py").write_text(script)
    meta = dict(
        id=f"{owner}/{slug}",
        title=slug.replace("-", " ").title(),
        code_file="training.py",
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        dataset_sources=["arafatshovon/fastmri-knee-multicoil"],
        kernel_sources=[previous] if previous else [],
    )
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    nb = dict(
        nbformat=4,
        nbformat_minor=4,
        metadata={
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        },
        cells=[
            dict(
                cell_type="markdown",
                metadata={},
                source=[
                    "# UAF-Net V2 training\nAttach the fastMRI multicoil knee dataset and select GPU. For recovery attach one prior V2 output with uaf_v2_resume.pt."
                ],
            ),
            dict(
                cell_type="code",
                metadata={},
                execution_count=None,
                outputs=[],
                source=src.splitlines(True),
            ),
        ],
    )
    Path("UAF_V2.ipynb").write_text(json.dumps(nb, indent=1))


if __name__ == "__main__":
    build(Path(".private/jobs/start"), os.environ["KAGGLE_OWNER"], "uaf-v2-training")
