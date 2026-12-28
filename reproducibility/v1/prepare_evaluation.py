"""Freeze the GPU-selected checkpoint and volume split in a private evaluation script."""
import json,base64,hashlib
from pathlib import Path
root=Path('outputs/v1/tuned_gpu_output')
weights=(root/'best.pt').read_bytes()
src=Path(__file__).with_name('train_uaf.py').read_text()
src=src[:src.index("start=time.monotonic()")]
src+=f"""
import io,hashlib,base64
assert manifest=={json.loads(Path('outputs/v1/tuned_gpu_output/volumes.json').read_text())!r}
payload=base64.b64decode({base64.b64encode(weights).decode()!r})
assert hashlib.sha256(payload).hexdigest()=={hashlib.sha256(weights).hexdigest()!r}
ck=torch.load(io.BytesIO(payload),map_location=device,weights_only=True)
"""
src+=Path(__file__).with_name('evaluate_frozen.py').read_text()
compile(src,'frozen','exec')
p=Path('outputs/v1/frozen_run')
p.mkdir(exist_ok=True)
(p/'frozen.py').write_text(src)
