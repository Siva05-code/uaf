"""Generate private Kaggle jobs with the first 16 epochs of the V2 schedule."""
from pathlib import Path
import json

for variant in ('frequency','uncertainty'):
    dest = Path('.private') / variant
    dest.mkdir(exist_ok=True, parents=True)
    core = Path('uaf.py').read_text().replace('variant = "full"', f'variant = "{variant}"')
    train = Path('train_backbone.py').read_text()
    train = '\n'.join(l for l in train.splitlines() if not l.startswith('from uaf import'))
    train = train.replace('sd = (crop(s, d[4]) / 2).exp()', 'sd = (crop(s, d[4]) / 2).exp() if s is not None else None')
    train = train.replace('norm(error).clamp_min(1e-9))]', 'norm(error).clamp_min(1e-9)) if sd is not None else 0.]')
    train = train.replace('sd_rmse_ratio=ratio,','sd_rmse_ratio=ratio if s is not None else None,')
    train = train.replace('version=2,','version=2, variant=variant,').replace('"UAF_SEGMENT", "50"', '"UAF_SEGMENT", "16"')
    source = core+'\n'+train+'\n'
    compile(source,'job.py','exec')
    (dest/'job.py').write_text(source)
    meta=dict(id='sivakarthick0801/uaf-'+variant+'-study',title='UAF '+variant.title()+' Study',code_file='job.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_internet=False,dataset_sources=['arafatshovon/fastmri-knee-multicoil'],kernel_sources=[])
    (dest/'kernel-metadata.json').write_text(json.dumps(meta))
