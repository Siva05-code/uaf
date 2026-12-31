"""Assemble private Kaggle scripts without dataset identifiers in source code."""
import base64,hashlib,json,sys
from pathlib import Path
mode=sys.argv[1]
folder=Path('.private')/mode
folder.mkdir(parents=True,exist_ok=True)
source=Path('uaf.py').read_text()+'\n'
def add(name):
    return '\n'.join(x for x in Path(name+'.py').read_text().splitlines() if not x.startswith('from uaf import '))+'\n'
source+=add('volume_eval')
if mode in ('volumes','pilot','validate'):
    title='UAF V2 Full Volumes'
    b=Path('outputs/v2/best.pt').read_bytes()
    source+=f"""import hashlib,base64
payload=base64.b64decode({base64.b64encode(b)!r})
assert hashlib.sha256(payload).hexdigest()=={hashlib.sha256(b).hexdigest()!r}
evaluate(payload)
"""
if mode=='pilot':
    source=source.replace('\nevaluate(payload)\n','\n')
    title='UAF V4 Paired Pilot'
    source+=add('sensitivity_refiner')+add('train_refiner').replace("from sensitivity_refiner import Refiner, objective","")+"""
for attempt in range(3):
    try:
        run_pilot(payload)
        break
    except (RuntimeError,OSError) as exc:
        if attempt==2: raise
        print("Retry",str(exc)[:200],flush=True)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(15)
"""
if mode=='validate':
    title='UAF V4 Volume Validation'
    source=source.replace('\nevaluate(payload)\n','\n')
    source+=add('sensitivity_refiner')+add('evaluate_refiner').replace('from sensitivity_refiner import Refiner','').replace('from volume_eval import volume_metrics','')+'\nfull_validation(payload)\n'
compile(source,'job','exec')
(folder/'job.py').write_text(source)
meta=dict(id='sivakarthick0801/'+title.lower().replace(' ','-'),title=title,code_file='job.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_internet=False,dataset_sources=['arafatshovon/fastmri-knee-multicoil'],kernel_sources=[])
if mode=='validate':
    meta['kernel_sources']=['sivakarthick0801/uaf-v4-paired-pilot']
(folder/'kernel-metadata.json').write_text(json.dumps(meta))
