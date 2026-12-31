"""Build the V5 Kaggle job with frozen V2 and the V4 pilot as an input."""
from pathlib import Path
import json,hashlib,base64
folder=Path('.private/v5')
folder.mkdir(exist_ok=True,parents=True)
source=''
for name in ['uaf','volume_eval','sensitivity_refiner','three_slice_baseline','train_baseline']:
    source+='\n'.join(line for line in Path(name+'.py').read_text().splitlines()
                       if not line.startswith(('from uaf import','from sensitivity_refiner import','from three_slice_baseline import','from volume_eval import')))+'\n'
b=Path('outputs/v2/best.pt').read_bytes()
source+=f"""
import base64,gc
payload=base64.b64decode({base64.b64encode(b)!r})
assert hashlib.sha256(payload).hexdigest()=={hashlib.sha256(b).hexdigest()!r}
"""
source+="""
if __name__=='__main__':
    deadline=time.monotonic()+8.5*3600
    for attempt in range(2):
        try:
            train_v5(payload,limit_hours=(deadline-time.monotonic())/3600)
            break
        except (RuntimeError,OSError) as exc:
            if attempt or time.monotonic()>deadline-2*3600:
                raise
            print('Retrying',str(exc)[:250],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(20)
"""
compile(source,'job','exec')
(folder/'job.py').write_text(source)
meta=dict(id='sivakarthick0801/uaf-v5-multislice',title='UAF V5 Multislice',code_file='job.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_internet=False,dataset_sources=['arafatshovon/fastmri-knee-multicoil'],kernel_sources=['sivakarthick0801/uaf-v4-paired-pilot'])
(folder/'kernel-metadata.json').write_text(json.dumps(meta))
