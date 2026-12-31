"""Build the V6 and evaluation scripts for the original private Kaggle account."""
import sys,base64,hashlib,json
from pathlib import Path
mode=sys.argv[1]
folder=Path('.private')/mode
folder.mkdir(parents=True,exist_ok=True)
source=''
names=['uaf','volume_eval','sensitivity_refiner','three_slice_baseline','train_baseline','five_slice_attention','train_attention']
if mode=='external6':
    names+=['evaluate_attention']
if mode=='bench6':
    names+=['benchmark_acceleration']
for name in names:
    source+='\n'.join(l for l in Path(name+'.py').read_text().splitlines() if not l.startswith(tuple('from '+k+' import ' for k in names)))+'\n'
b=Path('outputs/v2/best.pt').read_bytes()
source+=f"""
import base64,gc
payload=base64.b64decode({base64.b64encode(b)!r})
assert hashlib.sha256(payload).hexdigest()=={hashlib.sha256(b).hexdigest()!r}
"""
title='UAF V6 Five Slice' if mode=='v6' else 'UAF V5 Benchmark'
if mode=='v6':
    source+="""
if __name__=='__main__':
    deadline=time.monotonic()+3.75*3600
    for attempt in range(2):
        try:
            run6(payload,deadline)
            break
        except (RuntimeError,OSError) as exc:
            if attempt or time.monotonic()>deadline-2*3600: raise
            print('Retrying',str(exc)[:180],flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        time.sleep(15)
"""
elif mode=='external6':
    title='UAF V6 Held Out'
    source+="\nif __name__=='__main__': external6(payload)\n"
else:
    ids={Path(x).name for group in json.loads(Path("outputs/v2/evaluation/volumes.json").read_text()).values() for x in group}
    assert len(ids)==194
    source+='\ntraining_names='+repr(sorted(hashlib.sha256(x.encode()).hexdigest() for x in ids))
    source+="\nif __name__=='__main__': benchmark(payload)\n"
compile(source,'job','exec')
(folder/'job.py').write_text(source)
meta=dict(id='sivakarthick0801/'+title.lower().replace(' ','-'),title=title,code_file='job.py',language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_internet=mode=='bench6',dataset_sources=['arafatshovon/fastmri-knee-multicoil','sivakarthick0801/uaf-v5-final-weights'],kernel_sources=['sivakarthick0801/uaf-v4-paired-pilot'])
if mode=='bench6':
    meta['dataset_sources'][0]='arafatshovon/knee-multicoil-val'
if mode=='external6':
    meta['dataset_sources'].append('arafatshovon/knee-multicoil-val')
    meta['kernel_sources'].append('sivakarthick0801/uaf-v6-five-slice')
(folder/'kernel-metadata.json').write_text(json.dumps(meta))
