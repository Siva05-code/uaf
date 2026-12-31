"""Package shareable aggregate data, model weights, code and report without scan images."""
from pathlib import Path
import hashlib,zipfile,io,re,subprocess
files=['README.md','KAGGLE.md','paper.md','docs/index.html','docs/paper.html','requirements.txt',
       'outputs/final/uaf_net_final.pt','outputs/final/SHA256SUMS','outputs/v2/best.pt','outputs/v4/control_epoch12.pt','outputs/v5/v5_best.pt',
       'outputs/v6/v6_best.pt','outputs/v6/v6_resume.pt',
       'outputs/v2/public/volume_metrics.csv','outputs/v2/public/test.csv','outputs/v3/paired.csv',
       'outputs/v3/validation_summary.csv','UAF_V2.ipynb']
files += [str(p) for p in Path('.').glob('*.py')]
files += [str(p) for p in Path('results').glob('*/*') if p.suffix in ('.csv','.png','.json','.md')]
files += [str(p) for d in ('reporting','kaggle_jobs','analysis','tools','tests') for p in Path(d).glob('*.py')]
files += ['experiment-history.md'] + [str(p) for p in Path('publication/figures').glob('*.png')]
files=sorted(set(files))
s=Path('docs/index.html').read_text()
assert '<main>' in s and 'V6 flip average' in s and '<<article' not in s
for js in re.findall('<script>(.*?)</script>',s,re.S):
    subprocess.run(['node','--check'],input=js,text=True,check=True)
assert Path('docs/paper.html').read_text().count('data:image/png')>=2
archive='outputs/UAF_V6_Study.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in files:
        z.write(name)
    z.writestr('SHA256SUMS',''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+f+'\n' for f in files))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for n in z.namelist():
        if n.endswith('.csv'):assert b'.h5' not in z.read(n)
        if n.endswith('.pt'):
            with zipfile.ZipFile(io.BytesIO(z.read(n))) as w:
                assert all(b'.h5' not in w.read(a) for a in w.namelist() if '/data/' not in a)
print('Archive verified',len(files),'files and manifest')
