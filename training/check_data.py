"""Verify isolation and record sample counts before interpreting the experiment."""
import json, csv, hashlib
from pathlib import Path
from collections import Counter
rows=json.loads(Path('training/manifest.json').read_text())
ids=set(r['id'] for r in rows)
assert len(ids)==len(rows)==1000
existing={int(r['id']) for file in ('manifest','additional_manifest') for r in csv.DictReader(open(f'evaluation/{file}.csv'))}
assert ids.isdisjoint(existing)
hashes={}
for r in rows:
    photo=Path(f"data/train/{r['id']:012d}.jpg")
    d=hashlib.sha256(photo.read_bytes()).hexdigest()
    if d in hashes and hashes[d]!=r['split']:
        raise ValueError('Identical photo in different folds')
    hashes[d]=r['split']
summary={}
for part in ('train','val','test'):
    group=[r for r in rows if r['split']==part]
    summary[part]=dict(images=len(group),objects=Counter(b[0] for r in group for b in r['boxes']),
        complete=sum(all(sum(b[0]==k for b in r['boxes'])==1 for k in ('cup','fork','spoon')) for r in group))
print(summary)
Path('training/data_summary.json').write_text(json.dumps(summary,indent=2))
