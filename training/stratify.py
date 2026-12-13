"""Distribute rare 1/1/1 scenes across splits before fitting any weights."""
from pathlib import Path
import json
p=Path("training/manifest.json")
rows=json.loads(p.read_text())
def complete(r):
    return all(sum(b[0]==c for b in r['boxes'])==1 for c in ('cup','fork','spoon'))
for dest,quota in [('test',3),('val',2)]:
    while sum(complete(r) and r['split']==dest for r in rows)<quota:
        a=next(r for r in rows if r['split']=='train' and complete(r))
        b=next(r for r in rows if r['split']==dest and not complete(r))
        a['split'],b['split']=dest,'train'
p.write_text(json.dumps(rows))
