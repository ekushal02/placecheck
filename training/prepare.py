"""Prepare a reproducible tableware subset from COCO train2017 only."""
import json,random,zipfile,urllib.request,time
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
ROOT=Path("data/train")
ROOT.mkdir(exist_ok=True,parents=True)
url='https://s3.amazonaws.com/images.cocodataset.org/'
archive=Path('data/additional/annotations.zip')
if not archive.exists():
    archive.parent.mkdir(parents=True,exist_ok=True)
    urllib.request.urlretrieve(url+'annotations/annotations_trainval2017.zip',archive)
manifest=Path('training/manifest.json')
if not manifest.exists():
    with zipfile.ZipFile(archive) as z:
        obj=json.loads(z.read('annotations/instances_train2017.json'))
    names={c['id']:c['name'] for c in obj['categories']}
    classes=['fork','spoon','cup','bottle','knife','bowl','wine glass']
    boxes=defaultdict(list)
    for a in obj['annotations']:
        name=names[a['category_id']]
        if name in classes and not a['iscrowd']:
            boxes[a['image_id']].append([name,*a['bbox']])
    rng=random.Random(2026)
    ids=sorted(boxes)
    rng.shuffle(ids)
    chosen=[]
    for k,n in zip(classes,[220,220,150,140,100,90,80]):
        used=set(chosen)
        pool=[i for i in ids if i not in used and any(b[0]==k and b[3]*b[4]>=550 for b in boxes[i])]
        chosen.extend(pool[:n])
    rng.shuffle(chosen)
    rows=[dict(id=i,split='train' if j<700 else 'val' if j<850 else 'test',boxes=boxes[i]) for j,i in enumerate(chosen)]
    assert len(rows)==1000
    manifest.write_text(json.dumps(rows))
    del obj
rows=json.loads(manifest.read_text())
def fetch(r):
    path=ROOT/f"{r['id']:012d}.jpg"
    for attempt in range(3):
        try:
            if not path.exists():
                with urllib.request.urlopen(url+'train2017/'+path.name,timeout=22) as resp:
                    data=resp.read()
                temp=path.with_suffix('.tmp')
                temp.write_bytes(data)
                temp.replace(path)
            with Image.open(path) as im: im.verify()
            return True
        except (OSError,ValueError):
            path.unlink(missing_ok=True)
            time.sleep(1)
    return False
with ThreadPoolExecutor(18) as pool:
    ok=0
    for i,good in enumerate(pool.map(fetch,rows),1):
        ok+=good
        if i%50==0:print(i,ok,flush=True)
if ok!=len(rows):raise SystemExit('Incomplete download. Rerun prepare.py.')
