"""Run the locked comparison on all remaining COCO val2017 fork/spoon scenes."""
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image
from evaluation.compare import run

if __name__ == '__main__':
    cache = Path('data/additional')
    cache.mkdir(parents=True,exist_ok=True)
    archive = cache/'annotations.zip'
    base = 'https://s3.amazonaws.com/images.cocodataset.org/'
    if not archive.exists():
        from urllib.request import urlretrieve
        urlretrieve(base+'annotations/annotations_trainval2017.zip',archive)
    with ZipFile(archive) as z:
        dataset = json.loads(z.read('annotations/instances_val2017.json'))
    with open('evaluation/manifest.csv') as f:
        excluded = {int(r['id']) for r in csv.DictReader(f)}
    names = {r['id']: r['name'] for r in dataset['categories']}
    counts = defaultdict(Counter)
    for ann in dataset['annotations']:
        if not ann['iscrowd']:
            counts[ann['image_id']][names[ann['category_id']]] += 1
    scenes = [dict(id=i,split='additional',cup=c['cup'],fork=c['fork'],spoon=c['spoon'],visible=1)
              for i,c in sorted(counts.items()) if i not in excluded and (c['fork'] or c['spoon'])]
    def fetch(scene):
        path = cache / f"{scene['id']:012d}.jpg"
        for attempt in range(2):
            try:
                if not path.exists():
                    with urlopen(base+'val2017/'+path.name, timeout=15) as r:
                        path.write_bytes(r.read())
                with Image.open(path) as im:
                    im.verify()
                return True
            except OSError:
                path.unlink(missing_ok=True)
        return False
    print('Eligible',len(scenes),flush=True)
    with ThreadPoolExecutor(10) as pool:
        available = list(pool.map(fetch,scenes))
    with open('evaluation/additional_manifest.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=[*scenes[0],'available'],lineterminator='\n')
        w.writeheader()
        for row,ok in zip(scenes,available):
            w.writerow(dict(**row,available=ok))
    usable=[r for r,ok in zip(scenes,available) if ok]
    print('Readable',len(usable),flush=True)
    if usable:
        run(usable,cache,'additional')
