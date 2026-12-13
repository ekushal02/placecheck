"""Compare the original three-class decision policy on identical archived scenes."""
import csv
import statistics
import time
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from backend.rules import TARGETS, assess
from backend.tableware import tableware


def run(scenes=None, cache=Path('data/coco'), split='test'):
    folder = Path('evaluation')
    if scenes is None:
        with (folder/'manifest.csv').open() as f:
            scenes = list(csv.DictReader(f))
    assert len(set(r['id'] for r in scenes)) == len(scenes)
    output = []
    for weight, size, cutoff in [('yolov8n.pt',640,.60),('yolov8s.pt',960,.50)]:
        model = YOLO(weight)
        for idx, row in enumerate(scenes):
            path = cache / f"{int(row['id']):012d}.jpg"
            if not path.exists():
                from urllib.request import urlopen
                url = 'https://s3.amazonaws.com/images.cocodataset.org/val2017/'+path.name
                with urlopen(url, timeout=60) as response:
                    path.parent.mkdir(exist_ok=True, parents=True)
                    path.write_bytes(response.read())
            image = Image.open(path).convert('RGB')
            if idx == 0:
                tableware(model,image,False,imgsz=size)
            start = time.perf_counter()
            boxes = tableware(model,image,False,imgsz=size)
            elapsed = time.perf_counter() - start
            status, _, counts = assess(boxes,True,accepted=cutoff)
            errors = [abs(counts[k]-int(row[k])) for k in TARGETS]
            truth = 'Ready' if all(int(row[k]) == 1 for k in TARGETS) else 'Adjust'
            output.append(dict(**row,model=weight,size=size,threshold=cutoff,expected=truth,
                predicted=status,correct=int(status==truth),exact=int(not any(errors)),
                absolute_error=sum(errors),seconds=round(elapsed,5),
                **{'pred_'+k:v for k,v in counts.items()}))
        part = [r for r in output if r['model']==weight and r['split']==split]
        print(weight, {k:sum(r[k] for r in part) for k in ['correct','exact','absolute_error']},
              'review',sum(r['predicted']=='Review' for r in part),
              'ready outcomes',[r['expected'] for r in part if r['predicted']=='Ready'],
              'median',statistics.median(r['seconds'] for r in part))
    with (folder/('comparison.csv' if split=='test' else 'additional.csv')).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=output[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)


if __name__ == '__main__':
    run()
