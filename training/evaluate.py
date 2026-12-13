"""Run saved weights via Ultralytics predict on the same images with identical NMS."""
import csv, time, statistics, torch, json
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from training.features import manifest, LABELS
from training.fit import measure
from torchvision.ops import box_convert
from backend.rules import TARGETS,assess,Detection

def write(file,rows):
    with open(file,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def test(weights):
    model=YOLO(weights)
    args=dict(imgsz=640,conf=.01,iou=.70,verbose=False)
    def samples():
        for row in manifest():
            if row['split']!='test':continue
            path=Path(f"data/train/{row['id']:012d}.jpg")
            if not path.exists():
                raise RuntimeError('Run training/prepare.py first.')
            image=Image.open(path).convert('RGB')
            if not times:model.predict(image,**args)
            start=time.perf_counter()
            r=model.predict(image,**args)[0].boxes.cpu()
            times.append(time.perf_counter()-start)
            mask=(r.cls>=39)&(r.cls<=45)
            gt=box_convert(torch.tensor([b[1:] for b in row['boxes']],dtype=torch.float32),'xywh','xyxy')
            truth=torch.tensor([LABELS.index(b[0]) for b in row['boxes']])
            yield row['id'],r.xyxy[mask],r.cls[mask].long()-39,r.conf[mask],gt,truth
    times=[]
    stats,rows=measure(samples())
    assert len(rows)==150
    stats=dict(model=weights,**stats,seconds=statistics.median(times))
    print(stats,flush=True)
    return stats,[dict(model=weights,**r) for r in rows]

def external():
    inputs=[]
    for file,folder in [('manifest','coco'),('additional_manifest','additional')]:
        for row in csv.DictReader(open('evaluation/'+file+'.csv')):
            if row['split']=='dev':continue
            path=Path(f"data/{folder}/{int(row['id']):012d}.jpg")
            if not path.exists():raise RuntimeError("Run evaluation/compare.py and evaluation/additional.py first.")
            inputs.append((row,path))
    assert len(inputs)==259
    assert not {int(row['id']) for row,_ in inputs}&{r['id'] for r in manifest()}
    output=[]
    for weights,size,threshold in [('placecheck_s.pt',640,.60),('yolov8s.pt',640,.60)]:
        model=YOLO(weights)
        for row,path in inputs:
            image=Image.open(path).convert('RGB')
            result=model.predict(image,conf=.25,imgsz=size,verbose=False)[0]
            detections=[Detection(result.names[int(b.cls.item())],b.conf.item(),tuple(b.xyxy[0].tolist())) for b in result.boxes]
            status,_,counts=assess(detections,True,accepted=threshold)
            expected='Ready' if all(int(row[k])==1 for k in TARGETS) else 'Adjust'
            output.append(dict(model=weights,split=row['split'],id=row['id'],expected=expected,predicted=status,
                    correct=int(status==expected),exact=int(all(int(row[k])==counts[k] for k in TARGETS)),
                    **{'pred_'+k:v for k,v in counts.items()}))
        for part in ['test','additional']:
            subset=[r for r in output if r['model']==weights and r['split']==part]
            print(weights,part,sum(r['correct'] for r in subset),sum(r['exact'] for r in subset),
                  sum(r['predicted']=='Ready' and r['expected']!='Ready' for r in subset),flush=True)
        write('training/external.csv',output)

if __name__=='__main__':
    torch.set_num_threads(4)
    metrics,detail=[],[]
    for name in ['placecheck_s.pt','yolov8s.pt','yolov8n.pt']:
        s,r=test(name)
        metrics.append(s)
        detail.extend(r)
        write('training/metrics.csv',metrics)
        write('training/per_image.csv',detail)
    external()
