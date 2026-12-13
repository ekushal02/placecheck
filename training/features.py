"""Cache the inputs to YOLOv8s' final classification layers for economical CPU fine-tuning."""
import json, time, torch, cv2
from pathlib import Path
import numpy as np
from torchvision.ops import box_convert
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

SIZE=640
CACHE=Path('data/features')
LABELS=['bottle','wine glass','cup','fork','knife','spoon','bowl']
ROWS=slice(39,46)
def manifest():
    return json.loads(Path('training/manifest.json').read_text())

def sample(row):
    img=cv2.imread(f"data/train/{row['id']:012d}.jpg")
    h,w=img.shape[:2]
    r=min(SIZE/w,SIZE/h)
    pad=torch.tensor([(SIZE-round(r*w))//2,(SIZE-round(r*h))//2]*2)
    gt=box_convert(torch.tensor([b[1:] for b in row['boxes']],dtype=torch.float32),'xywh','xyxy')*r+pad
    labels=torch.tensor([LABELS.index(b[0]) for b in row['boxes']])
    x=LetterBox((SIZE,SIZE))(image=img)
    return torch.from_numpy(np.ascontiguousarray(x[:,:,::-1])).permute(2,0,1),(gt,labels)

def head(model):
    return [branch[-1] for branch in model.model.model[-1].cv3]

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    CACHE.mkdir(exist_ok=True)
    rows=manifest()
    assert len(set(r['id'] for r in rows))==len(rows)==1000
    y=YOLO('yolov8s.pt')
    assert [y.names[i] for i in range(39,46)]==LABELS
    y.model.eval()
    feats=[]
    def capture(module,args):
        feats.append(args[0].flatten(2).transpose(1,2))
    for layer in head(y):
        layer.register_forward_pre_hook(capture)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    y.model.to(device)
    for j in range(0,len(rows),4):
        group=rows[j:j+4]
        target=CACHE/f"{j}.pt"
        if target.exists():continue
        for row in group:
            path=Path(f"data/train/{row['id']:012d}.jpg")
            for _ in range(240):
                if path.exists():break
                time.sleep(1)
            if not path.exists(): raise RuntimeError(f'Missing {path}. Run prepare.py first.')
        batch,gt=zip(*(sample(row) for row in group))
        feats.clear()
        out=y.model(torch.stack(batch).to(device).float()/255)[0].transpose(1,2)
        boxes=box_convert(out[:,:,:4],'cxcywh','xyxy')
        scores=out[:,:,43:50]
        assert len(feats)==3
        # Keep the 128 most promising tableware proposals per stride, without consulting labels.
        saved=[]
        start=0
        for f in feats:
            end=start+f.size(1)
            idx=scores[:,start:end].amax(2).topk(128,1).indices
            ix=torch.arange(len(group),device=device)[:,None]
            saved.append((f[ix,idx].cpu().half(),boxes[ix,idx+start].cpu()))
            start=end
        assert start==out.shape[1]
        torch.save((gt,saved),target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)
        if j%40==0: print(j,device,flush=True)
if __name__=='__main__':main()
