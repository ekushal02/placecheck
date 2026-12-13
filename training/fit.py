"""Learn seven output channels for each of the three YOLOv8s detection scales."""
from pathlib import Path
from collections import Counter
import json,csv
import torch
import torch.nn.functional as F
from torchvision.ops import box_iou,batched_nms
from ultralytics import YOLO
from training.features import CACHE,manifest,LABELS,ROWS,head
from backend.rules import Detection,assess,TARGETS

def dataset(split):
    data=[]
    rows=manifest()
    for j in range(0,len(rows),4):
        if not any(r['split']==split for r in rows[j:j+4]):continue
        gt,features=torch.load(CACHE/f'{j}.pt',map_location='cpu',weights_only=True)
        for i,r in enumerate(rows[j:j+4]):
            if r['split']!=split:continue
            x=torch.stack([f[i] for f,b in features]).float()
            boxes=torch.cat([b[i] for f,b in features])
            true,labels=gt[i]
            iou=box_iou(boxes,true)
            q=torch.zeros((len(boxes),len(LABELS)))
            for k in labels.unique():
                q[:,k]=iou[:,labels==k].amax(1)
            data.append((r['id'],x,boxes,true,labels,q))
    return data

def init(model):
    return torch.stack([torch.cat([l.weight[ROWS,:,0,0],l.bias[ROWS,None]],1) for l in head(model)]).detach()

def logits(x,w):
    return torch.einsum('bsnc,skc->bsnk',x,w[:,:,:-1])+w[:,None,:,-1]

def ap50(results,n):
    if not results or not n:return 0.
    tp=0
    p=[]
    for rank,(_,correct) in enumerate(sorted(results,key=lambda t:-t[0]),1):
        tp+=int(correct)
        if correct:p.append(tp/rank)
    for i in range(len(p)-2,-1,-1):p[i]=max(p[i],p[i+1])
    return sum(p)/n

def measure(samples):
    found=[[] for k in LABELS]
    total=Counter()
    rows=[]
    for identity,boxes,labels,scores,true,truth in samples:
        total.update(truth.tolist())
        matched=set()
        ious=box_iou(boxes,true)
        det=[]
        for i in scores.argsort(descending=True).tolist():
            k=int(labels[i])
            possible=[j for j,c in enumerate(truth.tolist()) if c==k and j not in matched and ious[i,j]>=.50]
            if possible:matched.add(max(possible,key=lambda j:float(ious[i,j])))
            found[k].append((float(scores[i]),bool(possible)))
            if scores[i]>=.25:
                det.append(Detection(LABELS[k],float(scores[i]),tuple(boxes[i].tolist())))
        counts={k:int((truth==LABELS.index(k)).sum()) for k in TARGETS}
        status,_,pred=assess(det,True)
        expected='Ready' if all(v==1 for v in counts.values()) else 'Adjust'
        rows.append(dict(id=identity,**counts,**{'pred_'+k:v for k,v in pred.items()},
                         expected=expected,predicted=status,correct=int(expected==status),exact=int(pred==counts),
                         err=sum(abs(pred[k]-counts[k]) for k in TARGETS)))
    aps=[ap50(v,total[i]) for i,v in enumerate(found)]
    tp=sum(ok for v in found for score,ok in v if score>=.60)
    n=sum(score>=.60 for v in found for score,_ in v)
    stats=dict(map50=sum(aps)/7,precision60=tp/max(n,1),recall60=tp/max(1,sum(total.values())),
               correct=sum(r['correct'] for r in rows),exact=sum(r['exact'] for r in rows),
               false_ready=sum(r['predicted']=='Ready' and r['expected']!='Ready' for r in rows),
               ready=sum(r['predicted']=='Ready' for r in rows),review=sum(r['predicted']=='Review' for r in rows),
               error=sum(r['err'] for r in rows),**dict(zip(LABELS,aps)))
    return stats,rows

@torch.no_grad()
def validation(data,w):
    probs=logits(torch.stack([r[1] for r in data]),w).sigmoid().flatten(1,2)
    def samples():
        for (identity,x,b,true,labels,q),p in zip(data,probs):
            scores,k=p.max(1)
            sel=scores>=.01
            keep=batched_nms(b[sel],scores[sel],k[sel],.7)[:300]
            yield identity,b[sel][keep],k[sel][keep],scores[sel][keep],true,labels
    return measure(samples())[0]

def fit():
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    base=YOLO('yolov8s.pt')
    w0=init(base)
    w=torch.nn.Parameter(w0.clone())
    opt=torch.optim.AdamW([w],lr=.00015,weight_decay=0.)
    train=dataset('train')
    val=dataset('val')
    assert len(train)==700 and len(val)==150
    X=torch.stack([r[1] for r in train])
    overlaps=torch.stack([r[-1] for r in train]).reshape(len(train),3,128,7)
    # Encourage confident labels for well-localized boxes. Anchor uncertain proposals to the original network.
    teacher=logits(X,w0).sigmoid()
    quality=((overlaps-.35)/.40).clamp(0,1)
    target=.20*quality+.80*teacher
    weight=torch.ones_like(target)
    best=-1.
    log=[]
    for epoch in range(11):
        losses=[]
        if epoch:
            for batch in torch.randperm(len(train)).split(20):
                pred=logits(X[batch],w)
                loss=(F.binary_cross_entropy_with_logits(pred,target[batch],reduction='none')*weight[batch]).mean()
                loss+=.05*(w-w0).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
        stats=validation(val,w)
        log.append(dict(epoch=epoch,loss=sum(losses)/len(losses) if losses else '',**stats))
        print(epoch, {k:round(stats[k],4) for k in list(stats)[:9]},flush=True)
        if epoch>0 and stats["precision60"] >= .80 and stats['map50']>best:
            best=stats['map50']
            best_w=w.detach().clone()
            best_epoch=epoch
    with open('training/epochs.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=log[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(log)
    with torch.no_grad():
        for layer,new in zip(head(base),best_w):
            layer.weight[ROWS,:,0,0].copy_(new[:,:-1])
            layer.bias[ROWS].copy_(new[:,-1])
    base.save('placecheck_s.pt')
    print('Selected epoch',best_epoch,'changed weights',int((best_w!=w0).sum()),flush=True)
    Path('training/selected.json').write_text(json.dumps(log[best_epoch],indent=2))
if __name__=='__main__':fit()
