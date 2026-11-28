import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from metrics import binary_metrics
from models import AortaClassifier3D


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class VolumeDataset(Dataset):
    def __init__(self, cache, split, input_mode="ncct", generated_cache=None):
        if split not in {"train", "val"}:
            raise ValueError("Only train and val are allowed")
        manifest = json.loads((Path(cache) / "manifest.json").read_text())
        self.rows = [r for r in manifest["cases"] if r["split"] == split]
        if input_mode not in {"ncct", "scta", "ncct_scta"}:
            raise ValueError(f"unsupported input mode: {input_mode}")
        self.cache = Path(cache)
        self.generated_cache = Path(generated_cache) if generated_cache else None
        self.input_mode = input_mode
        if input_mode in {"scta", "ncct_scta"} and self.generated_cache is None:
            raise ValueError("--scta-cache is required for generated CTA inputs")
        self.items = []
        for r in self.rows:
            d = np.load(self.cache / f"{r['id']}.npz")
            plain = d["plain"].astype(np.float32)
            if self.input_mode == "ncct":
                x = plain[None]
            else:
                generated = np.load(self.generated_cache / f"{r['id']}.npz")
                scta = generated["scta"].astype(np.float32)
                if self.input_mode == "scta":
                    x = scta[None]
                else:
                    x = np.stack([plain, scta], 0)
            x = np.clip(x, -1000, 3000) / 2000.0 - 0.5
            self.items.append((x.astype(np.float32), float(r["label"]), r["id"]))

    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        x, y, cid = self.items[i]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32), cid


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); ys=[]; ps=[]
    for x, y, _ in loader:
        logits = model(x.to(device, non_blocking=True))
        ys.extend(y.numpy().tolist()); ps.extend(logits.float().cpu().numpy().tolist())
    prob = 1.0 / (1.0 + np.exp(-np.asarray(ps, dtype=np.float64)))
    return binary_metrics(np.array(ys), prob) , np.array(ys), prob


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cache',required=True); ap.add_argument('--out',required=True); ap.add_argument('--device',default='cuda:0'); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--batch-size',type=int,default=2); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--input-mode',choices=['ncct','scta','ncct_scta'],default='ncct'); ap.add_argument('--scta-cache',default=None); ap.add_argument('--lr',type=float,default=2e-4); ap.add_argument('--resume',default=None)
    a=ap.parse_args(); seed_all(a.seed); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    device=torch.device(a.device); train=VolumeDataset(a.cache,'train',a.input_mode,a.scta_cache); val=VolumeDataset(a.cache,'val',a.input_mode,a.scta_cache)
    tl=DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=3,pin_memory=True,persistent_workers=True)
    vl=DataLoader(val,batch_size=1,shuffle=False,num_workers=1,pin_memory=True,persistent_workers=True)
    input_channels=2 if a.input_mode=='ncct_scta' else 1
    model=AortaClassifier3D(input_channels,base=12).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4); loss_fn=nn.BCEWithLogitsLoss(); scaler=torch.amp.GradScaler('cuda',enabled=True)
    best=-1; start_epoch=1; start=time.time(); history=[]
    if a.resume:
        state=torch.load(a.resume,map_location='cpu',weights_only=False); model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler']); best=state.get('best_metric',-1); start_epoch=state['epoch']+1
    for epoch in range(start_epoch,a.epochs+1):
        model.train(); losses=[]; ep=time.time()
        for x,y,_ in tl:
            x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16): loss=loss_fn(model(x),y)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),5); scaler.step(opt); scaler.update(); losses.append(loss.item())
        m,ys,ps=evaluate(model,vl,device); rec={'epoch':epoch,'train_loss':float(np.mean(losses)),'time_sec':time.time()-ep,**m}; history.append(rec); print(json.dumps(rec),flush=True)
        improved=m['auroc']>best
        if improved: best=m['auroc']
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'args':vars(a),'metrics':m,'best_metric':best}
        torch.save(state,out/'latest.pt')
        if improved:
            torch.save(state,out/'best.pt'); np.savez(out/'val_predictions.npz',ids=np.array([r[2] for r in val.items]),y=ys,probability=ps)
    (out/'metrics.json').write_text(json.dumps({'best_auroc':best,'elapsed_sec':time.time()-start,'history':history},indent=2),encoding='utf-8')


if __name__=='__main__': main()

