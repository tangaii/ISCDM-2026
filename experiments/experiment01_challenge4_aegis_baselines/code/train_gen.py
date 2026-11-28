import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from models import ResidualUNet2p5D
from metrics import generation_metrics

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

class SliceDataset(Dataset):
    def __init__(self, cache, split, slices_per_case=96):
        if split not in {'train','val'}: raise ValueError('Only train and val are allowed')
        man=json.loads((Path(cache)/'manifest.json').read_text()); self.cache=Path(cache); self.rows=[r for r in man['cases'] if r['split']==split]; self.slices=[]
        for r in self.rows:
            d=np.load(self.cache/f"{r['id']}.npz"); p=d['plain'].astype(np.float32); e=d['enhance'].astype(np.float32)
            n=p.shape[0]; idx=np.linspace(0,n-1,min(slices_per_case,n)).round().astype(int)
            for z in idx: self.slices.append((r['id'],p,e,int(z)))
    def __len__(self): return len(self.slices)
    def __getitem__(self,i):
        cid,p,e,z=self.slices[i]; n=p.shape[0]; zs=[max(0,z-1),z,min(n-1,z+1)]
        x=np.stack([p[q] for q in zs],0); target=(e[z]-p[z])/4000.0
        x=np.clip(x,-1000,3000)/2000.0-0.5
        return torch.from_numpy(x[ :,None].astype(np.float32)),torch.from_numpy(target[None].astype(np.float32)),cid

@torch.no_grad()
def eval_gen(model,loader,device):
    model.eval(); mae=[]; psnr=[]; ssim=[]
    for x,t,_ in loader:
        delta=model(x.to(device,non_blocking=True)).float().cpu().numpy()[:,0]
        # model output is normalized contrast map, compare reconstructed HU.
        p=x[:,1,0].numpy()*2000+1000; pred=np.clip(p+delta*4000,-1000,3000); target=t[:,0].numpy()*4000+(x[:,1,0].numpy()*2000+1000)
        for i in range(len(pred)):
            m=generation_metrics(pred[i],target[i]); mae.append(m['mae_hu']); psnr.append(m['psnr_db']); ssim.append(m['ssim_global'])
    return {'mae_hu':float(np.mean(mae)),'psnr_db':float(np.mean(psnr)),'ssim_global':float(np.mean(ssim))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cache',required=True); ap.add_argument('--out',required=True); ap.add_argument('--device',default='cuda:1'); ap.add_argument('--epochs',type=int,default=10); ap.add_argument('--batch-size',type=int,default=16); ap.add_argument('--seed',type=int,default=0); ap.add_argument('--slices-per-case',type=int,default=96); ap.add_argument('--resume',default=None)
    a=ap.parse_args(); seed_all(a.seed); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); device=torch.device(a.device)
    tr=SliceDataset(a.cache,'train',a.slices_per_case); va=SliceDataset(a.cache,'val',a.slices_per_case); tl=DataLoader(tr,batch_size=a.batch_size,shuffle=True,num_workers=4,pin_memory=True,persistent_workers=True); vl=DataLoader(va,batch_size=a.batch_size,shuffle=False,num_workers=2,pin_memory=True,persistent_workers=True)
    model=ResidualUNet2p5D(3,base=16).to(device); opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-5); scaler=torch.amp.GradScaler('cuda'); l1=nn.SmoothL1Loss(beta=0.05); best=1e30; hist=[]; start=time.time(); start_epoch=1
    if a.resume:
        state=torch.load(a.resume,map_location='cpu',weights_only=False); model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); scaler.load_state_dict(state['scaler']); best=state.get('best_metric',1e30); start_epoch=state['epoch']+1
    for epoch in range(start_epoch,a.epochs+1):
        model.train(); ls=[]; t0=time.time()
        for x,t,_ in tl:
            x=x.to(device,non_blocking=True); t=t.to(device,non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16): loss=l1(model(x),t)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),5); scaler.step(opt); scaler.update(); ls.append(loss.item())
        m=eval_gen(model,vl,device); rec={'epoch':epoch,'train_loss':float(np.mean(ls)),'time_sec':time.time()-t0,**m}; hist.append(rec); print(json.dumps(rec),flush=True)
        improved=m['mae_hu']<best
        if improved: best=m['mae_hu']
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'args':vars(a),'metrics':m,'best_metric':best}; torch.save(state,out/'latest.pt')
        if improved: torch.save(state,out/'best.pt')
    (out/'metrics.json').write_text(json.dumps({'best_mae_hu':best,'elapsed_sec':time.time()-start,'history':hist},indent=2),encoding='utf-8')

if __name__=='__main__': main()

