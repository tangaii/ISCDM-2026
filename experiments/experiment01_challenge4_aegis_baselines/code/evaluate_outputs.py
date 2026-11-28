import argparse,csv,json
from pathlib import Path
import nibabel as nib
import numpy as np
from metrics import binary_metrics,generation_metrics

ROOT=Path(__file__).resolve().parents[3]
EXPERIMENT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--predictions',required=True); ap.add_argument('--output',required=True); a=ap.parse_args()
    with (ROOT/'selected_cases.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f); header=next(reader); split_index=header.index('split'); rows=[]
        for values in reader:
            if values[split_index]=='val': rows.append(dict(zip(header,values)))
    lookup={r['id']:r for r in rows}
    with open(a.predictions,newline='',encoding='utf-8') as f: preds=list(csv.DictReader(f))
    if len(preds)!=len(lookup): raise ValueError(f'expected {len(lookup)} validation predictions, got {len(preds)}')
    y=[]; prob=[]; gen=[]; absent=[]
    for pred in preds:
        cid=Path(pred['case_id']).name.split('_')[0]
        if cid not in lookup: raise ValueError(f'prediction is not a validation case: {cid}')
        row=lookup[cid]; y.append(int(row['label'])); prob.append(float(pred['probability_dissection']))
        pred_path=Path(pred['synthetic_cta'])
        if not pred_path.is_absolute():
            candidates=[Path.cwd()/pred_path, EXPERIMENT/pred_path]
            pred_path=next((p for p in candidates if p.exists()), candidates[-1])
        scta=nib.as_closest_canonical(nib.load(str(pred_path))); true_path=ROOT/'训练验证'/'val'/'enhance'/f'{cid}_enhance.nii.gz'; truth=nib.as_closest_canonical(nib.load(str(true_path)))
        if scta.shape!=truth.shape or not np.allclose(scta.affine,truth.affine,atol=1e-3): raise ValueError(f'generated CTA geometry mismatch {cid}')
        m=generation_metrics(np.asarray(scta.dataobj,dtype=np.float32),np.asarray(truth.dataobj,dtype=np.float32)); gen.append(m)
    result={'classification':binary_metrics(y,prob,threshold=0.5),'generation_mean_case':{k:float(np.mean([x[k] for x in gen])) for k in gen[0]},'cases':len(y),'metric_protocol':'MAE in HU-like stored values clipped by model to [-1000,3000]; PSNR peak=4000; global volume SSIM; classification threshold=0.5'}
    Path(a.output).write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))

if __name__=='__main__': main()

