import csv, json, collections, hashlib
from pathlib import Path
import nibabel as nib
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parents[1]/'runs'/'data_audit.json'

def main():
    with (ROOT/'selected_cases.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f); header=next(reader); split_index=header.index('split'); rows=[]
        for values in reader:
            split=values[split_index]
            if split in {'train','val'}: rows.append(dict(zip(header,values)))
    ids=[r['id'] for r in rows]
    assert len(ids)==200 and len(set(ids))==200
    groups={s:{r['patient_group'] for r in rows if r['split']==s} for s in ('train','val')}
    assert not groups['train'] & groups['val']
    checks=[]; errors=[]; ranges=[]
    for r in rows:
        cid,split=r['id'],r['split']
        p=ROOT/'训练验证'/split/'plain'/f'{cid}_plain_0000.nii.gz'
        e=ROOT/'训练验证'/split/'enhance'/f'{cid}_enhance.nii.gz'
        if not p.is_file() or not e.is_file(): errors.append(f'missing pair {cid}'); continue
        try:
            # Header-only loading avoids decompressing each source twice. The cache
            # builder performs full payload reads and catches truncation/CRC errors.
            pi=nib.load(str(p)); ei=nib.load(str(e))
            if pi.shape!=ei.shape or not np.allclose(pi.affine,ei.affine,atol=1e-3): errors.append(f'geometry mismatch {cid}')
            if pi.header.get_data_dtype()!=np.dtype('int16') or ei.header.get_data_dtype()!=np.dtype('int16'): errors.append(f'dtype {cid}')
            if not np.isfinite(np.asarray(pi.affine)).all() or not np.isfinite(np.asarray(ei.affine)).all(): errors.append(f'affine nonfinite {cid}')
            checks.append({'id':cid,'split':split,'label':int(r['label']),'shape':list(pi.shape),'spacing':list(map(float,pi.header.get_zooms()[:3])),'orientation':nib.aff2axcodes(pi.affine),'plain_slope':float(pi.dataobj.slope),'plain_inter':float(pi.dataobj.inter),'affine_sha256':hashlib.sha256(pi.affine.tobytes()).hexdigest()})
        except Exception as ex: errors.append(f'read error {cid}: {ex!r}')
    devices={}
    for split in ('train','val'):
        devices[split]={k:dict(collections.Counter(r[k] for r in rows if r['split']==split)) for k in ('equipment','label')}
    out={'scope':'train,val only','cases':len(rows),'unique_ids':len(set(ids)),'patient_group_overlap':sorted(groups['train']&groups['val']),'files_checked':len(checks)*2,'errors':errors,'devices_and_labels':devices,'header_sample':checks[:4]}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'cases':len(rows),'files_checked':len(checks)*2,'errors':len(errors),'out':str(OUT)},ensure_ascii=False))
    if errors: raise SystemExit(1)

if __name__=='__main__': main()

