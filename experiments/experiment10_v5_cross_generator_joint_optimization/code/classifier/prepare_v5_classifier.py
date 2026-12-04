"""Prepare fixed-grid E09 classifier inputs from NCCT and frozen V5 sCTA."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import nibabel as nib
import numpy as np
from common import CACHE, ROOT, SHARED_NCCT_CACHE, atomic_json, cases, drop_cache, ncct_path, read_json
from prepare_classifier import lineage, cache_path
from views import VERSION, physical_view, save_view
CTA_SUFFIX='_enhance.nii.gz'

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()
def source_stamp(path):
    st=path.stat(); return [st.st_size,st.st_mtime_ns]
def valid_cache(path,required):
    meta=path.with_suffix('.json')
    if not path.is_file() or not meta.is_file(): return False
    try:
        record=read_json(meta)
        return all(record.get(k)==v for k,v in required.items()) and record.get('cache_sha256')==sha256(path)
    except (OSError,ValueError,KeyError): return False
def build_case(split,row,generated_root):
    case_id=row['id']; source=ncct_path(split,case_id)
    ncct_cache=SHARED_NCCT_CACHE/split/'NCCT'/f'{case_id}.npy'
    ncct_meta=ncct_cache.with_suffix('.json')
    if not ncct_cache.is_file() or not ncct_meta.is_file():
        raise FileNotFoundError(f'missing E08 shared NCCT cache {ncct_cache}')
    ncct_record=read_json(ncct_meta)
    if ncct_record.get('protocol')!='e08-native-1p5mm-center-hu-f32-v1' or ncct_record.get('source_stamp')!=source_stamp(source):
        raise ValueError(f'shared NCCT cache protocol or source identity mismatch {case_id}')
    dest=cache_path(split,'V5',case_id)
    signature=lineage('V5',None,None)
    base={'protocol':VERSION,'source_stamp':source_stamp(source),'source_path':str(source),**signature}
    if valid_cache(dest,base): return 'SKIPPED_VALID'
    scta_path=generated_root/(case_id+CTA_SUFFIX)
    if not scta_path.is_file(): return 'WAITING'
    ncct=nib.load(str(source),mmap=True)
    scta=nib.load(str(scta_path),mmap=True)
    if len(ncct.shape)!=3 or len(scta.shape)!=3 or ncct.shape!=scta.shape or not np.allclose(ncct.affine,scta.affine,atol=1e-5,rtol=0):
        raise ValueError(f'V5 sCTA not in native NCCT grid for {case_id}')
    canonical=nib.as_closest_canonical(scta)
    spacing=canonical.header.get_zooms()[:3]
    data=np.asarray(canonical.dataobj,dtype=np.float32)
    if not np.isfinite(data).all(): raise ValueError(f'non-finite V5 sCTA in {case_id}')
    view,bounds=physical_view(data,spacing,cropped=False)
    if [list(pair) for pair in bounds]!=ncct_record['bounds_dhw']:
        raise ValueError(f'V5/NCCT physical crop mismatch for {case_id}')
    save_view(dest,view)
    payload={**base,'bounds_dhw':ncct_record['bounds_dhw'],'dtype':'float32','shape_dhw':list(view.shape),
             'cache_sha256':sha256(dest),'native_scta':str(scta_path),'native_shape_xyz':list(ncct.shape),
             'native_affine':ncct.affine.tolist(),'prior_protocol':'V5 NCCT-only TotalSegmentator 2.11.0 total/aorta/fast/2mm RAS'}
    atomic_json(dest.with_suffix('.json'),payload)
    del view,data,canonical,scta,ncct
    drop_cache(scta_path); drop_cache(source)
    return 'COMPLETE'
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',nargs='+',choices=('train','val','test'),required=True)
    parser.add_argument('--generated-root',type=Path,required=True)
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    started=time.monotonic(); records={s:cases(s) for s in args.split}; done={s:set() for s in args.split}
    while True:
        changed=0; pending=0
        for split,rows in records.items():
            for row in rows:
                case_id=row['id']
                if case_id in done[split]: continue
                state=build_case(split,row,args.generated_root)
                if state=='WAITING': pending+=1; continue
                done[split].add(case_id); changed+=1
            atomic_json(ROOT/'runs/G0_preparation'/f'v5_cache_{split}_progress.json',
                        {'status':'COMPLETE' if len(done[split])==len(rows) else 'PREPARING',
                         'split':split,'cases_complete':len(done[split]),'cases_expected':len(rows),
                         'seconds':time.monotonic()-started})
        if all(len(done[s])==len(records[s]) for s in records): break
        if not args.watch: break
        if changed==0: time.sleep(5)
    for split,rows in records.items():
        atomic_json(ROOT/'runs/G0_preparation'/f'v5_cache_{split}_summary.json',
                    {'status':'COMPLETE' if len(done[split])==len(rows) else 'PARTIAL',
                     'split':split,'cases_complete':len(done[split]),'cases_expected':len(rows),
                     'seconds':time.monotonic()-started,'protocol':VERSION,
                     'lineage':lineage('V5',None,None)})
    if any(len(done[s])!=len(records[s]) for s in records):
        print(json.dumps({'status':'WAITING','pending_cases':pending,'done':{k:len(v) for k,v in done.items()}},ensure_ascii=False),flush=True)
    else: print(json.dumps({'status':'COMPLETE','done':{k:len(v) for k,v in done.items()},'seconds':time.monotonic()-started},ensure_ascii=False),flush=True)
if __name__=='__main__': main()
