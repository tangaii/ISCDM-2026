import argparse
import csv
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import zoom

from models import AortaClassifier3D, ResidualUNet2p5D


def norm(x):
    return np.clip(x, -1000, 3000).astype(np.float32)


def scale_to(x, shape):
    return zoom(x, [shape[i] / x.shape[i] for i in range(3)], order=1, mode="nearest", prefilter=False).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="NCCT NIfTI file or directory")
    ap.add_argument("--generator", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--classifier-mode", choices=["ncct", "scta", "fusion"], default="ncct")
    ap.add_argument("--output", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shape", default="96,128,128")
    ap.add_argument("--slice-batch-size", type=int, default=8)
    a = ap.parse_args()
    shape = tuple(int(v) for v in a.shape.split(",")); device = torch.device(a.device)
    gen_state = torch.load(a.generator, map_location="cpu", weights_only=False)
    cls_state = torch.load(a.classifier, map_location="cpu", weights_only=False)
    gen = ResidualUNet2p5D(3, base=16).to(device); gen.load_state_dict(gen_state["model"]); gen.eval()
    classifier_channels = 2 if a.classifier_mode == "fusion" else 1
    cls = AortaClassifier3D(classifier_channels, base=12).to(device); cls.load_state_dict(cls_state["model"]); cls.eval()
    src = Path(a.input); paths = [src] if src.is_file() else sorted(src.glob("*.nii*"))
    if not paths: raise FileNotFoundError(f"no NIfTI files under {src}")
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True); rows=[]
    for path in paths:
        t0=time.time(); original=nib.load(str(path)); canonical=nib.as_closest_canonical(original)
        plain=np.asarray(canonical.dataobj,dtype=np.float32); orig_shape=plain.shape
        # Work in Z,Y,X for slice context, then transpose back before saving.
        p=scale_to(norm(plain),(shape[2],shape[1],shape[0])).transpose(2,1,0)
        norm_p=np.clip(p,-1000,3000)/2000.0-0.5
        # Full-volume sCTA inference uses only the NCCT and the neighboring slices.
        pad=np.pad(norm_p,((1,1),(0,0),(0,0)),mode="edge")
        delta=np.empty_like(p,dtype=np.float32)
        with torch.inference_mode():
            contexts=np.stack([pad[z:z+3] for z in range(shape[0])],axis=0)[:,:,None]
            for start in range(0,shape[0],a.slice_batch_size):
                end=min(start+a.slice_batch_size,shape[0])
                x=torch.from_numpy(contexts[start:end].astype(np.float32)).to(device)
                with torch.autocast("cuda",dtype=torch.float16,enabled=device.type=="cuda"):
                    delta[start:end]=gen(x)[:,0].float().cpu().numpy()*4000.0
        scta=np.clip(p+delta,-1000,3000)
        # The classifier receives either NCCT, generated CTA, or both according to the
        # explicitly selected mode. It never receives the real CTA.
        ncct_input=np.clip(p,-1000,3000)/2000.0-0.5
        scta_input=np.clip(scta,-1000,3000)/2000.0-0.5
        if a.classifier_mode == "scta":
            cls_input=scta_input[None,None]
        elif a.classifier_mode == "fusion":
            cls_input=np.stack([ncct_input,scta_input],axis=0)[None]
        else:
            cls_input=ncct_input[None,None]
        with torch.inference_mode(), torch.autocast("cuda",dtype=torch.float16,enabled=device.type=="cuda"):
            logit=cls(torch.from_numpy(cls_input).to(device)).float().item()
        scta_native=scale_to(scta.transpose(2,1,0),orig_shape).astype(np.int16)
        # Convert RAS output back to the original input voxel orientation and preserve affine.
        orientation=nib.orientations.ornt_transform(nib.orientations.io_orientation(canonical.affine),nib.orientations.io_orientation(original.affine))
        native=nib.orientations.apply_orientation(scta_native,orientation)
        saved=nib.Nifti1Image(native,original.affine,header=original.header.copy())
        pred_path=out/f"{path.name[:-7] if path.name.endswith('.nii.gz') else path.stem}_scta.nii.gz"; nib.save(saved,str(pred_path))
        rows.append({"case_id":path.name,"probability_dissection":1/(1+np.exp(-logit)),"synthetic_cta":str(pred_path.resolve()),"inference_sec":time.time()-t0})
    with (out/"predictions.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} predictions to {out}")


if __name__=="__main__": main()

