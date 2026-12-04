"""Isolated exact E09 G3-A native reconstruction with declared local paths."""
import argparse
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch

from runtime import E09, drop, sha256, torch_runtime
sys.path.append(str(E09/"code"))
from generation import GeneratorPipeline, load_volume, prepare_low, restore  # noqa: E402


def image_from_canonical(original, values):
    orientation=nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(("R","A","S")),
                                                 nib.orientations.io_orientation(original.affine))
    native=nib.orientations.apply_orientation(values,orientation)
    image=nib.Nifti1Image(native,original.affine,header=original.header.copy())
    image.set_data_dtype(np.float32)
    for form in ("qform","sform"):
        matrix,code=getattr(original,f"get_{form}")(coded=True)
        getattr(image,f"set_{form}")(matrix,int(code))
    image.header.set_slope_inter(1.,0.)
    return image


def generate_native(pipeline,source,refiner,work):
    original, canonical, volume, spacing = load_volume(source)
    coarse = pipeline.coarse(volume,work)
    try:
        low_ncct=prepare_low(volume,spacing,pipeline.device)
        low_coarse=prepare_low(coarse,spacing,pipeline.device,low_ncct.shape)
        refined=pipeline.refine(refiner,low_ncct,low_coarse)
        values=restore(refined,low_coarse,coarse,volume.shape,pipeline.device,mode="full")
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite native G3-A {source}")
        return image_from_canonical(original, values)
    finally:
        if isinstance(coarse,np.memmap):
            coarse._mmap.close()
        if work.is_file():
            drop(work)
            work.unlink()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--g1",type=Path,required=True)
    parser.add_argument("--g1-sha256",required=True)
    parser.add_argument("--refiner",type=Path,required=True)
    parser.add_argument("--refiner-sha256",required=True)
    parser.add_argument("--device",required=True)
    args=parser.parse_args()
    for path,expected in ((args.g1,args.g1_sha256),(args.refiner,args.refiner_sha256)):
        if sha256(path)!=expected:
            raise ValueError(f"G3-A weights do not match declared path {path}")
    torch_runtime()
    device=torch.device(args.device)
    torch.cuda.set_device(device)
    pipeline=GeneratorPipeline(device,generator_path=args.g1)
    work=args.output.with_name(f".{args.output.name}.coarse.npy")
    image=generate_native(pipeline,args.source,args.refiner,work)
    temporary=args.output.with_name(f".{args.output.name}.tmp.nii.gz")
    nib.save(image,str(temporary))
    temporary.replace(args.output)
    drop(args.output)


if __name__=="__main__":
    main()
