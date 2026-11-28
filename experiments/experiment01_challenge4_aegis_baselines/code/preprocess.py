import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "cache"


def read_cases(split):
    if split not in {"train", "val"}:
        raise ValueError("Only train and val are allowed")
    with (ROOT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        split_index = header.index("split")
        rows = []
        for values in reader:
            if values[split_index] != split:
                continue
            rows.append(dict(zip(header, values)))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate case IDs")
    return rows


def load_canonical(path):
    image = nib.as_closest_canonical(nib.load(str(path)))
    arr = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"non-finite values in {path}")
    return arr, image.affine.astype(np.float32), image.shape


def norm_hu(x):
    # Fixed clipping is applied identically to NCCT, CTA, training and inference.
    return np.clip(x, -1000.0, 3000.0).astype(np.float32)


def resample(x, shape):
    factors = [shape[i] / x.shape[i] for i in range(3)]
    return zoom(x, factors, order=1, mode="nearest", prefilter=False).astype(np.float32)


def prepare_case(job):
    row, split, out, shape = job
    cid = row["id"]
    out = Path(out)
    target = out / f"{cid}.npz"
    if target.exists() and target.stat().st_size > 1024:
        return {"id": cid, "split": split, "label": int(row["label"]), "cached": True}
    plain_path = ROOT / "训练验证" / split / "plain" / f"{cid}_plain_0000.nii.gz"
    enhance_path = ROOT / "训练验证" / split / "enhance" / f"{cid}_enhance.nii.gz"
    if not plain_path.exists() or not enhance_path.exists():
        raise FileNotFoundError(cid)
    plain, affine, original_shape = load_canonical(plain_path)
    enhance, enhance_affine, enhance_shape = load_canonical(enhance_path)
    if plain.shape != enhance.shape or not np.allclose(affine, enhance_affine, atol=1e-3):
        raise ValueError(f"pair mismatch {cid}")
    target_shape = (shape[2], shape[1], shape[0])
    plain = resample(norm_hu(plain), target_shape).transpose(2, 1, 0)
    enhance = resample(norm_hu(enhance), target_shape).transpose(2, 1, 0)
    temp = out / f".{cid}.tmp.npz"
    np.savez_compressed(temp, plain=plain.astype(np.float16), enhance=enhance.astype(np.float16), label=np.int64(row["label"]))
    temp.replace(target)
    return {"id": cid, "split": split, "label": int(row["label"]), "source_shape": list(original_shape), "affine_sha256": hashlib.sha256(affine.tobytes()).hexdigest(), "cached": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--shape", default="96,128,128")
    args = ap.parse_args()
    out = Path(args.out)
    shape = tuple(int(v) for v in args.shape.split(","))
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"root": str(ROOT), "target_shape": shape, "hu_clip": [-1000, 3000], "cases": []}
    jobs = []
    for split in ("train", "val"):
        for row in read_cases(split):
            jobs.append((row, split, str(out), shape))
    with ProcessPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(prepare_case, job) for job in jobs]
        for future in as_completed(futures):
            manifest["cases"].append(future.result())
    manifest["cases"].sort(key=lambda x: x["id"])
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"cases": len(manifest["cases"]), "shape": shape, "out": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

