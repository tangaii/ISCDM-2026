"""Create fold-isolated real CTA teacher inputs from development pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment import CACHE, dev_cases, folds, sha256, write_json
from pipeline import WINDOW_SCTA, classifier_views, native_crop
from prepare import install, native


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    args = parser.parse_args()
    cases = dev_cases()
    fold, train_ids, held_ids = folds(cases)[args.fold - 1]
    out = CACHE / "G4_cta_teacher_kd" / f"fold{fold}" / "teacher_real"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for index, case_id in enumerate(train_ids, 1):
        case = cases[case_id]
        path = out / f"{case_id}.npy"
        meta = path.with_suffix(".json")
        signature = {
            "case_id": case_id,
            "source_sha256": case["enhance"]["sha256"],
            "preprocess": "E06 RAS native crop + 1.5mm FlexiCT CTA window",
            "window": list(WINDOW_SCTA),
        }
        if path.exists() and meta.exists() and json.loads(meta.read_text()) == signature:
            records.append(case_id)
            continue
        volume = native(case_id, "enhance").transpose(2, 1, 0)
        crop = native_crop(volume.shape, case["enhance"]["canonical_spacing_mm"])
        views = classifier_views(volume[crop], case["enhance"]["canonical_spacing_mm"], WINDOW_SCTA, already_cropped=True)
        install(path, np.stack(views[:2]))
        meta.write_text(json.dumps(signature, indent=2) + "\n")
        records.append(case_id)
        if index == 1 or index % 20 == 0 or index == len(train_ids):
            print(f"real CTA teacher cache fold={fold} {index}/{len(train_ids)}", flush=True)
    write_json(out / "metadata.json", {
        "status": "COMPLETE", "fold": fold, "train_ids": train_ids, "held_ids_not_read": held_ids,
        "n": len(records), "source_modality": "development train enhance only",
        "inference_batch_size": None, "preprocess_code_sha256": sha256(Path(__file__)),
    })


if __name__ == "__main__":
    main()
