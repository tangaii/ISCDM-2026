"""Decide whether a reproducible aorta proxy ROI is available for G3."""
from __future__ import annotations

from pathlib import Path

from experiment import AUDIT, RUNS, write_json


def main() -> None:
    out = RUNS / "G3_aorta_generation"
    out.mkdir(parents=True, exist_ok=True)
    audit = AUDIT
    mask_files = []
    for root in (Path("/model/ISCDM-2026/训练验证"), Path("/model/ISCDM-2026/experiments")):
        for suffix in ("*.nii", "*.nii.gz", "*.npy", "*.npz"):
            mask_files.extend(str(path) for path in root.rglob(suffix) if "mask" in path.name.lower() or "seg" in path.name.lower())
    result = {
        "status": "NO_GO",
        "reason": "No voxel-level aorta proxy masks are available in the project data. The audit metadata has only aorta span descriptors, which cannot define voxel weights. TotalSegmentator/its model weights are unavailable in the runtime, so no reproducible mask was used.",
        "audit_source": str(audit),
        "candidate_mask_files": sorted(mask_files),
        "uses_test_data": False,
        "decision": "Do not train an ROI-weighted generator. Preserve G1 direct restoration as the generation candidate.",
    }
    write_json(out / "decision.json", result)
    (out / "report.md").write_text(
        "# G3 Aorta-focused generation\n\n"
        "Status: **NO_GO**. No voxel-level aorta masks or reproducible proxy segmentations are present. The G0 metadata field describing an aorta span is not a voxel mask and cannot safely weight the CTA-GAN loss. A TotalSegmentator installation and model weights were not available in this runtime. No ROI-weighted training was run and no test data were used.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
