# ISICDM-2026 Challenge 4 Reproduction Guide

## Method

The final system is **V5 + E16 G2, Aorta-aware CTA Synthesis with Global–Local Complementary Diagnosis**.

V5 generates a global CTA with a 2.5D model, then refines aortic regions with a prior-guided 3D residual network. Diagnosis combines three global FlexiCT DeltaFusion members (System C) and two aortic ROI residual members (E15 G1). Members are converted from logits to probabilities, averaged within each branch, then the two branch probabilities are averaged at fixed 50% weights. The classification threshold is 0.5.

## Package Layout

`code/` contains synthesis, classification, geometry, shard merging, packaging, and verification source. `weights/` contains ten required model files, including three synthesis weights, five classifier weights, and two TotalSegmentator task models. `configs/` freezes the system and inference protocol. `environment/` provides runtime details and offline TotalSegmentator dependencies. `scripts/` contains single-device, dual-device, and verification entrypoints. `audit/` stores model, input, reproduction, and submission acceptance records. `submission/` contains the official deliverables, and `runtime/` stores each reproduction run.

The full classifier checkpoints include their FlexiCT backbones and load strictly without a separate initial pretrained checkpoint.

## Validated Environment

| Dependency | Validated version |
|---|---|
| Python | 3.12.3 |
| PyTorch | 2.9.0+ppu2.0.0 |
| CUDA runtime | 12.9 |
| NumPy | 1.26.0 |
| SciPy | 1.11.3 |
| NiBabel | 5.5.0 |
| TotalSegmentator | 2.11.0 |
| nnUNetv2 | 2.6.2 |
| SimpleITK | 2.5.2 |

The validated hardware is a dual PPU-ZW810E system. Install the matching PPU SDK and its PyTorch 2.9.0+ppu2.0.0 runtime first, then install the remaining Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The package includes offline TotalSegmentator and nnU-Net inference dependencies, both task models, and their required configuration files. No model download is needed. Ordinary NVIDIA GPUs and other operating systems have not been tested. The code requires an accelerator-enabled PyTorch interface, a compatible CUDA runtime, and BF16 support, which does not imply that those environments have been validated.

## Inputs

Provide three-dimensional plain CT NIfTI files named with the `_plain_0000.nii.gz` suffix. The case ID is preserved from the filename prefix.

```text
test-main/
├── case001_plain_0000.nii.gz
├── case002_plain_0000.nii.gz
└── ...
```

Formal inference checks every file against the frozen Test80 manifest, including SHA256, shape, affine, qform, sform, spacing, data type, and NIfTI scaling. CTA targets, diagnosis labels, and manual segmentations are not required.

## Single-device Reproduction

Run from this package directory. Inputs must match the frozen Test80 manifest:

```bash
bash scripts/run_inference.sh \
    /path/to/test-main \
    runtime/reproduction_single \
    cuda:0
```

The script runs V5 synthesis, all five classifier members, fixed E16 G2 fusion, packaging, and full verification. Outputs are written under `runtime/reproduction_single/`; the existing package-level `submission/` artifacts are protected. Repeating the command resumes only cases whose identities and contents pass verification.

Development cold-start mode accepts at most four cases. It requires the explicit `--dev` flag and does not create an official ZIP or CSV:

```bash
bash scripts/run_inference.sh \
    /path/to/dev-ncct \
    runtime/development_check \
    cuda:0 \
    --dev
```

## Dual-device Reproduction

```bash
bash scripts/run_dual_gpu.sh \
    /path/to/test-main \
    runtime/reproduction_dual
```

The script deterministically divides the frozen case list into two disjoint shards, each processed by one persistent accelerator process. Each process writes a shard-specific summary. After both processes succeed, the parent verifies both case sets, every completed case receipt, and both shard CSV files. It confirms their union exactly matches Test80 before publishing global summaries, the ZIP, and CSV. A failed shard does not publish a success summary, and verified case artifacts remain available for resumption.

## Outputs

Each run writes its deliverables under its own `submission/` directory:

```text
synthetic_CTA.zip
predictions.csv
```

The ZIP contains 80 `{case_id}_enhance.nii.gz` files with the original NCCT geometry and actual int16 HU values. The CSV contains one header and 80 case rows:

```csv
case_id,predicted_label,probability
```

`predicted_label` is 0 or 1, and `probability` is the predicted probability of aortic dissection.

## Verification

Verify a new reproduction run:

```bash
bash scripts/verify.sh \
    runtime/reproduction_dual \
    /path/to/test-main \
    runtime/reproduction_dual/submission
```

The original official archive uses the earlier receipt format. Enable compatibility explicitly when verifying it:

```bash
bash scripts/verify.sh \
    runtime/formal80 \
    /path/to/test-main \
    submission \
    --allow-legacy
```

Verification checks frozen model and protocol identities, case and input identities, all five classifier weight hashes, member logits and probabilities, FP64 fixed fusion, the 0.5 threshold, ZIP member hashes and spatial/HU metadata, and the CSV/ZIP case sets. Archived results can be verified directly from the ZIP without restoring extracted NIfTIs or prior caches and without rerunning classification.

## Scope

The official Test80 was used only for inference. No test labels were used and no test-set tuning or calibration was performed. Official test metrics are computed by the organizers. The package has been validated on dual PPU-ZW810E hardware. Ordinary NVIDIA GPUs and other operating systems have not been tested.
