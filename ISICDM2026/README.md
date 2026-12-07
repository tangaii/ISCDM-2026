# ISICDM-2026 Challenge 4

## System

The frozen submission is **V5 + E16 G2**, an aorta-aware coarse-to-fine CTA synthesis pipeline with global and local complementary diagnosis.

V5 uses the original V2 auxiliary generator, V4 blended generator, and a four-channel 3D aortic refiner. The refiner adds a prior-weighted residual to the V4 image. The output retains the NCCT native three-dimensional grid and int16 Hounsfield units.

System C runs three full E10 FlexiCT DeltaFusion members on paired NCCT and generated sCTA. E15 G1 runs two full E14 `RDeltaFusion(features=["aorta"])` members using physical aortic ROI patch occupancy. The final probability is the fixed average of the System C and E15 G1 probabilities. Each member applies sigmoid to its own logit before averaging. The final label uses `p_final >= 0.5`.

No calibration, temperature scaling, test-time augmentation, or test-set tuning is used. V5 was trained on the Train160 generation lineage. The five diagnosis checkpoints were trained on Train158. The official final Test80 is used only for inference. No test labels were accessed, and no test metrics are reported.

## Runtime

The validated environment is Python 3.12.3, PyTorch 2.9.0+ppu2.0.0, CUDA runtime 12.9, NumPy 1.26.0, SciPy 1.11.3, and NiBabel 5.5.0 on dual PPU-ZW810E accelerators. The included offline TotalSegmentator runtime is version 2.11.0 with nnU-Net v2 2.6.2 and SimpleITK 2.5.2. The runtime and its package metadata are included under `environment/totalsegmentator_pkgs`.

Install the PPU SDK build of PyTorch 2.9.0+ppu2.0.0 with CUDA runtime 12.9 first, then install the standard Python dependencies with:

```bash
python -m pip install -r requirements.txt
```

The supplied scripts add the package's offline TotalSegmentator dependencies and weight paths automatically. Both TotalSegmentator model directories are included. No model download is needed. Only the validated PPU-ZW810E runtime has been exercised. Other accelerators and operating systems are unverified.

## Inputs

Pass a directory of 3D NIfTI NCCT files named with the `_plain_0000.nii.gz` suffix.

```text
test-main/
├── case001_plain_0000.nii.gz
├── case002_plain_0000.nii.gz
└── ...
```

Case IDs are the exact filename prefix before `_plain_0000.nii.gz`. Input identity, spatial metadata, dtype, NIfTI scaling, and finite HU values are checked before inference. The input files are not copied into this reproduction package. Supply the input directory explicitly when running or verifying the model.

## Run

Single accelerator:

```bash
bash scripts/run_inference.sh /path/to/test-main /path/to/output cuda:0
```

Dual accelerators for the frozen official Test80 queue:

```bash
bash scripts/run_dual_gpu.sh /path/to/test-main runtime/formal80
```

The dual-GPU script uses the frozen case manifest, creates two deterministic shards, runs one persistent process per PPU, preserves completed case receipts for resumption, merges the completed outputs, builds the CSV and ZIP64 archive, then verifies both files. Any failed shard or verification exits with a nonzero status. The inference entrypoint can also resume completed per-case generation and classification records without regenerating verified sCTA files.

The official filenames are `submission/synthetic_CTA.zip` and `submission/predictions.csv`. The ZIP contains only 80 native-space `{case_id}_enhance.nii.gz` files. The CSV contains the columns `case_id,predicted_label,probability`, one row per case, with no true labels or auxiliary columns.

Verify an existing official output with:

```bash
bash scripts/verify.sh runtime/formal80 /path/to/test-main
```

## Package Contents

`code/` contains the V5 generator, TotalSegmentator aortic prior construction, FlexiCT-based classifiers, E15 geometry projection and preprocessing, fixed E16 G2 fusion, packaging, and verification code. `weights/` contains ten required model files: three generation weights, five diagnosis weights, and two TotalSegmentator task checkpoints. The standalone FlexiCT pretrained weight is not included because every full diagnosis checkpoint contains the complete backbone and strict `pretrained=False` loading has been verified.

`configs/final_system.json` and `configs/inference_protocol.json` freeze model identity, precision, threshold, probability formula, output format, and failure behavior. `audit/` records model and input identities, resource samples, reproduction acceptance, and submission acceptance. Third-party attribution and licensing notes are in `THIRD_PARTY_NOTICES.md`.
