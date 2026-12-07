# ISICDM-2026 Challenge 4

## Frozen System

The final system is **V5 + E16 G2**. V5 combines the V2 auxiliary generator, V4 blended generator, and a four-channel, aorta-prior-guided 3D refiner. It outputs int16 Hounsfield units on the original NCCT grid.

Diagnosis uses three full E10 FlexiCT DeltaFusion members and two full E14 `RDeltaFusion(features=["aorta"])` members used by E15 G1. Each member's logit is converted with FP64 sigmoid before within-group averaging. The final probability is `0.5 * p_system_c + 0.5 * p_residual_aorta`; the label threshold is 0.5. No calibration, TTA, or test tuning is used.

V5 follows the Train160 generation lineage. The diagnosis checkpoints follow Train158. The official Test80 is inference-only. No test labels were accessed and no test metrics are reported.

## Environment

The validated runtime is Python 3.12.3, PyTorch 2.9.0+ppu2.0.0, CUDA 12.9, NumPy 1.26.0, SciPy 1.11.3, and NiBabel 5.5.0 on dual PPU-ZW810E devices. The package includes TotalSegmentator 2.11.0, nnU-Net v2 2.6.2, SimpleITK 2.5.2, offline dependencies, and both required task-weight directories. Other accelerators and operating systems have not been verified.

Install the PPU SDK build of PyTorch 2.9.0+ppu2.0.0 with CUDA 12.9 first, then install standard dependencies:

```bash
python -m pip install -r requirements.txt
```

## Inputs and Outputs

Provide 3D NCCT NIfTI files named `{case_id}_plain_0000.nii.gz`. The case ID is preserved from the prefix. The package validates input checksums and spatial metadata and does not copy source scans. Supply the input directory explicitly for inference and verification.

The official outputs are `submission/synthetic_CTA.zip`, containing only the 80 native-space `{case_id}_enhance.nii.gz` files, and `submission/predictions.csv`, containing `case_id,predicted_label,probability`.

## Run and Verify

Single PPU:

```bash
bash scripts/run_inference.sh /path/to/test-main /path/to/output cuda:0
```

Frozen dual-PPU Test80 execution, packaging, and verification:

```bash
bash scripts/run_dual_gpu.sh /path/to/test-main runtime/formal80
```

Verify an existing output:

```bash
bash scripts/verify.sh runtime/formal80 /path/to/test-main
```

The inference code resumes verified per-case outputs and records failed cases without fabricating predictions. The dual-PPU command exits nonzero if any case or final artifact fails verification.

The independent model sources, frozen configurations, ten required model files, runtime dependencies, and audit manifests are contained in this directory. See `THIRD_PARTY_NOTICES.md` for component attribution and licensing details.
