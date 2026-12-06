# FIRE: Frozen Inference Reliability Evaluation

E17 freezes the V5 generator and the three-member System C classifier for development acceptance. It wraps the E11 `Generator`, `load_classifiers`, and `classify` kernels with explicit Val40 authorization, content-bound case receipts, resumable shards, atomic CSV publication, and one bounded retry for transient classifier failures.

The deployment is V5 + System C (`seed503`, `seed1208`, `seed2026`), raw calibration, and threshold `0.5`. The ensemble probability is the FP64 mean of the three sigmoid member probabilities. No model was trained. Only the explicitly authorized Val40 development queue is enabled. Competition inference is disabled. No new old_Test200 access occurred and new_Test80 was not accessed.

## Environment

The audited runtime is Python 3.12, PyTorch 2.9.0, CUDA 12.9 on PPU-ZW810E. Frozen model, code, and package identities are listed in `configs/dependencies.json` and `results/audit.json`. The global E17 cgroup budget is 130 GiB.

## Commands

Run commands from `/model/ISCDM-2026/experiments/experiment17_frozen_inference_reliability`.

Audit the frozen upstream and rebuild the Val40 development authorization manifest:

```bash
python code/audit.py
```

Verify the final frozen configuration and all upstream dependency identities without running inference:

```bash
python -c "from pathlib import Path; import sys; sys.path.insert(0, 'code'); import production_inference as p; p.verify_freeze(Path('configs/final_system.json')); print('final freeze PASS')"
```

Run a full raw-NCCT cold start for the fixed four-case acceptance cohort. The two shard commands were run concurrently on the two devices:

```bash
python -u code/production_inference.py --mode fresh --manifest configs/cold_start_manifest.json --config configs/production_system.json --output-dir runs/G3_cold_start/fresh --device cuda:0 --shard-index 0 --num-shards 2
python -u code/production_inference.py --mode fresh --manifest configs/cold_start_manifest.json --config configs/production_system.json --output-dir runs/G3_cold_start/fresh --device cuda:1 --shard-index 1 --num-shards 2
python code/production_inference.py --mode fresh --manifest configs/cold_start_manifest.json --config configs/production_system.json --output-dir runs/G3_cold_start/fresh --device cuda:0 --num-shards 2 --merge
```

Single-case raw-NCCT full-pipeline command using the authorized one-case development manifest:

```bash
python code/production_inference.py --mode full --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/manual_single_case --device cuda:0 --shard-index 0 --num-shards 1
python code/production_inference.py --mode full --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/manual_single_case --device cuda:0 --num-shards 1 --merge
```

Classify all 40 authorized Val40 V5 artifacts using two resident workers, then merge only complete shards:

```bash
python -u code/production_inference.py --mode classification --manifest configs/acceptance_manifest.json --config configs/production_system.json --output-dir runs/G2_val40_final_retry --device cuda:0 --shard-index 0 --num-shards 2
python -u code/production_inference.py --mode classification --manifest configs/acceptance_manifest.json --config configs/production_system.json --output-dir runs/G2_val40_final_retry --device cuda:1 --shard-index 1 --num-shards 2
python code/production_inference.py --mode classification --manifest configs/acceptance_manifest.json --config configs/production_system.json --output-dir runs/G2_val40_final_retry --device cuda:0 --num-shards 2 --merge
python -B -c 'import sys; from pathlib import Path; sys.path.insert(0, "code"); import analysis; analysis.PREDICTIONS=Path("runs/G2_val40_final_retry/predictions.csv"); result=analysis.analyze_val40(); print(result["status"], result["e17"])'
```

Verify an existing complete run without publishing or modifying files:

```bash
python code/production_inference.py --mode fresh --manifest configs/cold_start_manifest.json --config configs/production_system.json --output-dir runs/G3_cold_start/fresh --device cuda:0 --num-shards 2 --verify-only
```

Execute the final frozen configuration on the authorized one-case V5 artifact queue, then independently merge and verify the result:

```bash
python code/production_inference.py --mode classification --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/final_system_forward7 --device cuda:0 --shard-index 0 --num-shards 1
python code/production_inference.py --mode classification --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/final_system_forward7 --device cuda:0 --num-shards 1 --merge
python code/production_inference.py --mode classification --manifest configs/recovery_case_manifest.json --config configs/final_system.json --output-dir runs/final_system_forward7 --device cuda:0 --num-shards 1 --verify-only
```

Resume an interrupted one-case full run. The first command is the guarded test-only interruption used for G4 and exits after the verified V5 artifact receipt is written. The next command resumes from that artifact and runs the classifier:

```bash
E17_ENABLE_TEST_INJECTION=1 python code/production_inference.py --mode full --manifest configs/recovery_case_manifest.json --config configs/production_system.json --output-dir runs/G4_recovery/current_identity_interrupted --device cuda:0 --shard-index 0 --num-shards 1 --test-stop-after-generation [redacted]
python code/production_inference.py --mode full --manifest configs/recovery_case_manifest.json --config configs/production_system.json --output-dir runs/G4_recovery/current_identity_interrupted --device cuda:0 --shard-index 0 --num-shards 1 --resume
python code/production_inference.py --mode full --manifest configs/recovery_case_manifest.json --config configs/production_system.json --output-dir runs/G4_recovery/current_identity_interrupted --device cuda:0 --num-shards 1 --merge
```

Run the G4 control-layer fault matrix:

```bash
python code/integrity.py
```

Run isolated production-path fault injection for bounded generation/classifier retries, member-load failure, output tampering on resume, and ZIP CRC failure:

```bash
python code/failure_injection.py
```

Build the Val40 simulated submission. The program reopens the ZIP, checks CRC and membership, then streams every archived NIfTI into an isolated verification directory for SHA256, geometry, HU, and CSV checks:

```bash
python code/submission_package.py
```

An independent standard-library archive CRC and directory-list check:

```bash
python -c 'import zipfile; p="runs/G5_submission/simulated_val40_submission.zip"; z=zipfile.ZipFile(p); assert z.testzip() is None; print(len(z.namelist()), "archive entries verified")'

Replay the E16 G2 research candidate on the authorized Val40 cache and audit the existing 158-case OOF identities. This performs 80 actual local-member forwards, reuses the already verified E17 System C Val40 probabilities, and does not train or regenerate images:

```bash
python runs/G6_research_replay/replay.py
```
```

The internal archive contract uses `predictions.csv` with `case_id,predicted_label,probability` and `{case_id}_enhance.nii.gz`. The latest official competition submission contract was not confirmed. The future competition command is intentionally not enabled or executable from the current configuration. A new explicit authorization and frozen competition queue are required before that mode can be enabled.

Future competition command template, for use only after explicit queue authorization, official contract confirmation, and an implementation update that accepts that authorized queue:

```bash
python code/production_inference.py --mode full --manifest /authorized/competition_queue.json --config configs/final_system.json --output-dir runs/competition/<queue-id> --device cuda:0 --shard-index 0 --num-shards 2
python code/production_inference.py --mode full --manifest /authorized/competition_queue.json --config configs/final_system.json --output-dir runs/competition/<queue-id> --device cuda:1 --shard-index 1 --num-shards 2
python code/production_inference.py --mode full --manifest /authorized/competition_queue.json --config configs/final_system.json --output-dir runs/competition/<queue-id> --device cuda:0 --num-shards 2 --merge
```

The template is not executable by this frozen build. The current authorization validator only accepts the Val40 development manifest.

## Results

G1 parity, the full 40-case replay under the current control code, crop-coverage audit, G3 four-case cold start, G4 recovery and production-path fault injection, resource monitoring, G5 archive acceptance, G6 research-candidate replay, and the final frozen configuration are recorded in `results/`, `runs/`, `configs/final_system.json`, and `report.md`. E16 G2 remains research-only and is not part of the frozen production system.
