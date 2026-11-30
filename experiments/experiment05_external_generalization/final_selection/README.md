# Final NCCT-only inference bundle

The inference entry point reads one NIfTI NCCT at a time, writes a synthetic CTA in the source NIfTI geometry, and emits a case-level dissection probability. The frozen configuration and weights are resolved relative to this directory.

```bash
python infer_ncct_only.py \
  --config frozen_config.json \
  --plain-dir /path/to/test/plain \
  --output-dir submission/scta \
  --device cuda:0 \
  --shard-index 0
```

Run shard 0 and shard 1 in separate processes with one visible PPU per process, then merge with `--merge`. The inference program only enumerates files ending in `_plain_0000.nii.gz` from the supplied input directory.

Runtime dependencies are Python 3.12, the PPU-compatible PyTorch 2.9.0 build used for training, NumPy 1.26.0, SciPy 1.11.3, and NiBabel 5.5.0. The `requirements-inference.txt` file pins the non-PyTorch Python packages. PyTorch must come from the matching PPU runtime distribution.

The CTA-GAN implementation is based on the authors' [Radiology 2023 paper](https://pubs.rsna.org/doi/10.1148/radiol.230681) and [official repository](https://github.com/ying-fu/CTA-GAN), source commit `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c`. The selected generator uses the E03 G2-B checkpoint as its starting point and the G1 dense continuation as the final training initialization. The CTA-GAN pretraining patient roster is unavailable for overlap verification.

The classifier uses the [FlexiCT paper and authors' repository](https://github.com/ricklisz/FlexiCT), source commit `fd74ac06a31813fe02805674e96f811e9b2a5c43`. The final classifier checkpoint contains the fine-tuned backbone weights. The local `vendor/` tree contains only source modules needed by the inference bundle. Model checkpoints are kept locally under `weights/` and are not included in source control.

The output schema has not been checked against a published official submission schema. Internal output status remains `OFFICIAL_SCHEMA_UNVERIFIED` until that schema is available.
