# G4 CMTGF experiment record

Paper: *A Cascaded Multi-Task Generative Framework for Detecting Aortic Dissection on 3-D Non-Contrast-Enhanced Computed Tomography*, IEEE JBHI 2022.

Official repository: `https://github.com/yXiangXiong/CMTGF`  
Official commit: `569124b345abdc297b7bd4dc7887629a3725124c`.

`train_cmtgf.py` imports the official `networks3d.define_G(..., "unet_128")` generator, 3-D PatchGAN discriminator, and ResNet-10 classifier. The paired NIfTI adapter preserves case IDs, canonical orientation, affine references, and the train/val split, and resamples the model tensors to the official 128^3 input. The generator predicts the CTA channel and the classifier receives `[synthetic CTA, NCCT]` as in the joint framework.

The project data do not contain the paper's true-lumen/false-lumen voxel annotations. This run is therefore named **CMTGF-ADAPTED**. The unavailable lumen head and lumen loss are omitted, while the official CTA generator, adversarial loss, classifier, and generator classification coupling remain active. No CMTGF pretrained checkpoint was supplied by the authors, so this run initializes the official networks and records `pretrained_weights_loaded: false`.

Formal command, resumable when a recovery checkpoint is present:

```bash
python -u train_cmtgf.py --device cuda:1 --batch-size 1 --workers 0 --epochs 40 --seed 0 --cache-dir cache_test --resume
```

The current run uses PPU1, batch size 1, bfloat16 autocast for the model path, and fp32 BCE evaluation. The retained checkpoint is `checkpoints/G4_CMTGF_ADAPTED_seed0_best.pt`; the large recovery checkpoint was deleted after the run completed. Epoch records are in `runs/seed0/epochs.jsonl`; final classification probabilities and generation metrics are written under `runs/seed0/` and summarized in `metrics.json` after the configured training completes.

## Formal result

Status is **COMPLETE**. The resumed formal run used PPU 1, batch size 1,
`workers=0`, bfloat16 autocast, and 40 epochs with seed 0. The cached
preprocessing was reused. Epoch 1 started at 18:04:45 UTC and epoch 40 ended
at 18:53:08 UTC (48m23s for the 40 training epochs). Full train/validation
inference and 3-D SSIM evaluation completed at 19:19:42 UTC. The complete
wall time for the active run was about 75 minutes including final evaluation.

The selected checkpoint is epoch 4 with validation AUROC 0.8550. At a fixed
threshold of 0.5, validation AUROC/ACC/SEN/SPE/F1 are
`0.8550/0.7250/0.4500/1.0000/0.6207`, with confusion matrix TN=20, FP=0,
FN=11, TP=9. The threshold calibrated from training-set Youden-J is
`0.4518102`, giving ACC/SEN/SPE/F1 `0.7250/0.7000/0.7500/0.7179` on the
validation set. Generation metrics are MAE `80.2268` HU, PSNR `26.8564` dB,
and local 3-D SSIM `0.766672` under the shared experiment protocol.

Machine-readable outputs are `metrics.json`,
`runs/seed0/val_case_probabilities.csv`, and
`runs/seed0/generation_per_case.csv`. The best checkpoint SHA256 is
`aaade4c80af3659255062f49029ca570b3c74b20dae2e74d71a36676482d6671`.
