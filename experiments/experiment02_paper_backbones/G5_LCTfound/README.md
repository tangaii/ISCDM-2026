# G5 LCTfound experiment record

Paper: *A Lung CT Vision Foundation Model Facilitating Disease Diagnosis and Medical Imaging*, Nature Communications 2025.

Official repository commit: `1040f3cd741be79c7a3adc1cdda86e779b68bd8b`.

The repository's `image_enhancement/patch_cold_diffusion.py` `Network` is retained as the enhancement backbone. It uses the author-provided conditional 2-D diffusion UNet, the adjustment network, timestep conditioning, and residual center-slice output. `pathch_ncsnpp_ddpm.py` is aligned to the same official checkpoint configuration for the alternate enhancement path.

The official `ddpm-lung-256-big-3` UNet weights are stored under `weights/pretrained/ddpm-lung-256-big-3/unet/`. The checkpoint configuration specifies `UNetMidBlock2DCrossAttn`, so both local constructors explicitly pass that value. The constructor accepts all 752 checkpoint tensors with no unexpected keys. The 40 missing local keys are the enhancement-only `down_adjust_blocks`, `up_adjust_blocks`, `down_temb`, and `up_temb` modules, which are initialized by the official enhancement code. `conv_out` is loaded from the three-channel pretraining checkpoint and then deliberately replaced with the author's one-channel enhancement head.

`official_checkpoint_alignment.json` records the CPU constructor check after the mid-block patch. `probe_official_enhancement.py` performs the GPU reproducibility check with three 256x256 channels, two conditioning images, a timestep, and a 768-dimensional prompt embedding. The aligned probe in `official_patch_probe.json` ran on `cuda:0`, loaded 750 shape-compatible tensors after the deliberate two-tensor `conv_out` replacement, and produced a finite `[1, 1, 256, 256]` output. Both probes are component-level checks, not CTA validation results.

Status: **COMPLETE** for the declared `LCTfound-ADAPTED` experiment. The official diffusion backbone and weights were fine-tuned through the experiment-local paired-NIfTI adapter and evaluated on all 40 validation cases. The result is explicitly named `LCTfound-ADAPTED` because the checked repository does not ship the paper's Palette paired virtual-CTA training and sampling path.

## Method-boundary audit

The Nature Communications paper describes virtual CTA as paired NCCT/CTA
training with the conditional diffusion implementation from
`Janspiry/Palette-Image-to-Image-Diffusion-Models`, using the paper's
`[-200, 200]` intensity window. The checked LCTfound commit does not vendor
Palette or provide that virtual-CTA training and sampling path. This run
keeps the official `image_enhancement/patch_cold_diffusion.py` Network and
adds only an experiment-local paired NIfTI loader, direct `t=0` conditional
enhancement objective, slice sampling, and z-stride reconstruction. The
result is valid for this declared adaptation and is not a native repository
reproduction claim.

The official model was also benchmarked for resource planning on PPU 0 with
BF16 inference. At 256x256, batch sizes 1, 2, and 4 took 1.595, 1.631, and
1.755 seconds respectively, with peak allocated memory 1.952, 2.144, and
2.511 GB. These measurements establish that the official component can run
on the server. They are not generation results and are excluded from model
selection.

## Formal run accounting

- PPU 1, logical `cuda:0` under `CUDA_VISIBLE_DEVICES=1`, batch size 8.
- Training completed for 8 epochs, best epoch 7, in 557.82 seconds.
- The official pretraining checkpoint was loaded before fine-tuning. The
  backbone remained frozen while the official enhancement head and adjustment
  and timestep modules were trained.
- Full validation completed for all 40 `val` cases in 3950.39 seconds. The
  checkpoint is `formal_run/best.pt` with SHA256
  `07edf3565dbbca5a4899ad30a750b5b13bf1d2f6e46c6f340aa061bce5834389`.
- MAE is `79.5708917367` HU, PSNR is `27.9774418356` dB, and local 3-D SSIM is
  `0.7993623144`. The 40-case values are in
  `formal_run/generation_metrics/metrics.json` and `per_case.csv`.
- No verified aortic ROI masks were available, so ROI metrics are not reported.
- Prediction reads NCCT only. Paired CTA is loaded only by the validation scorer.
- No project test row or test image was read.

The finite GPU patch probe remains component evidence. It is retained alongside
the formal adapted run and is not substituted for the 40-case metrics.
