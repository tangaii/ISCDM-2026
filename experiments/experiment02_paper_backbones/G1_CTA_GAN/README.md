# G1 CTA-GAN experiment record

Paper: *Generative Adversarial Network-based Noncontrast CT Angiography for Aorta and Carotid Arteries*, Radiology 2023.

Official repository: `https://github.com/ying-fu/CTA-GAN`  
Official commit: `a4e58a6da90c4d28a3434c9ff63e3c4f63612a5c`.

The formal run retains the official `HdGan.Generator`, discriminator,
registration network, and spatial transformer. `source/train_nifti_adapter.py`
only adapts paired NIfTI loading, canonical orientation checks, HU
normalization, slice sampling, and validation reconstruction. The official
generator initialization was loaded from
`source/output/Hd/model/netG_A2B_45_32.6358_0.939.pth`.

The run used PPU 0, batch size 2, 256x256 slices, slice step 32, and seed 0.
Six epochs were completed in 2680.0 seconds. The best slice-subset validation
loss was at epoch 2. Training was stopped after four consecutive validation
degradations, so this is a real full-volume 40-case evaluation but not a claim
of convergence to the paper's training scale.

The complete validation result is in
`formal_run/generation_metrics/metrics.json`, with case-level values in
`formal_run/generation_metrics/per_case.csv`. The common protocol clips both
volumes to [-1000, 3000] HU and uses a 7x7x7 local 3-D SSIM window. No verified
aortic ROI mask was available for all cases, so ROI metrics are not reported.

Status: **COMPLETE**. The formal result is limited by the six-epoch
early-stopped run and should not be interpreted as convergence to the paper's
full training scale.
