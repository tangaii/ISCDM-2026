# G3 AEGIS experiment record

Paper: *AEGIS: Using Conditional Multi-View Diffusion Model to Achieve Angiographic Enhancement in Non-contrast CT*, IEEE Transactions on Circuits and Systems for Video Technology.

Official repository: `https://github.com/jiahaoxia-list/AEGIS`  
Official commit: `8fad3be2f4b4ca9983b614b0936d9d99f38ac25d`.

The run retains the authors' MHL multi-view contrast-map path, CADE conditional diffusion model, and MMF 3-D fusion/refinement network. The official CADE checkpoint and the strict MMF checkpoint were loaded. The trainable component was the official CADE ControlNet, while the Stable Diffusion UNet and CLIP remained frozen.

The project adapter reads paired train/val NIfTI volumes in canonical RAS space, applies the fixed `[-1024, 1024]` HU normalization used by this run, samples one slice per view and case per epoch, and reconstructs the three full-resolution views. The official MMF whole-volume allocation exceeded the available memory, so inference uses a depth window of 128 with stride 32 and averages overlapping predictions. This preserves the MMF model and changes only its memory layout.

Training used PPU 0, batch size 4, requested 20 epochs, and completed 12 epochs with early stopping. The best slice validation loss was at epoch 7. The completed epoch timings sum to 12668.56 seconds across the initial and resumed processes. The resumed process itself took 5323.19 seconds. The wall-clock span from initial launch through the summary was about 15267.68 seconds because it includes the recovery gap. The checkpoint is `formal_run_hu_fixed/best.pt`.

Formal validation used two concurrent shards, one on each PPU, batch size 32, DDIM 10 steps, and all 40 validation cases. The combined result is MAE `78.660015` HU, PSNR `27.465659` dB, and local 3-D SSIM `0.795956`. Per-case values are in `formal_run_hu_fixed/generation_metrics/per_case.csv`.

Status: **COMPLETE_WITH_ADAPTATION**. The official MHL, CADE, and MMF components are used. Paired NIfTI preprocessing and the MMF depth sliding window are project adaptations. No verified aortic ROI masks were available, and no ROI metric is reported. The optional AEGIS-generated CTA plus FlexiCT classifier comparison was not run because generation outputs were not retained as patient-level volumes.
