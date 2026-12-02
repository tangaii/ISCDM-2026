# Experiment 07 recovery snapshot

The run is in progress. G1 recovery, G4-A refinement, fixed-reference Val40 and old-Test200 ROI comparisons, matched G1/G4 classifiers, default fallback inference, and one-case packaging have completed. Fixed masks are the same CTA-derived TotalSegmentator aorta proxies for every candidate. They are evaluation-only and are not official true/false lumen labels. Organizer HU parameters and evaluator code remain unpublished.

## Current selection

G4-A, CTA-GAN plus a trained 3D residual refiner, is the best completed generation candidate on the common 200 old-Test cases. Compared with G1 on the same reference masks, paired changes are -5.389 HU ROI MAE (95% bootstrap interval [-8.339, -2.243]), +0.621 dB PSNR ([0.436, 0.801]), and +0.02082 ROI SSIM ([0.01492, 0.02654]).

A fixed five-weight G1/G4 classifier grid selected G4-only by Val40 AUROC. At threshold 0.5, G4 has Val40 AUROC 0.985 and old-Test200 AUROC 0.8494, ACC 0.750, sensitivity 0.570, specificity 0.930, and F1 0.6951. An equal probability average scores old-Test200 AUROC 0.8517, ACC 0.780, sensitivity 0.690, specificity 0.870, and F1 0.7582. Its paired AUROC interval against G4 includes zero. The Val40-selected G4 classifier remains the fallback.

The default G4-A inference entry point completed a real one-case NCCT run with matching shape and affine. Its synthetic CTA and prediction CSV passed a one-case ZIP, geometry, and HU preservation check. The exact organizer submission schema remains unverified.

## Active work

The single Train158 NCCT TotalSegmentator prior queue has completed 50/158 cases, all with QC-complete files. The observed mean is 74.9 seconds per case, estimating 2.25 hours for the remaining masks at that rate. A safe_runner job already holds PPU1 for fingerprinted cache preparation and five warm-start G4-B epochs. Fixed Val40 ROI decides whether G4-B merits a matched classifier and old-Test200 pass. Only one whole-volume preprocessing task is active.

G2 official 3D-mADUNet reached four Train158 epochs and numerical collapse. Three full validation nodes stayed at ROI MAE 1269.099 HU, PSNR 9.987 dB, and SSIM -0.2483. It remains NO_GO. G3 nnU-Net Translation is deferred to preserve time for G4-B and final freeze.

## Resources and data

The effective cgroup v1 limit is 180.39 decimal GB (168.00 GiB). Latest use is 63.24 GB (35.1%). The monitor's sampled maximum is 116.60 GB (108.60 GiB, 64.64%). Anonymous memory, page cache, and shared memory share this limit. Current `failcnt`, `oom_kill`, and `under_oom` counters are zero. The independent resource guard retains 55/65/70/75/80% thresholds.

The prior-generation process is assigned PPU0. PPU1 is assigned to the queued G4-B stage. Eight latest PPU snapshots showed 0% utilization and 285 MiB allocated on PPU0 while TotalSegmentator handled data. The current pipeline is CPU-heavy during sampled intervals. Latest disk use is about 66.7%, with 1.24 TB free.

Old Test200 is an authorized development and tuning set and has not been used for gradient training. New Test80 is not uploaded and has not been accessed. Four core checkpoints have verified private Drive backups. This public snapshot contains no images, case identifiers, image fingerprints, caches, or weights.
