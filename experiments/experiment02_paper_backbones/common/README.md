# Shared data and evaluation protocol

Only `selected_cases.csv` rows with `split=train` or `split=val` are read. `common/data.py` resolves paired files by case ID, checks patient-group isolation and pair geometry, and offers canonical-orientation loading plus restoration to the original input orientation. The source NIfTI files remain in place and are not copied.

Generation evaluation uses unresampled canonical patient-space 3-D volumes. Prediction, NCCT and target CTA are clipped to `[-1000, 3000]` with a fixed 4000-HU range. It reports case-level MAE, PSNR, and local 3-D SSIM with a uniform `7x7x7` window and sample covariance. The identity baseline is run with `--identity`. No verified aortic ROI/lumen masks are present for all cases, so ROI scores are omitted.

Classification evaluation requires exact case-ID coverage of the 40 validation cases. It reports fixed threshold 0.5 and, when train-only out-of-fold predictions are supplied, a Youden-J threshold calibrated without validation data. The test split is rejected by the shared manifest reader.
