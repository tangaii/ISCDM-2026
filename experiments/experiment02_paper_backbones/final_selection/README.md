# Final selection

The current runnable candidate is the official CTA-GAN `HdGan.Generator`
checkpoint paired with the official FlexiCT-3D pretrained backbone and its
NCCT-only binary head. `infer_ncct_to_cta.py` accepts one NCCT NIfTI and writes
one synthetic CTA NIfTI plus a JSON probability record. The CTA is restored to
the input shape, affine, and orientation. The classifier preprocessing is the
same 1.5 mm, 224 x 160 x 160 physical-space protocol used during G2 training.

`validate_final_system.py` runs the same entry points over all 40 validation
NCCT volumes. It reads paired CTA only after prediction to recompute the common
generation metrics. It writes no patient-level prediction volumes.

G3 AEGIS-ADAPTED, G4 CMTGF-ADAPTED, and G5 LCTfound-ADAPTED have completed
formal 40-case generation evaluation. Their generation results are recorded
in `final_selection/comparison.json`. G4 is retained as a separate joint
framework comparison. G3+FlexiCT and G5+FlexiCT are defined candidate
pipelines, while their additional generated-CTA classifier training was not
run and has no classification metric.

The selected complete system remains G1 plus G2 because G1 has the lowest MAE
and highest SSIM among the completed generation runs, and G2 is the strongest
completed classifier under the common validation protocol.
G2's validation separation is subject to the documented equipment and
acquisition-label confounding audit.
