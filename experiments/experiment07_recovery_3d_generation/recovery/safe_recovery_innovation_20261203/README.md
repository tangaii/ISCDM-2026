# Experiment 07 recovery increment

This folder contains a sanitized code and aggregate-results snapshot for the active ISICDM 2026 Challenge 4 recovery experiment. It contains no patient images, patient-level labels, case IDs, model checkpoints, or cache files.

The training code reads cohort exclusions from a local private recovery file. That file is intentionally not part of this public backup. Provide the verified cohort exclusions through the project's authorized private setup before running Train158.

The fixed Test200 reference masks are CTA-derived TotalSegmentator aorta proxies used only for local evaluation. They are not official true/false lumen annotations, are not model inputs, and the local HU and SSIM settings are not official-equivalent because the organizer has not released the evaluator. The official newly published Test80 was not available and was not processed.

Core G1/G4 weights are held in a verified private Drive folder. This public increment contains no weights. The training code imports baseline modules and official vendor sources already present in the parent Experiment 07 source tree.
