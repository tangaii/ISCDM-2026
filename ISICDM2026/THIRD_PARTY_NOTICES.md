# Third-Party Notices

The FlexiCT model implementation in `code/classification/flexi_ct` is from the official FlexiCT source repository and is distributed under the included MIT license. The standalone FlexiCT-3D pretrained checkpoint is licensed CC BY-NC-ND 4.0 and is not included. The five classifier checkpoints contain the complete backbone and are strictly loaded with `pretrained=False`, so this external checkpoint is unnecessary for offline inference.

The bundled TotalSegmentator runtime, nnU-Net v2 runtime, SimpleITK runtime, and their Python dependencies retain their distribution metadata and license files under `environment/totalsegmentator_pkgs`. The selected TotalSegmentator `total` task is described as openly available under Apache-2.0 in the official TotalSegmentator repository. The exact model file identities are listed in `configs/final_system.json` and `audit/model_manifest.json`.

The original V5 and classifier source modules are derived from the challenge repository at commit `88de676a8c610669c8b46b27b410969d346e23ba` and the project-audited E10, E11, E13, E14, and E15 source snapshots. The five full challenge checkpoints and V5 generator checkpoints are copied from the corresponding project artifacts, with their SHA256 values preserved.
