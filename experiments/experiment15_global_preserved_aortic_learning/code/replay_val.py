"""Replay reused E14 G2 full members as E15 G1 and record ROI branches."""
from __future__ import annotations

import torch

from data import samples
from metrics import checked_rows,measure_rows
from prediction import load_model,predict,torch_runtime
from settings import E14,RESULTS,atomic_csv,atomic_json,now,require,run_dir,sha256


def main():
    torch_runtime()
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),
            'Val40 replay requires one BF16-capable assigned PPU')
    cohort=samples('val');device=torch.device('cuda:0')
    for seed in (503,1208):
        out=run_dir('G1',seed);out.mkdir(parents=True,exist_ok=True)
        e14=E14/'runs/G2'/f'seed{seed}'
        reference=e14/'val_predictions.csv'
        source=checked_rows(reference,cohort)
        model,ref=load_model('G1',seed,device)
        rows=predict(model,cohort,device,spatial=True)
        require([r['case_id'] for r in rows]==[r['case_id'] for r in source]
                and all(float(a['logit'])==float(b['logit']) for a,b in zip(rows,source,strict=True))
                and all(float(a['probability'])==float(b['probability']) for a,b in zip(rows,source,strict=True)),
                f'E14 G2 to E15 G1 Val40 replay differs for seed {seed}')
        path=out/'val_predictions.csv';atomic_csv(path,rows)
        atomic_json(out/'reference_replay.json',{'status':'PASS','at':now(),'group':'G1','seed':seed,
            'source_weight_path':ref['path'],'source_weight_sha256':ref['sha256'],
            'source_config_sha256':ref['config_sha256'],'source_predictions_sha256':sha256(reference),
            'replayed_predictions_sha256':sha256(path),'n_unique':len(rows),
            'max_abs_full_logit_difference':0.,'global_local_and_spatial_logits_saved':True})
        atomic_json(out/'val_metrics.json',{'status':'COMPLETE','metrics':measure_rows(rows),
            'reference_checkpoint_sha256':ref['sha256'],'predictions_sha256':sha256(path)})
        del model;torch.cuda.empty_cache()
        print('G1 Val40 branch replay PASS',seed,flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
