"""Apply the frozen E16 internal gates and preserve the historical permission boundary."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path('/model/ISCDM-2026')
E16 = ROOT / 'experiments/experiment16_global_anchored_complementary_ensemble'
RESULTS = E16 / 'results'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def gate(group, oof, val, robustness):
    base = oof['G1']; val_base = val['G1']; stress_base = robustness.get('groups', {}).get('G1', {})
    candidate = oof[group]; val_candidate = val[group]; stress = robustness.get('groups', {}).get(group, {})
    checks = {}
    checks['oof_hard_auroc'] = candidate['auroc'] >= base['auroc'] - .0025
    checks['oof_hard_ba'] = candidate['ba'] >= base['ba'] - .0125
    checks['oof_hard_sen'] = candidate['sen'] >= base['sen'] - .025
    checks['oof_hard_spe'] = candidate['spe'] >= base['spe'] - .025
    checks['oof_hard_brier'] = candidate['brier'] <= base['brier'] + .005
    checks['oof_hard_logloss'] = candidate['logloss'] <= base['logloss'] + .03
    checks['oof_e14_g4_auroc'] = candidate['auroc'] >= read(E16/'configs/protocol.json')['selection']['oof_min_vs_e14_g4']['auroc']
    checks['oof_e14_g4_ba'] = candidate['ba'] >= read(E16/'configs/protocol.json')['selection']['oof_min_vs_e14_g4']['ba']
    gains = {
        'A_auroc_gain_005': candidate['auroc'] >= base['auroc'] + .005,
        'B_ba_gain_002_auroc_non_decrease': candidate['ba'] >= base['ba'] + .02 and candidate['auroc'] >= base['auroc'],
        'C_all_discrimination_non_decrease_and_probability_gain': (
            candidate['auroc'] >= base['auroc'] and candidate['ba'] >= base['ba']
            and candidate['sen'] >= base['sen'] and candidate['spe'] >= base['spe']
            and candidate['brier'] <= base['brier'] - .005 and candidate['logloss'] <= base['logloss'] - .02),
    }
    checks['oof_actual_gain'] = any(gains.values())
    checks['val_auroc'] = val_candidate['auroc'] >= .995
    checks['val_acc'] = val_candidate['acc'] >= .975
    checks['val_sen'] = val_candidate['sen'] >= .95
    checks['val_spe'] = val_candidate['spe'] >= .95
    checks['val_brier'] = val_candidate['brier'] <= val_base['brier'] + .01
    checks['val_logloss'] = val_candidate['logloss'] <= val_base['logloss'] + .05
    if stress and stress_base:
        checks['stress_worst_ba'] = stress.get('worst_stress_ba', -1) >= stress_base.get('worst_stress_ba', -1) - .025
        checks['stress_worst_sen'] = stress.get('worst_stress_sen', -1) >= stress_base.get('worst_stress_sen', -1) - .05
        checks['stress_per_condition'] = all(
            stress.get('conditions', {}).get(condition, {}).get('ba', -1) >= stress_base.get('conditions', {}).get(condition, {}).get('ba', -1) - .05
            and stress.get('conditions', {}).get(condition, {}).get('sen', -1) >= stress_base.get('conditions', {}).get(condition, {}).get('sen', -1) - .10
            for condition in ('thickness', 'blur', 'noise_gain'))
    else:
        checks['stress_worst_ba'] = checks['stress_worst_sen'] = checks['stress_per_condition'] = False
    return {'group': group, 'checks': checks, 'gains': gains,
            'internal_pass': all(checks.values()), 'oof': candidate, 'val40': val_candidate,
            'stress': stress, 'baseline_oof': base, 'baseline_val40': val_base}


def append_summary(title, text):
    import fcntl
    path = ROOT / '总结'
    with (ROOT / '.experiment16_summary.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = path.read_text(encoding='utf-8')
        if title in existing: return
        with path.open('a', encoding='utf-8') as stream:
            stream.write(f'\n\n## {title}\n\n{text.rstrip()}\n'); stream.flush(); os.fsync(stream.fileno())


def main():
    protocol = read(E16/'configs/protocol.json')
    oof = read(RESULTS/'oof_metrics.json')['groups']; val = read(RESULTS/'val_metrics.json')['groups']
    robust_path = RESULTS/'robustness_metrics.json'
    robustness = read(robust_path) if robust_path.exists() else {'status':'PENDING','groups':{}}
    candidates = {}
    for group in protocol['selection']['candidates']:
        candidates[group] = gate(group, oof, val, robustness)
    eligible = [group for group, record in candidates.items() if record['internal_pass']]
    if eligible:
        ranking = sorted(eligible, key=lambda group: (
            -oof[group]['internal_score'],
            -candidates[group]['stress'].get('worst_stress_ba', -1),
            -oof[group]['auroc'], oof[group]['brier'], oof[group]['logloss'], group))
        research_candidate = ranking[0]
        research_status = 'UNIQUE_RESEARCH_CANDIDATE'
    else:
        ranking = []
        research_candidate = None
        research_status = 'NO_ELIGIBLE_NEW_CANDIDATE'
    output = {'status':'COMPLETE','at':datetime.now().astimezone().isoformat(timespec='seconds'),
              'protocol_sha256':sha(E16/'configs/protocol.json'),'candidate_rules_sha256':sha(E16/'configs/candidate_freeze.json'),
              'candidate_records':candidates,'eligible_candidates':eligible,'ranking':ranking,
              'research_candidate':research_candidate,'research_status':research_status,
              'historical_gate':{'status':'HISTORICAL_SAFETY_GATE_NOT_AUTHORIZED','development_gate_authorized':False,
                  'reason':'frozen E14/E15 permissions permit descriptive old_Test200 use after configuration freeze only',
                  'candidate_evaluation':'not run'},
              'new_Test80_access':False,'old_Test200_access':False}
    atomic(RESULTS/'selection_predeployment.json',output)
    state=read(E16/'run_state.json');state.update({'stage':'UNIQUE_RESEARCH_CANDIDATE_FROZEN' if research_candidate else 'NO_ELIGIBLE_NEW_CANDIDATE','updated_at':output['at'],'selection_sha256':sha(RESULTS/'selection_predeployment.json'),'research_candidate':research_candidate});atomic(E16/'run_state.json',state)
    append_summary('实验16内部选优冻结（'+output['at']+'）',
        f"完整OOF、Val40和固定扰动门槛完成后，候选状态为`{research_status}`，研究候选为`{research_candidate or 'NONE'}`。"
        "old_Test200 的历史开发安全否决明确未获授权，因此无论内部候选结果如何，本轮不以历史数据替换比赛系统；最终部署默认保留System C。详见`results/selection_predeployment.json`。")
    print(json.dumps({'status':'COMPLETE','research_status':research_status,'research_candidate':research_candidate,'eligible':eligible},ensure_ascii=False),flush=True)


if __name__ == '__main__': main()
