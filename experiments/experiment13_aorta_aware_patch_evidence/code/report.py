"""Reconcile the formal artifacts, release verified recovery checkpoints and write the frozen report."""
from __future__ import annotations

from collections import Counter
import csv
import json

from settings import (GIB, PROTOCOL, ROOT, append_summary, atomic_json,
                      identity, now, read_json, sha256)

RESULTS = ROOT / 'results'
RUNS = ROOT / 'runs'
GROUPS = tuple(f'G{i}' for i in range(1, 7))
SEEDS = (503, 1208)
MATRIX = ('auroc', 'auprc', 'acc', 'sen', 'spe', 'f1', 'brier', 'logloss', 'ece')
GROUP_TEXT = {
    'G0': 'System C，E12 三 seed V5 等权',
    'G1': '全局 CLS 和跨模态 CLS 差异',
    'G2': 'G1 加主动脉 ROI Token',
    'G3': 'G2 加主动脉周围 3–8 mm Token',
    'G4': 'G3 加主动脉与周围深层 Token 差异',
    'Teacher': '独立真实 CTA 的 Train158 教师',
    'G5': 'G4 加真实 CTA Teacher 的训练期 ROI 蒸馏',
    'G6': 'G5 加同空间成像扰动一致性',
}


def table(columns, rows):
    return '\n'.join(['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def read_optional(path):
    return read_json(path) if path.is_file() else {}


def number(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'


def interval(bounds):
    return '不可估计' if bounds is None else f'[{bounds[0]:+.4f}, {bounds[1]:+.4f}]'


def resources():
    with (RUNS / 'resource_monitor.csv').open(newline='') as source:
        rows = list(csv.DictReader(source))
    events = [json.loads(line) for line in (RUNS / 'task_events.jsonl').read_text().splitlines() if line]
    labeled = [r for r in rows if all(r.get(k) for k in ('current_bytes', 'ppu0_used_mib', 'ppu1_used_mib'))]
    if not labeled:
        raise ValueError('invalid resource telemetry')
    peak = lambda key: max(int(r[key]) for r in labeled)
    tasks = [e for e in events if e['event'] == 'finished']
    training = [r for r in labeled if any(token.startswith(('G', 'Teacher')) for token in r['active'].split())]
    expansion = [event for event in events if event['event'].startswith('expansion_')]
    levels = Counter(row['memory_level'] for row in labeled)
    report = {
        'status': 'PASS' if peak('current_bytes') < 130 * GIB and not peak('oom_kill') else 'FAIL',
        'sample_interval_seconds': 3, 'samples': len(labeled), 'start': labeled[0]['timestamp'],
        'cgroup_version': int(labeled[0]['cgroup_version']), 'memory_limit_bytes': int(labeled[0]['limit_bytes']),
        'peak_cgroup_bytes': peak('current_bytes'), 'peak_anon_bytes': peak('anon_bytes'),
        'peak_file_cache_bytes': peak('file_bytes'), 'memory_levels': dict(levels),
        'oom': {'kernel_counter_supported': bool(labeled[0]['oom_count']),
                'max_oom_count': peak('oom_count') if labeled[0]['oom_count'] else None,
                'max_oom_kill': peak('oom_kill'), 'max_failcnt': peak('failcnt') if labeled[0]['failcnt'] else None,
                'observed_under_oom': peak('under_oom') if labeled[0]['under_oom'] else None},
        'peak_ppu_mib': [peak('ppu0_used_mib'), peak('ppu1_used_mib')],
        'average_training_ppu_util_pct': [sum(int(r[f'ppu{i}_util_pct']) for r in training) / max(1, len(training))
                                         for i in (0, 1)],
        'peak_task_cpu_pct': max(float(r['task_cpu_pct']) for r in labeled),
        'peak_read_mib_s': max(float(r['task_disk_read_mib_s']) for r in labeled),
        'peak_write_mib_s': max(float(r['task_disk_write_mib_s']) for r in labeled),
        'minimum_disk_free_bytes': min(int(r['disk_available_bytes']) for r in labeled),
        'max_simultaneous_trainers_sampled': max((len(r['active'].split()) for r in training), default=0),
        'concurrency_trial': expansion, 'tasks': tasks,
        'e13_checkpoint_page_cache_advice': [e for e in events if e['event'] == 'e13_checkpoint_page_cache_advice'],
        'coverage': '3-second scheduler and post-training phase measurements; initial corpus audits also checked cgroup and disk at case admission.',
        'memory_files': {'v1': ['memory.usage_in_bytes', 'memory.limit_in_bytes', 'memory.stat',
                                 'memory.oom_control', 'memory.failcnt'],
                         'v2': ['memory.current', 'memory.max', 'memory.stat', 'memory.events']},
    }
    atomic_json(RESULTS / 'resource_audit.json', report)
    return report


def verify_runs(existing_cleanup):
    recorded_training = read_json(RESULTS / 'training_summary.json')
    verified = {}
    for group in (*GROUPS, 'Teacher'):
        for seed in SEEDS:
            directory = RUNS / group / f'seed{seed}'
            train = read_optional(directory / 'training.json')
            if train.get('status') != 'COMPLETE':
                continue
            name = f'{group}/seed{seed}'
            proof = read_optional(directory / 'checkpoint_verification.json')
            artifacts = ('config.json', 'epoch_metrics.json', 'best.pt', 'best.sha256', 'train.log', 'resource_summary.json')
            artifacts += () if group == 'Teacher' else ('val_metrics.json', 'val_predictions.csv')
            if any(not (directory / file).is_file() for file in artifacts):
                raise ValueError(f'formal artifacts missing for {name}')
            cfg = read_json(directory / 'config.json')
            digest = sha256(directory / 'best.pt')
            if ((train['step'], train['epoch'], train['n_unique_train'], train['samples_seen']) != (600, 15, 158, 2400)
                    or proof.get('status') != 'PASS' or proof['checkpoint_sha256'] != digest
                    or proof['recovery_checkpoint']['status'] != 'PASS'
                    or digest != train['weight_sha256'] or digest != (directory / 'best.sha256').read_text().split()[0]
                    or cfg['source_protocol_sha256'] != sha256(PROTOCOL)
                    or max(train['backbone_parameter_probe_l2'].values()) <= 0):
                raise ValueError(f'formal weight, recovery or budget verification failed at {name}')
            if group != 'Teacher':
                if set(train['validation']) != {'200', '400', '600'} or proof['n_val_reproduced'] != 40:
                    raise ValueError(f'Val40 checkpoint coverage is incomplete for {name}')
            verified[name] = {'training': train, 'config_sha256': sha256(directory / 'config.json'),
                              'checkpoint_verification': proof, 'resource': read_json(directory / 'resource_summary.json'),
                              'historical_metrics': read_optional(directory / 'old_test_metrics.json')}
    if any(g['seeds'][str(seed)] and f'{group}/seed{seed}' not in verified
           for group, g in recorded_training['groups'].items() for seed in SEEDS):
        raise ValueError('training scheduler and completed artifact directory disagree')
    for seed in SEEDS:
        refs = [v['training'] for key, v in verified.items() if key.endswith(f'seed{seed}') and not key.startswith('Teacher/')]
        if refs and len({t['initial_head_sha256'] for t in refs}) != 1:
            raise ValueError(f'AAER student modules initialized differently between arms for seed{seed}')
    cleanup = dict(existing_cleanup.get('removed', {}))
    for name in verified:
        file = RUNS / name / 'latest.pt'
        if file.is_file():
            size = file.stat().st_size
            file.unlink()
            cleanup[name] = {'path': str(file), 'bytes': size, 'removed_at': now(),
                             'basis': '600-step best strict reload + SHA256 + verified AdamW/RNG recovery payload'}
    atomic_json(RESULTS / 'checkpoint_cleanup.json', {'removed': cleanup, 'total_bytes': sum(x['bytes'] for x in cleanup.values())})
    atomic_json(RESULTS / 'verified_runs.json', {'verified': verified, 'training': recorded_training})
    return verified, recorded_training, cleanup


def metrics_table(record, ensembles_only=False):
    lookup = record.get('metrics', {})
    if not lookup:
        return '该队列的正式评价状态为 PARTIAL。'
    order = ['System C', 'E11 G2-C 503', 'E11 G2-C 1208']
    for name in GROUPS:
        order.append(name)
        if not ensembles_only:
            order.extend(f'{name} seed{seed}' for seed in SEEDS)
    return table(('系统', 'N（阳/阴）', 'AUROC', 'AUPRC', 'ACC', 'SEN', 'SPE', 'F1', 'Brier', 'LogLoss', 'ECE'),
        ([name, f'{m["n"]}（{m["positive"]}/{m["negative"]}）', *[number(m[key]) for key in MATRIX]]
         for name in order if (m := lookup.get(name))))


def pairs_table(record):
    comparisons = record.get('vs_System_C')
    if not comparisons:
        return '配对统计状态为 PARTIAL。'
    entries = []
    for label in GROUPS:
        if label not in comparisons:
            continue
        m = comparisons[label]
        d = m['point_difference_candidate_minus_System_C']
        c = m['correctness']
        entries.append((label, f'{d["auroc"]:+.4f}', interval(m['patient_bootstrap_95pct']['auroc']),
                        interval(m['hospital_cluster_bootstrap_95pct']['auroc']), number(m['mcnemar_exact_p']),
                        f'{c["candidate_only"]}/{c["System_C_only"]}/{c["joint_error"]}',
                        number(m['probability_correlation']['pearson']), f'{d["brier"]:+.4f}', f'{d["logloss"]:+.4f}'))
    return table(('组别', 'ΔAUROC', '患者 95% CI', '医院 95% CI', 'McNemar p', '独有正确（组/C）/共同错',
                  'Pearson r', 'ΔBrier', 'ΔLogLoss'), entries)


def mechanism_text(val, record, teacher):
    main = record.get('fixed_model_mechanisms', {})
    metrics = val.get('metrics', {})
    rows = []
    interpretation = []
    for group, comparator, action, branch in (
        ('G2', 'G1', '主动脉 ROI', 'aorta'), ('G3', 'G2', '3–8 mm 周围上下文', 'peri'),
        ('G4', 'G3', '跨模态局部 Feature Delta', 'delta'), ('G5', 'G4', '真实 CTA Teacher', None),
        ('G6', 'G5', '成像扰动一致性', None)):
        if group not in metrics or comparator not in metrics:
            rows.append((action, f'{group} 对 {comparator}', '—', '—', '—', '—'))
            continue
        m, q = metrics[group], metrics[comparator]
        masked = main[group].get(f'mask_{branch}', {})
        if masked:
            gain = m['auroc'] - q['auroc']
            direction = '提高' if gain > 1e-12 else '降低' if gain < -1e-12 else '持平'
            auc = masked['delta_auroc_vs_full']
            loss = masked['delta_logloss_vs_full']
            supported = auc < -1e-12 or loss > 1e-12
            evidence = '支持该分支在其固定模型中有实际贡献' if supported else '分支屏蔽实验未显示正向贡献'
            interpretation.append(f'{action}加入后的组间 AUROC {direction}。{evidence}。')
        rows.append((action, f'{group} 对 {comparator}', f'{m["auroc"] - q["auroc"]:+.4f}',
                     f'{m["logloss"] - q["logloss"]:+.4f}',
                     '—' if not masked else f'{masked["delta_auroc_vs_full"]:+.4f}',
                     '—' if not masked else f'{masked["delta_logloss_vs_full"]:+.4f}'))
    result = table(('机制', '相邻组', '组间 ΔAUROC', '组间 ΔLogLoss', '屏蔽 ΔAUROC', '屏蔽 ΔLogLoss'), rows)
    result += '\n\n组间差异为后组减前组，屏蔽差异为同一个权重下的屏蔽预测减完整预测。各组双 seed 从同一初始化起点独立拟合。'
    if interpretation:
        result += '\n\n' + ' '.join(interpretation)
    if teacher:
        rows = [(seed, group, v['n'], number(m['mean_cosine']), f'{m["mean_cosine_gain_vs_G4"]:+.4f}')
                for seed, v in teacher.items() for group, m in v['groups'].items()]
        result += '\n\n' + table(('seed', '模型', 'Train158 N', '平均 Teacher ROI 余弦', '平均变化 vs G4'), rows)
        result += '\n\n真实 CTA 余弦测量只在 Train158 完成，反映教师相似性及训练机制。'
        if 'G5' in metrics and 'G4' in metrics:
            a, b = metrics['G5'], metrics['G4']
            result += (f' G5 相对 G4 的 Val40 诊断 AUROC 为 {a["auroc"]:.4f} 对 {b["auroc"]:.4f}，'
                       f'LogLoss 为 {a["logloss"]:.4f} 对 {b["logloss"]:.4f}。')
    if main:
        rows = []
        for label in GROUPS:
            if label not in main:
                continue
            stresses = [main[label][f'stress_{stress}'] for stress in ('thickness', 'blur', 'noise_gain')]
            rows.append([label, *[f'{v["mean_abs_probability_shift"]:.4f} / {v["class_flips"]} / {v["metrics"]["auroc"]:.4f}'
                                   for v in stresses]])
        result += '\n\n各格为平均绝对概率偏移、0.5 分类翻转数和 AUROC。\n\n'
        result += table(('组别', '层距', '模糊', '噪声与 HU 强度'), rows)
        if 'G5' in main and 'G6' in main:
            x, y = (main[g] for g in ('G5', 'G6'))
            result += ('\n\nG6 相对 G5 的平均绝对概率偏移变化，按层距、模糊、噪声顺序分别为 ' +
                       '、'.join(f'{y[k]["mean_abs_probability_shift"] - x[k]["mean_abs_probability_shift"]:+.4f}'
                                for k in ('stress_thickness', 'stress_blur', 'stress_noise_gain')) + '。')
    return result


def subgroup_text(split, challenger):
    s = read_optional(RESULTS / f'{split}_subgroups.json').get('strata', {})
    if not s:
        return '亚组分析状态为 PARTIAL。'
    rows = []
    for dimension in ('equipment', 'spacing', 'hospital'):
        for name, item in s[dimension].items():
            def cells(key):
                m = item['metrics'].get(key, {})
                return f'{number(m.get("auroc"))} / {number(m.get("acc"))}'
            rows.append((dimension, name, item['n'], item['positive'], item['negative'], cells('System C'), cells(challenger)))
    return table(('亚组', '值', 'N', '阳性', '阴性', 'System C AUROC / ACC', f'{challenger} AUROC / ACC'), rows)


def selection_text(selection, val, old):
    metrics = val.get('metrics', {})
    if not metrics:
        return 'Val40 比较状态为 PARTIAL。'
    order = selection['val40_group_order']
    best = order[0] if order else None

    def ordering(record, valid):
        subset = record.get('metrics', {})
        return sorted(valid, key=lambda x: (-subset[x]['auroc'], -subset[x]['acc'], subset[x]['logloss'], x))

    top = ordering(val, [g for g in ['System C','E11 G2-C 503','E11 G2-C 1208', *GROUPS] if g in metrics])[0]
    hm = old.get('metrics', {})
    old_candidates = ordering(old, [g for g in ['System C','E11 G2-C 503','E11 G2-C 1208',*GROUPS] if g in hm]) if hm else []
    result = [f'Val40 依照 AUROC、ACC、LogLoss 顺序排名的新组首位是 **{best}**，纳入两个 E11 对照及 System C 后首位是 **{top}**。']
    if best:
        b, c = metrics[best], metrics['System C']
        result.append(f'{best} 对 System C 的 Val40 AUROC 差 {b["auroc"] - c["auroc"]:+.5f}，'
                      f'ACC 差 {b["acc"] - c["acc"]:+.3f}，LogLoss 差 {b["logloss"] - c["logloss"]:+.4f}。')
    if old_candidates:
        leader, base = old_candidates[0], hm['System C']
        value = hm[leader]
        result.append(f'历史 old_Test200 按同一顺序首位为 **{leader}**，'
                      f'AUROC {value["auroc"]:.5f}、ACC {value["acc"]:.3f}，'
                      f'System C 分别为 {base["auroc"]:.5f} 与 {base["acc"]:.3f}。历史队列用于描述性比较。')
    deployed = selection['final_system']
    if deployed in hm and deployed != 'System C':
        selected, base = hm[deployed], hm['System C']
        paired = read_optional(RESULTS / 'old_test_paired_statistics.json').get('vs_System_C', {}).get(deployed, {})
        ci = paired.get('patient_bootstrap_95pct', {}).get('auroc')
        result.append(f'{deployed} 对 System C 的历史 AUROC 差为 {selected["auroc"] - base["auroc"]:+.5f}，'
                      f'患者配对 95% CI {interval(ci)}。固定 0.5 时，两者 ACC 为 '
                      f'{selected["acc"]:.3f} 对 {base["acc"]:.3f}，SEN 为 {selected["sen"]:.3f} 对 {base["sen"]:.3f}，'
                      f'SPE 为 {selected["spe"]:.3f} 对 {base["spe"]:.3f}。'
                      f'{deployed} 的 Brier 与 LogLoss 差分别为 {selected["brier"] - base["brier"]:+.4f} '
                      f'和 {selected["logloss"] - base["logloss"]:+.4f}。'
                      '历史结果显示阈值下的敏感性、正确率和概率损失偏向 System C。')
    eligible = selection['eligible_local_groups']
    tests = selection['independent_acceptance']
    result.append(f'通过 Val40 数值与机制门槛的组为 {", ".join(eligible) or "无"}。'
                  f'独立 AAER 验收组为 {tests.get("AAER", {}).get("candidate", "无")}，'
                  f'状态 {tests.get("AAER", {}).get("status", "NOT_RUN")}。')
    result.append(f'最终提交系统为 **{selection["final_system"]}**。'
                  f'System C 的 E12 权重配置和正式入口保留为回退，本轮独立验收状态 {tests["System C"]["status"]}。')
    return '\n\n'.join(result)


def main():
    verified, training, cleanup = verify_runs(read_optional(RESULTS / 'checkpoint_cleanup.json'))
    resource = resources()
    selection = read_json(RESULTS / 'final_selection.json')
    audit = read_json(RESULTS / 'audit.json')
    hist_audit = read_optional(RESULTS / 'historical_audit.json')
    val = read_optional(RESULTS / 'val_metrics.json')
    old = read_optional(RESULTS / 'old_test_metrics.json')
    val_pair = read_optional(RESULTS / 'val_paired_statistics.json')
    old_pair = read_optional(RESULTS / 'old_test_paired_statistics.json')
    mechanisms = read_optional(RESULTS / 'val_mechanisms.json')
    teacher = {seed: m for seed in SEEDS if (m := read_optional(RESULTS / f'teacher_mechanism_seed{seed}.json'))}
    acceptance = selection['independent_acceptance']
    remaining = []
    for group, record in training['groups'].items():
        if record['status'] != 'COMPLETE':
            remaining.append(f'{group} {record["status"]}')
    evaluated = {key for key, value in verified.items()
                 if value['historical_metrics'].get('status') == 'COMPLETE'
                 and value['historical_metrics']['metrics']['n'] == 200}
    expected_old = {key for key in verified if not key.startswith('Teacher/')}
    if hist_audit.get('status') != 'PASS' or not old or evaluated != expected_old:
        remaining.append('历史 old_Test200 全队列评价 PARTIAL')
    if any(result.get('status') != 'PASS' for result in acceptance.values()):
        remaining.append('独立推理验收 PARTIAL')
    if resource['status'] != 'PASS':
        remaining.append('资源审计 PARTIAL')
    if len(teacher) != 2 and training['groups']['G5']['status'] == 'COMPLETE':
        remaining.append('Teacher 局部特征双 seed 机制检验 PARTIAL')
    incomplete_core = any(training['groups'][g]['status'] != 'COMPLETE' for g in GROUPS[:4])
    incomplete_fit = any(r['status'] == 'PARTIAL' for r in training['groups'].values())
    status = ('PARTIAL' if incomplete_core or incomplete_fit or not val or
              any(r.get('status') != 'PASS' for r in acceptance.values()) or resource['status'] != 'PASS'
              else 'COMPLETE_WITH_LIMITATIONS' if remaining else 'COMPLETE_AUDITED')
    challenger = (selection['preferred_challenger'] or selection['acceptance_challenger']
                  or next(iter(selection['val40_group_order']), 'System C'))
    index = table(('组别', '设置', '训练状态'), ((g, text, 'REFERENCE' if g == 'G0' else training['groups'][g]['status'])
                        for g, text in GROUP_TEXT.items()))
    budget = table(('组别/seed', 'PPU', '更新/轮次', '用时 s', '末步损失', '进程保留显存 GiB', '权重 SHA256'), [
        (key, v['training']['physical_ppu'], f'{v["training"]["step"]}/{v["training"]["epoch"]}',
         number(v['training']['seconds'], 1), number(v['training']['last_update_loss']),
         number(v['training']['peak_ppu_reserved_bytes'] / GIB, 2), v['training']['weight_sha256'])
        for key, v in verified.items()])
    phase_tail = '全部预设训练、评价、机制分析和独立推理验收均有审计产物。' if not remaining else '；'.join(remaining)
    curr_gib = resource['peak_cgroup_bytes'] / GIB
    anon_gib, file_gib = (resource[f'peak_{name}_bytes'] / GIB for name in ('anon', 'file_cache'))
    disk_gib = resource['minimum_disk_free_bytes'] / GIB
    ppu0, ppu1 = [n / 1024 for n in resource['peak_ppu_mib']]
    gain = resource['concurrency_trial']
    overlap = ('四任务试运行获准，采样更新吞吐从 '
               f'{gain[0]["single_updates_s"]:.2f} 提升至 {gain[1]["aggregate_updates_s"]:.2f} 更新/秒。'
               if len(gain) >= 2 and gain[1]['event'] == 'expansion_retained' else
               '四任务试运行以任务监控日志为准。')
    data_rows = []
    splits = {**audit['splits'], **hist_audit.get('splits', {})}
    for entry in splits.values():
        data_rows.append((entry['name'], len(entry['cases']), entry['labels'].get('1', 0), entry['labels'].get('0', 0),
                          len(entry['hospitals']), sum(bool(v['packed_mask']) for v in entry['cases'].values())))
    coverage = table(('队列', '已核验 N', '阳性', '阴性', '医院数', '复用 E10 打包掩膜'), data_rows)
    resource_text = (f'正式阶段 cgroup 峰值 {curr_gib:.2f} GiB，匿名内存和页缓存的各自采样峰值 '
                      f'{anon_gib:.2f} 与 {file_gib:.2f} GiB。PPU 0 与 1 的设备显存峰值 '
                      f'{ppu0:.2f} 与 {ppu1:.2f} GiB。最小磁盘余量 {disk_gib:.2f} GiB，'
                      f'OOM Kill {resource["oom"]["max_oom_kill"]}。{overlap} ')
    report = f'''# 实验13 AAER · Aorta-Aware Evidence and Robustness Learning

状态 **{status}**，冻结于 {now()}（北京时间）。

## 队列、谱系和实验设置

{coverage}

病例白名单来自 E10，逐例核对 selected_cases.csv 授权行。复用 E08 NCCT、E10 V5 和 E10/E11 核验的 NCCT-only 主动脉先验。22 例 Train/Val V5 使用已审计的 E11 原生 HU 哈希及 NIfTI 空间记录，对应的既有分类视图完成 SHA256 核验。其余 176 例核验现存原生 V5 NIfTI。V5 权重沿袭既有 Train160 生成器，本轮分类与真实 CTA Teacher 均在固定 Train158 上拟合。真实 CTA 的文件身份、gzip 完整性与配准审计结果为 {audit['teacher']['status']}。new_Test80 全程未访问。

E10 G5-B 的原始 HU 差异掩膜方案同预算 Val40 AUROC 为 0.98875，G5-A 为 0.99750。本轮使用单套共享官方 FlexiCT-3D 主干。实测空间 14×10×10，1,400 个深层 Token，嵌入维度 864。始终对 1.5 mm 网格上的主动脉内部和 3–8 mm 外环计算 16³ Patch 的软占据率。各组使用同一模块初始化顺序及分类头宽度，按组切换门控分支。

{index}

两 seed 的固定预算均为 600 个 AdamW 更新、15 个 epoch、BF16、累积有效 batch 4。每轮包含 158 个唯一病例，按当轮排列重复前两个病例补足最后一组。正式权重为第 600 步。第 200、400、600 步的 Val40 结果均已保存。所有判定阈值固定为 0.5，使用原生概率。组级概率为两个 seed 等权均值。AUPRC 使用平均精确率定义，ECE 采用 10 个等宽区间。

{budget}

## Val40

{metrics_table(val)}

## 历史 old_Test200

{metrics_table(old)}

历史集在训练、Val40 选优、独立推理和配置封存之后一次性评价。冻结依据、固定阈值和权重哈希见 [历史评价冻结记录](configs/historical_evaluation_freeze.json)。

## 和 System C 的患者配对比较

Val40 为单医院 40 人，按医院抽样 2,000 次只能重复同一中心，因此无法估计中心间区间。历史 old_Test200 包含 {old_pair.get('bootstrap', {}).get('hospital_count', '—')} 个医院，医院聚类区间仍受中心数量和病例分布限制。患者与医院 Bootstrap 均为 2,000 次。配对误差、各组独有正确及共同错误病例、Pearson、Spearman 与损失差异的全量结果见 [配对统计](results/paired_statistics.json)。

### Val40

{pairs_table(val_pair)}

### old_Test200

{pairs_table(old_pair)}

### 历史亚组

{subgroup_text('old_test', challenger)}

设备、医院和层距存在重合，结果描述这些队列中的差异。单中心 Val40 无法验证跨医院泛化。分层病例数较小，亚组 AUROC 易受少数病例影响。两队列每个模型的全部亚组结果见 [Val40 亚组](results/val_subgroups.json)及 [old_Test200 亚组](results/old_test_subgroups.json)。

## 局部证据、Teacher 和鲁棒性

{mechanism_text(val, mechanisms, teacher)}

## 选优与部署

{selection_text(selection, val, old)}

晋级容忍度在任何正式训练前写入协议。相对 System C，AUROC 的下限为 −0.005、ACC −0.025、SEN 与 SPE 各 −0.05，Brier 与 LogLoss 的最大恶化为 0.01 与 0.05。晋级还需固定分支屏蔽贡献、独立推理及公开输入规则通过。两例独立验收重用已核验的原生 V5 NIfTI，现场核验几何、HU、NCCT 先验及分类概率。本轮沿用 E11 的 V5 生成入口。训练期 Teacher 权重与真实 CTA 均未输入部署流程。相关记录见 [最终系统配置](configs/final_system.json)及 [推理验收](results/inference_acceptance.json)。可用输入根据公开赛题核验。 [ISICDM-2026 Challenge 4](https://www.imagecomputing.org/isicdm2026/#/Challenge/Four)

## 资源与完成状态

{resource_text}全过程使用 cgroup v1 对应计数器区分匿名内存、页缓存与 OOM 事件。核验完成后清理 {len(cleanup)} 个 E13 恢复 checkpoint，共 {sum(x['bytes'] for x in cleanup.values()) / GIB:.2f} GiB，保留正式权重和核验结果。{phase_tail} 见 [资源审计](results/resource_audit.json)与 [训练记录](results/verified_runs.json)。
'''
    tmp = ROOT / '.report.md.tmp'
    tmp.write_text(report, encoding='utf-8')
    tmp.replace(ROOT / 'report.md')
    compact = f'''状态 **{status}**。E13 AAER 在 Train158 和 Val40 使用共享官方 FlexiCT-3D，以软占据权重提取主动脉及 3–8 mm 周围 Patch Token，并评估深层跨模态差异、训练期真实 CTA 蒸馏和成像扰动一致性。

{index}

### Val40（模型级）

{metrics_table(val, ensembles_only=True)}

### old_Test200（历史开发比较）

{metrics_table(old, ensembles_only=True)}

old_Test200 与 System C 配对的 AUROC 差、Bootstrap 区间、McNemar 及独有正确/共同错误如下。

{pairs_table(old_pair)}

{selection_text(selection, val, old)}

{resource_text}{phase_tail} new_Test80 全程未访问。

E13 目录为 `experiments/experiment13_aorta_aware_patch_evidence/`。详见 `report.md`、`results/paired_statistics.json` 与 `configs/final_system.json`。'''
    append_summary('实验13 AAER 最终结果、资源审计及部署冻结', compact)
    if val_pair:
        append_summary('实验13 AAER Val40 配对统计与历史差异补充',
                       pairs_table(val_pair) + '\n\n' + selection_text(selection, val, old) +
                       '\n\nVal40 仅一个医院，医院重采样只能重复该中心。'
                       '历史 old_Test200 有九个医院，用于队列比较，部署配置是在历史评价前封存的。')
    final = read_json(ROOT / 'run_state.json')
    final.update(status=status, phase='FROZEN', updated_at=now(), selected_system=selection['final_system'],
                 remaining=remaining, report=str(ROOT / 'report.md'), report_sha256=sha256(ROOT / 'report.md'),
                 final_system_config=selection['config'], final_system_config_sha256=selection['config_sha256'],
                 verified_best_weights=len(verified), new_Test80_access=False)
    atomic_json(ROOT / 'run_state.json', final)
    provenance_path = ROOT / 'provenance.json'
    provenance = read_json(provenance_path)
    provenance.update({'formal_reports': {name: identity(RESULTS / name, sha256(RESULTS / name))
                       for name in ('audit.json', 'teacher_audit.json', 'historical_audit.json', 'official_rules.json',
                                    'final_selection.json', 'inference_acceptance.json') if (RESULTS / name).is_file()},
                       'frozen_code': {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / 'code').glob('*.py'))},
                       'frozen_at': final['updated_at']})
    atomic_json(provenance_path, provenance)
    print(status, selection['final_system'], 'best checkpoints', len(verified), flush=True)


if __name__ == '__main__':
    main()

