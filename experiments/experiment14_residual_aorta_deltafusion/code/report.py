"""Publish the E14 study report, reproducibility references and final workspace state."""
from __future__ import annotations

import argparse
import csv
from itertools import groupby
import statistics

from settings import (CONFIGS, E12, E13, GIB, GROUPS, PROJECT, PROTOCOL, RESULTS, ROOT, RUNS,
                      SEEDS, append_summary, atomic_json, now, read_json, require, run_dir,
                      save_text, sha256, state)

METHODS = {
    'System C': 'E12 冻结的 E10 DeltaFusion 三 seed',
    'E13 G4': 'E13 冻结的 AAER 与真实 CTA Teacher',
    'E13 G5': 'E13 AAER 与单路 BCE 加一致性',
    'E13 G6': 'E13 AAER 与 Teacher 加一致性',
    'G1': 'E10 原始 DeltaFusion 同预算重训',
    'G2': 'G1 加主动脉 ROI 残差',
    'G3': 'G2 加 Pool(abs(Patch Delta))',
    'G4': 'G3 加真实 CTA Teacher',
    'G5': 'G3 加双视图 BCE 与 JS',
    'G6': 'G3 加真实 CTA Teacher、双视图 BCE 与 JS',
}
STANDARD = ('auroc','auprc','acc','sen','spe','f1','ba','brier','logloss','ece')
LABELS = ('AUROC','AUPRC','ACC','SEN','SPE','F1','BA','Brier','LogLoss','ECE')
REFS = ('System C','E13 G4','E13 G5','E13 G6')
FACTORS = {
    'local_residual':'主动脉局部残差',
    'absolute_delta':'Patch 绝对差异',
    'teacher':'Teacher',
    'robust_without_teacher':'无 Teacher 的双视图训练',
    'robust_with_teacher':'Teacher 条件下加入双视图训练',
    'teacher_with_robust':'双视图条件下加入 Teacher',
    'joint':'Teacher 与双视图联合',
}
STRESS = {'thickness':'层间距', 'blur':'低通模糊', 'noise_gain':'噪声与 HU gain/bias'}


def f(value, places=5):
    return '—' if value is None else f'{value:.{places}f}'


def d(value, places=5):
    return '—' if value is None else f'{value:+.{places}f}'


def line(fields):
    return '| ' + ' | '.join(str(x) for x in fields) + ' |'


def header(title, fields):
    return [f'### {title}', '', line(fields), line(['---']*len(fields))]


def values(record, fields=STANDARD):
    return [f(record.get(name)) for name in fields]


def confusion(record):
    return '/'.join(str(record[k]) for k in ('tn','fp','fn','tp'))


def ci(metric):
    pair = (metric or {}).get('ci95_percentile')
    return f'[{d(pair[0])}, {d(pair[1])}]' if pair else '—'


def available(path):
    return read_json(path) if path.is_file() else {}


def resources_for(stage):
    """Measure rates over unchanged active queues, including intervals with zero updates."""
    with (RUNS/f'{stage}_resource_monitor.csv').open(newline='') as stream:
        samples = list(csv.DictReader(stream))
    windows = []
    for label, segment in groupby(samples, lambda row: row['active']):
        run = list(segment)
        t = float(run[-1]['elapsed_seconds'])-float(run[0]['elapsed_seconds'])
        tasks = label.split()
        if t < 12. or not tasks:
            continue
        steps = int(run[-1]['updates_total'])-int(run[0]['updates_total'])
        io = int(run[-1]['read_bytes_active'])-int(run[0]['read_bytes_active'])
        writes = int(run[-1]['write_bytes_active'])-int(run[0]['write_bytes_active'])
        cpu = float(run[-1]['cpu_seconds_active'])-float(run[0]['cpu_seconds_active'])
        windows.append({'jobs':tasks,'n':len(tasks),'seconds':t,'logged_updates':steps,'updates_per_second':steps/t,
                        'device_mean_util_pct':[statistics.fmean(int(item[f'ppu{p}_util']) for item in run) for p in (0,1)],
                        'process_threads_max':max(int(item['cpu_threads_active']) for item in run),
                        'cpu_seconds_per_second':max(0.,cpu/t), 'read_mib_s':max(0.,io/t/2**20),
                        'write_mib_s':max(0.,writes/t/2**20)})
    return {'monitor_snapshots':len(samples), 'longest_sample_gap_s':max(
        (float(b['elapsed_seconds'])-float(a['elapsed_seconds'])
         for a,b in zip(samples,samples[1:]) if float(b['elapsed_seconds'])>=float(a['elapsed_seconds'])),default=0.),
        'windows': windows}


def training_rows():
    planned = [(run_dir(g,s),g,s,None) for g in GROUPS for s in SEEDS]
    candidates = available(CONFIGS/'candidate_freeze.json').get('candidates',[])
    for fold in range(1,6):
        for group in [*candidates, *(['Teacher'] if any(g in ('G4','G6') for g in candidates) else [])]:
            for seed in SEEDS:
                planned.append((run_dir(group,seed,fold), group, seed, fold))
    for directory, group, seed, fold in planned:
        train = available(directory/'training.json')
        verification = available(directory/'checkpoint_verification.json')
        yield {'directory':directory,'group':group,'seed':seed,'fold':fold,'training':train,
               'verification':verification,'status':train.get('status', 'PARTIAL' if (directory/'progress.json').exists() else 'NOT_RUN')}


def cleanup(records):
    candidates = []
    for job in records:
        if job['status'] != 'COMPLETE':
            continue
        directory = job['directory']
        src, final = (directory/name for name in ('recovery.pt','best.pt'))
        if not src.exists():
            continue
        require(src.resolve()==src and src.is_relative_to(RUNS) and final.resolve()==final and final.is_file(),
                'refusing removal outside completed E14 jobs')
        train, verify = job['training'], job['verification']
        require(verify['status']=='PASS' and verify['weight_sha256']==train['weight_sha256']
                == (directory/'best.sha256').read_text().split()[0]
                and sha256(final)==train['weight_sha256'], 'completed formal checkpoint does not verify')
        candidates.append((src,src.stat().st_size))
    for src,_ in candidates:
        src.unlink()
    receipt = RESULTS/'cleanup.json'
    before = available(receipt)
    paths = before.get('removed_recovery_checkpoints',[]) + [str(p.relative_to(ROOT)) for p,_ in candidates]
    result = {'at': now(), 'removed_recovery_checkpoints':paths,
              'bytes_released':before.get('bytes_released',0)+sum(n for _,n in candidates),
              'all_fixed_final_checkpoints_retained':True}
    atomic_json(receipt,result)
    return result


def val_table(items):
    out = header('表1 全量 Val40', ['组别与方法','成员',*LABELS,'TN/FP/FN/TP'])
    for group in (*REFS,*GROUPS):
        result = items.get(group)
        if not result:
            out.append(line([f'{group} · {METHODS[group]}','NOT_RUN', *(['—']*11)]))
            continue
        for seed, m in result['seed_metrics'].items():
            out.append(line([group, seed, *values(m), confusion(m)]))
        m = result['ensemble']
        out.append(line([f'**{group} · {METHODS[group]}**','**等权**',*values(m),confusion(m)]))
    return out


def oof_table(groups):
    out = header('表2 分类器级五折 OOF', ['组别','范围','独立折外患者','折内训练例数',*LABELS,'TN/FP/FN/TP'])
    for group,item in groups.items():
        for n, one in item.get('folds',{}).items():
            m=one['ensemble']
            out.append(line([group, f'第 {n} 折',one['held_n'],one['train_n'],*values(m),confusion(m)]))
        for seed,m in item.get('seed_metrics',{}).items():
            out.append(line([group,f'seed {seed} 五折',m['n'],'—',*values(m),confusion(m)]))
        if item['status']=='COMPLETE':
            m=item['ensemble']
            out.append(line([f'**{group}**','**双 seed 五折**', item['n_unique'],'—',*values(m),confusion(m)]))
        else:
            out.append(line([group,item['status'],item['n_available'],'—',*(['—']*11)]))
    return out


def calibration_table(cal):
    out = header('表3 概率校准与 Val40 确认',
                 ['组别','Val40 概率',*LABELS,'a','b','等效原始阈值','Val40 启用判定'])
    for group,item in cal.items():
        params = item.get('parameters',{})
        for key,m in item.get('val',{}).items():
            if key not in ('raw','calibrated'):
                continue
            fit = key=='calibrated' and params['status']=='FIT'
            out.append(line([group, 'Platt' if fit else '原始',*values(m),
                             f(params.get('slope')) if fit else '—', f(params.get('intercept')) if fit else '—',
                             f(params.get('raw_decision_probability') if fit else .5), item['status']]))
    out.extend(['',
        'Platt 在完整双 seed OOF 等权概率上一次拟合，正斜率约束和 L2=0.01 已预先冻结。表中启用判定独立于最终晋级。'
        'OOF 校准后仅为拟合诊断，Val40 确认使用全量模型。所有实际分类阈值为 0.5。'])
    for group,item in cal.items():
        checks = item.get('checks',{})
        failed = [key for key, check in checks.items() if not check]
        change = item.get('val',{}).get('auc_diagnostics',{})
        if checks:
            out.append(f'{group} 的未满足校准条件为 {", ".join(failed) or "无"}。'
                       f'排序 AUROC 变化 {d(change["rank_auroc_change"])}，Val40 输入剪裁 {change["val_inputs_clipped"]} 例。')
    return out


def historical_table(hist):
    out = header('表4 冻结后的 old_Test200', ['系统','用途',*LABELS,'TN/FP/FN/TP'])
    systems = hist.get('systems',{})
    for group in (*REFS,*GROUPS):
        if group not in systems:
            continue
        m=systems[group]
        out.append(line([group,'历史冻结参照' if group in REFS else 'E14 原始等权',*values(m),confusion(m)]))
        if group+' Platt' in systems:
            m=systems[group+' Platt']
            out.append(line([group+' Platt','冻结参数描述，'+('Val40 允许' if hist['calibration_is_deployed'][group]
                                                               else 'Val40 禁用'),*values(m),confusion(m)]))
    out.extend(['',
        'old_Test200 评价在模型选择及部署配置冻结后进行。历史 V5 生成指标沿用 ROI MAE 107.742 HU、'
        'ROI PSNR 30.837 dB 和 ROI SSIM 0.767310。AUPRC 为平均精度，ECE 使用 10 个等宽概率区间。'])
    if systems:
        out.extend(header('历史概率与 ROC 工作点', ['系统','阳性/阴性平均 log-odds','≥0.9 置信错误','占全部错误',
                                                       'SEN@SPE85%','SPE@SEN89%','seed 概率 Pearson']))
        for name,m in hist['probability_profiles'].items():
            corr=', '.join(f(v['pearson'],3) for v in m['seed_probability_correlation'].values()) or '—'
            out.append(line([name,f(m['positive']['mean'],3)+' / '+f(m['negative']['mean'],3),
                             m['high_confidence_error_n'],f(m['high_confidence_fraction_of_errors'],3),
                             f(m['sen_at_spe85_interpolated'],4),f(m['spe_at_sen89_interpolated'],4),corr]))
        clipped={name:m['numeric']['logloss_clipped'] for name,m in systems.items() if m['numeric']['logloss_clipped']}
        out.extend(['','ROC 工作点使用历史 ROC 插值作描述。完整概率与排序并列、机器精度截断和 log-space LogLoss 存于原始 JSON。'
                    f'历史 LogLoss 截断数为 {clipped or "0"}。'])
    return out


def mechanism_table(mechanism):
    out = header('表5 机制消融与成像扰动', ['Val40 对照','Δ AUROC','Δ ACC','Δ SEN','Δ SPE','Δ BA','Δ Brier','Δ LogLoss'])
    delta_keys=('auroc','acc','sen','spe','ba','brier','logloss')
    for key,result in mechanism.get('factorial_effects',{}).items():
        out.append(line([f'{FACTORS[key]} ({result["contrast"]})',*[d(result['clean_val'][k]) for k in delta_keys]]))
    if mechanism:
        out.append(line(['2×2 指标交互 G6−G4−G5+G3', *[d(mechanism['factorial_interaction']['clean_val'][k])
                                                           for k in delta_keys]]))
        out.extend(['',*header('全局路径与固定权重屏蔽',
                  ['组别','全局 AUROC/ACC','全局相对 G1 Δ AUROC','完整相对全局新增正确/新增错误',
                   '局部 logit 平均绝对值 503/1208','屏蔽 HU 的 Δ AUROC','关闭绝对差异 Δ AUROC/Δ Brier/Δ LogLoss',
                   '绝对差异屏蔽平均概率偏移/变类数','池化次序平均差，503 与 1208 合并'])])
    for group,x in mechanism.get('groups',{}).items():
        extra = x.get('absolute_delta_mask')
        delta = extra.get('full_minus_masked') if extra else None
        gl = x['global_only']
        logit=' / '.join(f(x['residual_distributions_per_seed'][str(s)]['abs_all']['mean'],3) for s in SEEDS)
        out.append(line([group, f(gl['auroc'])+'/'+f(gl['acc']), d(x['trained_global_minus_G1']['auroc']),
                         f'{x["full_correct_base_wrong"]}/{x["full_wrong_base_correct"]}', logit,
                         d(-x['full_minus_no_hu']['auroc']),'/'.join(d(-delta[k]) for k in ('auroc','brier','logloss')) if delta else '—',
                         f(extra['mean_abs_probability_change'])+f'/{extra["changed_labels"]}' if extra else '—',
                         f(extra['pool_abs_minus_abs_pool_case_mean']['mean']) if extra else '—']))
    if mechanism:
        out.extend(['', '固定权重屏蔽量化推理依赖。单独训练的 G2/G3 对照量化添加绝对分支后的效果。'
                    'E13 线性池化与 E14 存在多项结构差异。', '',
                    *header('Val40 主动脉残差 logit 分布', ['组别','seed','全部均值/标准差',
                              '阳性均值/标准差','阴性均值/标准差','绝对值 中位/P90',
                              '相对全局 概率绝对误差下降/上升例数'])])
        for group,x in mechanism['groups'].items():
            if group=='G1':
                continue
            for seed,stats in x['residual_distributions_per_seed'].items():
                summary = ['/'.join(f(stats[k][v],4) for v in ('mean','std'))
                           for k in ('all','positive','negative')]
                quantiles=stats['abs_all']['quantiles_0_10_50_90_100']
                shifts=f'{x["absolute_error_reduced_n"]}/{x["absolute_error_increased_n"]}'
                out.append(line([group,seed,*summary,f(quantiles[2],4)+'/'+f(quantiles[3],4),shifts]))
        out.extend(['', '误差下降/上升例数使用双 seed 等权概率。', '',
                    *header('G3–G6 固定扰动下的诊断表现', ['组别','扰动','AUROC','ACC','SEN','SPE','平均绝对概率偏移','变类数'])])
    for group, aspects in mechanism.get('fixed_perturbations',{}).items():
        for key,item in aspects.items():
            m=item['perturbed']
            out.append(line([group,STRESS[key],*values(m,('auroc','acc','sen','spe')),
                             f(item['probability_absolute_change']['mean']), item['changed_labels']]))
    if mechanism:
        out.extend(['',*header('训练病例 sCTA ROI 与真实 CTA Teacher 的平均余弦',
                               ['seed','官方初始化','G3','G4','G5','G6'])])
    for seed,item in mechanism.get('teacher_features',{}).items():
        out.append(line([seed,f(item['initial_official_scta']['mean']),
                         *[f(x['final']['mean'])+' ('+d(x['final_minus_initial']['mean'])+')'
                           for x in item['groups'].values()]]))
    return out


def resource_table(jobs, measurements, acceptance, removed):
    out = header('表6 训练、资源与部署验收', ['阶段','用时（秒）','cgroup 峰值 GiB','文件缓存峰值 GiB',
                                              'PPU0/PPU1 峰值 MiB','最低可用磁盘 GiB','OOM/OOM Kill/failcnt 增量'])
    for stage,path in [(key,RESULTS/f'{key}_resource_audit.json') for key in ('full','oof')]+[
            (key,RESULTS/f'{key}_operations.json') for key in
            ('val','oof-replay','cold','cold-resume','final-replay','historical','mechanisms')]:
        a=available(path)
        if not a:
            continue
        peak=a.get('peak_bytes',a.get('peak_memory'))
        cards=a['peak_ppu_mib']
        diffs=[(a['final_events'][k]-a['initial_events'][k] if a['final_events'][k] is not None else '未提供')
               for k in ('oom','oom_kill','failcnt')]
        out.append(line([stage, f(a.get('elapsed_seconds',a.get('wall_seconds')),1),
                         f(peak['current']/GIB,2),f(peak['file']/GIB,2),'/'.join(str(cards[str(s)]) for s in (0,1)),
                         f(a.get('disk_min_bytes',a.get('minimum_disk_bytes'))/GIB,2), '/'.join(map(str,diffs))]))
    out.extend(['','cgroup v1 的 memory.limit_in_bytes 为 168 GiB。E14 预算为 130 GiB。'
                '资源峰值按 2.5 秒标称间隔采样。OOM 事件总数在 v1 接口未提供，OOM Kill 和 failcnt 直接采用容器计数器。','',
                *header('固定并发窗口实测', ['阶段','同时运行项','秒','日志记录更新','聚合更新/秒',
                                            'PPU0/PPU1 平均利用率','读取/写入 MiB/s'])])
    for stage,info in measurements.items():
        windows=info['windows']
        if not windows:
            continue
        take = sorted(windows,key=lambda w:-w['seconds'])[:3]
        if stage=='full':
            early = [w for w in windows if all(j.startswith(('G1-','G2-')) for j in w['jobs'])]
        else:
            early = [w for w in windows if all('-G1-' in j for j in w['jobs'])]
        take.extend(w for w in early if w not in take)
        for w in take:
            out.append(line([stage, ' '.join(w['jobs']), f(w['seconds'],1),w['logged_updates'],f(w['updates_per_second'],2),
                             '/'.join(f(x,1) for x in w['device_mean_util_pct']),
                             f(w['read_mib_s'],1)+'/'+f(w['write_mib_s'],1)]))
    out.extend(['','吞吐按活跃集合不变的连续时间窗计算，计入零更新采样。初始双任务含启动开销，G6 双任务的每步前向量更大。'
                '这些窗口描述实际调度，两任务与四任务未做固定负载配对测速。', '',
                *header('正式任务的实际预算', ['范围','组别','seed','PPU','唯一训练患者','样本呈现','更新','前向次数（批）',
                                            '训练总秒数','每百步时间（秒）','状态'])])
    for item in jobs:
        t=item['training']
        scope=f'OOF 第 {item["fold"]} 折' if item['fold'] else '全量'
        timing=t.get('timing',{}).get('steps100',{})
        out.append(line([scope,item['group'],item['seed'],t.get('physical_ppu','—'),t.get('n_unique_train','—'),
                         t.get('sample_presentations','—'),t.get('step','—'),t.get('backbone_calls','—'),
                         f(t.get('seconds'),1),'/'.join(f(v,1) for v in timing.values()) or '—',item['status']]))
    out.extend(['', *header('部署实际验收', ['范围','结果','证据'])])
    primary=available(CONFIGS/'final_system.json').get('primary')
    for case,x in acceptance.get('cases',{}).items():
        geom=x['full_native']['v5']
        shape='×'.join(str(a) for a in geom['shape'])
        sample=acceptance.get('groups',{}).get(primary,{}).get('cases',{}).get(case,{}).get('actual',{})
        diagnosis=(f'冻结系统概率 {f(sample["probability"],6)}，类别 {sample["predicted_label"]}。' if sample else '')
        out.append(line([f'{case}（标签 {x["label"]}）',x['status'],
                         f'{shape}。{diagnosis}affine、qform/sform、int16 HU、NCCT 先验及精确缓存对齐见验收 JSON。']))
    for label,x in acceptance.get('groups',{}).items():
        n=len(x['cases'])
        zs=[v for case in x['cases'].values() for v in case['abs_member_logit_delta'].values()]
        ps=[case['abs_probability_delta'] for case in x['cases'].values()]
        routes=sorted({case['roi_fallback']['system'] for case in x['cases'].values() if 'roi_fallback' in case})
        out.append(line([label,x['status'],f'{n} 例最大成员 logit 差 {max(zs):.6g}，最大概率差 {max(ps):.6g}。'
                                         +('异常先验回退 '+', '.join(routes)+'。' if routes else '')]))
    for label, status in acceptance.get('checks',{}).items():
        out.append(line([label,status if isinstance(status,(str,int)) else ('PASS' if status.get('status')=='COMPLETE' or
                         (status and all(v=='PASS' for v in status.values())) else '见验收 JSON'), '见 inference_acceptance.json']))
    selected = available(RESULTS/'final_deployment_replay.json')
    if selected:
        out.append(line(['最终冻结配置实载',selected['status'],
                         '两张 PPU 分别复现正式提交系统的成员 logit、概率与 ROI 异常路径。']))
    resume=next((item['verification'].get('resume_verifications',[]) for item in jobs
                 if item['group']=='G1' and item['seed']==503 and item['fold'] is None),[])
    if resume:
        out.append(line(['训练恢复',resume[0]['status'],f'G1 seed503 第 {resume[0]["step"]} 步的模型、AdamW 与 CPU/PPU RNG 指纹一致。']))
    if acceptance:
        out.extend(['','故障注入的首轮审核调用缺少模拟配置的 primary。补齐测试配置后使用已生成的两例制品重新审核。'
                    '复核沿用预设校验容差及输入、权重、NIfTI 身份。'])
    if removed:
        out.extend(['',f'清理 {len(removed["removed_recovery_checkpoints"])} 个已完成任务的冗余恢复点，释放约 '
                       f'{removed["bytes_released"]/GIB:.2f} GiB。全部固定步权重、SHA256、配置和逐病例预测已保留。'])
    return out


def comparison_table(stats, old):
    style=['对照','Δ AUROC','患者 CI','医院 CI','Δ ACC','Δ SEN','Δ SPE','Δ Brier','Δ LogLoss','McNemar p',
           '左/右独有正确','共同错误','概率 Pearson']
    out=header('配对统计摘要',style)
    for comparison,x in (stats.get('old_test200',{}).get('comparisons',{}) if old else {}).items():
        m=x['delta']; boot=x['bootstrap']
        out.append(line([comparison,d(m['auroc']),ci(boot['patient']['auroc']),ci(boot['hospital']['auroc']),
                         *[d(m[k]) for k in ('acc','sen','spe','brier','logloss')], f(x['mcnemar_exact_p']),
                         f'{x["left_only_correct"]}/{x["right_only_correct"]}',x['both_incorrect'],
                         f(x['probability_correlation']['pearson'])]))
    out.extend(['','同一患者的两系统预测配对重采样 2,000 次。医院聚类也重采样 2,000 次，'
                f'old_Test200 的医院数为 {stats.get("old_test200",{}).get("hospital_clusters","—")}。'
                'Val40 与 OOF 只有一家医院，医院聚类区间不可估计。所有指标区间、有效重采样次数、'
                '逐医院、设备和层间距分层及各亚组阳性/阴性数量均保存在结果 JSON。'])
    for name,item in stats.get('oof158',{}).get('comparisons',{}).items():
        m=item['delta']; intervals=item['bootstrap']['patient']
        out.append(f'OOF {name} 的 ΔAUROC 为 {d(m["auroc"])} {ci(intervals["auroc"])}，'
                   f'ΔBA 为 {d(m["ba"])} {ci(intervals["ba"])}。')
    return out


def subgroup_table():
    out = []
    for name, fname in [('Val40','val_subgroups.json'), ('old_Test200','old_test_subgroups.json')]:
        data=available(RESULTS/fname)
        if not data:
            continue
        columns=('System C','G1','G4','G6')
        out.extend(['',*header(f'{name} 各亚组样本量与 AUROC', ['分层','亚组','n','阳性','阴性',*columns])])
        dimensions={'equipment':'设备','hospital':'医院','spacing':'层间距'}
        for axis, groups in data.items():
            for label,x in groups.items():
                out.append(line([dimensions[axis],label,x['n'],x['positive'],x['negative'],
                                 *[f(x['metrics'][g]['auroc']) for g in columns]]))
    return out


def selection_text(final, old, acceptance):
    out = ['## 开发集门槛与部署冻结', '']
    if not final:
        return out + ['PARTIAL。尚无冻结选优。']
    out.extend([f'冻结于北京时间 {final["at"]}。结论为 **{final["decision"]}**，提交推荐为 '
                f'**{final["recommended_submission"]}**。', '',
                *header('候选晋级判定', ['候选','使用的概率','OOF 未通过项','Val40 未通过项',
                                       'OOF 工程收益','Val40 概率收益','部署验收','数值门槛'])])
    for group,x in final['candidate_development']['numeric'].items():
        if 'oof' not in x:
            out.append(line([group,'—','OOF 不完整','—','—','—','—',x['status']]))
            continue
        failure = lambda m: ', '.join(k for k,v in m.items() if not v) or '无'
        out.append(line([group, x['mode'], failure(x['oof_margins']),failure(x['val_margins']),
                         '有' if x['promotion_oof'] else '无','有' if x['promotion_val'] else '无',
                         acceptance.get('groups',{}).get(group,{}).get('status','NOT_RUN'), x['status']]))
    out.extend(['','固定排序先看 OOF AUROC 与 BA，再看 Val40 AUROC、BA、ACC、SEN/SPE 平衡及概率质量。'
                '选优时使用各候选经 Val40 确认的概率模式。数值门槛和配对区间在历史评价前冻结。'])
    systems = old.get('systems',{})
    if systems:
        group=final.get('selected_e14') or 'E13 G4'
        selected_mode=final['candidate_development']['numeric'].get(group,{}).get('mode')
        comparison_group=group+' Platt' if selected_mode=='platt' else group
        a,b=systems['System C'],systems[comparison_group]
        gains={'sen':'敏感性','acc':'准确率','brier':'Brier','logloss':'LogLoss'}
        ahead=[k for k in gains if (a[k]<b[k] if k in ('brier','logloss') else a[k]>b[k])]
        if 'sen' in ahead or len(ahead)>=2:
            details='，'.join(f'{gains[k]} {f(a[k])} 对 {f(b[k])}' for k in ahead)
            out.append(f'作为单独的比赛决策参考，历史队列上 System C 相对 {comparison_group} 占优的指标为 {details}。'
                       '若未来的比赛策略优先这些指标，可另行比较 System C。E14 冻结推荐仍按预设开发证据执行。')
    return out


def interpretation(val, oof, cal, old, mechanism, final):
    out = ['## 研究问题逐项结论', '']
    m = {key:item['ensemble'] for key,item in val.items()}
    if 'G1' not in m:
        return out + ['全量 Val40 完成后填写。']
    hist = old.get('systems',{})
    def hist_compare(first, second):
        if first not in hist or second not in hist:
            return ''
        return f'历史 200 例 AUROC/ACC 为 {f(hist[first]["auroc"])}/{f(hist[first]["acc"],3)} 对 '               f'{f(hist[second]["auroc"])}/{f(hist[second]["acc"],3)}。'
    g1, c = m['G1'],m['System C']
    out.append(f'1. **恢复 E10 结构。** 同 seed 初始化的 1792 维全局路径与原始 E10 的实际输出精确一致。'
               f'固定权重的 HU 屏蔽结果见表5。Val40 上 G1 对 E13 G4 的 AUROC 为 {f(g1["auroc"])} 对 '
               f'{f(m["E13 G4"]["auroc"])}。E13 与 E14 同时存在头结构、损失和训练设置差别，对恢复结构的独立性能归因仍有限。')
    out.append(f'2. **G1 全局能力。** Val40 上 G1 的 AUROC/ACC/SEN 为 '
               f'{f(g1["auroc"])}/{f(g1["acc"],3)}/{f(g1["sen"],3)}，System C 为 '
               f'{f(c["auroc"])}/{f(c["acc"],3)}/{f(c["sen"],3)}。'
               +hist_compare('G1','System C')+'G1 恢复了原始计算路径，组级诊断表现以同预算对照实测值为准。')
    g2,g3,g4,g5,g6 = (m[g] for g in GROUPS[1:])
    out.append(f'3. **局部残差。** G2 相对 G1 的 Val40 ΔAUROC {d(g2["auroc"]-g1["auroc"])}、'
               f'ΔACC {d(g2["acc"]-g1["acc"],3)}、ΔSEN {d(g2["sen"]-g1["sen"],3)}。'
               +hist_compare('G2','G1')+'固定权重关闭局部支路的预测翻转数量见表5，证据限定于本研究队列。')
    abs_extra=mechanism.get('groups',{}).get('G3',{}).get('absolute_delta_mask',{})
    abs_msg=(f'G3 屏蔽绝对差异后的平均概率偏移为 {f(abs_extra["mean_abs_probability_change"])}，'
             f'池化次序的实际平均差为 {f(abs_extra["pool_abs_minus_abs_pool_case_mean"]["mean"])}。'
             if abs_extra else '')
    out.append(f'4. **非线性绝对差异。** G3 相对 G2 的 Val40 ΔAUROC {d(g3["auroc"]-g2["auroc"])}、'
               f'ΔACC {d(g3["acc"]-g2["acc"],3)}。{abs_msg}'
               '本轮证实计算量保留了区域均值所丢失的 Patch 差异，缺少与 E13 线性差异的同架构独立训练对照，无法判定其诊断优越性。')
    out.append(f'5. **Teacher。** G4 对 G3、G6 对 G5 的 Val40 ΔACC 分别为 {d(g4["acc"]-g3["acc"],3)} 和 '
               f'{d(g6["acc"]-g5["acc"],3)}，ΔLogLoss 为 {d(g4["logloss"]-g3["logloss"])} 和 '
               f'{d(g6["logloss"]-g5["logloss"])}。'
               '特征余弦和扰动数据见表5。Train158 的真实 CTA 特权监督还可能提供去扰动信号。')
    out.append(f'6. **独立的双视图机制。** G5 对 G3 的 Val40 ΔAUROC {d(g5["auroc"]-g3["auroc"])}、'
               f'ΔACC {d(g5["acc"]-g3["acc"],3)}、ΔSEN {d(g5["sen"]-g3["sen"],3)}、'
               f'ΔSPE {d(g5["spe"]-g3["spe"],3)}。'
               '结论涵盖双视图对称 BCE 与 JS 的联合干预，扰动下的诊断准确性和稳定性见表5。')
    inter = mechanism.get('factorial_interaction',{}).get('clean_val',{})
    msg=f'Val40 上 2×2 交互对 AUROC、ACC、LogLoss 分别为 {d(inter["auroc"])}、{d(inter["acc"],3)}、{d(inter["logloss"])}。' if inter else ''
    out.append(f'7. **Teacher 与双视图协同。** G6 对 G4 的 Val40 ΔAUROC {d(g6["auroc"]-g4["auroc"])}、'
               f'ΔACC {d(g6["acc"]-g4["acc"],3)}。{msg}效应在干净和扰动条件下分别报告。'
               +('干净验证的判别和固定阈值结果均未显示正向协同。'
                 if inter and inter['acc'] <= 0 and inter['auroc'] <= 0 else ''))
    controls = oof.get('G1',{}).get('ensemble')
    if controls:
        messages = [f'G1 的 AUROC/BA 为 {f(controls["auroc"])}/{f(controls["ba"])}。']
        for g,item in oof.items():
            if g=='G1' or item['status']!='COMPLETE':
                continue
            e=item['ensemble']
            messages.append(f'{g} 的配对点差为 ΔAUROC {d(e["auroc"]-controls["auroc"])}、ΔBA {d(e["ba"]-controls["ba"])}。')
        out.append('8. **分类器级 OOF。** '+''.join(messages)+'配对区间见表后摘要。')
    else:
        out.append('8. **分类器级 OOF。** 尚无完整证据。')
    messages=[]
    for group,c_result in cal.items():
        old_prob=c_result.get('val',{}).get('raw')
        new=c_result.get('val',{}).get('calibrated')
        if new:
            messages.append(f'{group} 的 Val40 ΔSEN {d(new["sen"]-old_prob["sen"],3)}、'
                            f'ΔBrier {d(new["brier"]-old_prob["brier"])}、ΔLogLoss {d(new["logloss"]-old_prob["logloss"])}'
                            f'（{"允许启用" if c_result["enabled"] else "保留原始概率"}）。')
    out.append('9. **概率校准。** '+(''.join(messages) or '尚无可确认的校准。'))
    if hist:
        best=max(GROUPS,key=lambda g:hist[g]['auroc'])
        best_acc=max(GROUPS,key=lambda g:hist[g]['acc'])
        historic=hist[best]
        out.append(f'10. **历史系统比较。** E14 历史队列原始最高 AUROC 为 {best} 的 {f(historic["auroc"])}，'
                   f'System C 为 {f(hist["System C"]["auroc"])}，E13 G4/G5/G6 分别为 '
                   f'{"/".join(f(hist[x]["auroc"]) for x in REFS[1:])}。'
                   f'E14 原始最高 ACC 为 {best_acc} 的 {f(hist[best_acc]["acc"],3)}，'
                   f'System C 为 {f(hist["System C"]["acc"],3)}。表4给出固定阈值及概率质量，以上极值仅用于历史描述。')
        selected=final.get('selected_e14')
        if selected in hist:
            h=hist[selected]
            baseline=hist['System C']
            out[-1] += (f'冻结组 {selected} 的 AUROC/ACC/SEN/SPE 为 '
                        f'{"/".join(f(h[k]) for k in ("auroc","acc","sen","spe"))}。'
                        f'相对 System C 的 ΔBrier {d(h["brier"]-baseline["brier"])} 与 ΔLogLoss '
                        f'{d(h["logloss"]-baseline["logloss"])}。')
    else:
        out.append('10. **历史系统比较。** 尚无冻结后的 E14 正式对照。')
    out.append('11. **通过全部晋级条件。** '+(f'{final["selected_e14"]}。' if final.get('selected_e14')
                                                   else ('无候选通过。' if final else '尚未冻结。')))
    out.append('12. **正式提交推荐。** '+(final['recommended_submission']+'。' if final else '尚未冻结。'))
    out.append('13. **独立外部泛化。** Train158 和 Val40 来自同一家医院。冻结 V5 在原 Train160 上训练过，'
               'OOF 约束适用于分类器与折内 Teacher。Val40 是多轮开发验证集，old_Test200 也是反复使用的历史集。'
               '有限医院的重采样置信区间用于历史描述，两例冷启动用于工程核验。真正的外部盲测仍未执行。')
    return out


def compose(status, records, measurements, removed):
    val=available(RESULTS/'val_metrics.json').get('metrics',{})
    oof=available(RESULTS/'oof_metrics.json').get('groups',{})
    cal=available(RESULTS/'calibration.json').get('group_results',{})
    hist=available(RESULTS/'old_test_metrics.json')
    mechanism=available(RESULTS/'val_mechanisms.json')
    final=available(RESULTS/'final_selection.json')
    acceptance=available(RESULTS/'inference_acceptance.json')
    paired=available(RESULTS/'paired_statistics.json') or available(RESULTS/'development_paired_statistics.json')
    region=available(RESULTS/'token_region_analysis.json').get('splits',{})
    upstream=available(RESULTS/'upstream_git_reference.json')
    kickoff=available(ROOT/'run_state.json').get('started','—')
    full=sum(job['status']=='COMPLETE' for job in records if job['fold'] is None)
    full_folds=sum(job['status']=='COMPLETE' for job in records if job['fold'] and job['group']!='Teacher')
    teachers=sum(job['status']=='COMPLETE' for job in records if job['fold'] and job['group']=='Teacher')
    pending=[f'{job["group"]} seed{job["seed"]} fold={job["fold"]} {job["status"]}' for job in records if job['status']!='COMPLETE']
    out=['# 实验14 Residual Aorta-Aware DeltaFusion',
         '', f'执行状态 **{status}**。系统决策 **{final.get("decision","尚未冻结")}**。'
             f'启动北京时间 {kickoff}，报告生成于 {now()}。',
         '',f'全量正式学生 {full}/12，折内正式学生 {full_folds}/30，折内 Teacher {teachers}/10。'
            'E12 System C 与 E13 G4 原始配置、权重和结果保留可用。new_Test80 的目录、清单、元数据、影像和标签全程未访问。',
         '', '## 审计、模型与训练', '',
         '实验目标为恢复 E10 全局诊断路径，再检验 NCCT 主动脉局部残差、Patch 绝对差异、真实 CTA 特权监督及物理扰动双视图训练。'
         'G1–G6 在同 seed 下共享官方 FlexiCT 初始化、数据顺序、第一视图增强及优化预算。E10 的两个 864 维 CLS 加 64 维原始 HU Delta 门控构成 '
         '1792→256→1 全局分类头。局部区采用 FP32 软权重池化及 384→128→1 局部头，末层参数零初始化，残差系数为 1。',
         '', 'Canonical RAS 按原始物理范围裁剪再重采样至 1.5 mm，网格为 DHW 224×160×160，实际特征为 CLS 864 维和 '
         '1400×864 Patch Token。正常图像、非对称 padding 与全网格同步翻转通过数值复核。配对成像扰动后重新算 HU Delta，'
         '然后各模态独立截断和标准化。推理使用 eval 与 inference_mode。训练保留 DropPath，双视图在相同随机深度采样下复用各自特征，'
         'JS 跳过头部 Dropout，BCE 保留 Dropout。',
         '',f'协议在训练前冻结，SHA256 为 `{sha256(PROTOCOL)}`。Train158 为 78 阳、80 阴，Val40 为 20 阳、20 阴。'
         '患者键严格隔离，继续排除 E05 的 CT202202080242 与 CT202208040959。复核 396 个分类缓存、NCCT 到 V5 及软 Token 的谱系。'
            '正式训练使用 BF16 autocast 与 FP32 参数和 AdamW 状态。全量每轮 158 个唯一患者、160 次呈现，补两个尾槽。'
            '15 轮共 2,400 次患者呈现和 600 次更新，固定最后权重。200 和 400 步为监控。G5/G6 双视图的每步前向量单独记录。',
         '', '全量 G4/G6 按 seed 共享 E13 对应第 600 步 Teacher 的四种同步翻转 ROI 目标。每折 Teacher 从官方初始化、'
         '仅用对应 outer-train 的真实 CTA 与标签。冻结 V5 条件下五折采用 E05 核验的 E03 清单，'
         '折内正式权重固定第 480 步，学生在独立进程中重新计算对应折外预测。'
         '旧队列只在模型、校准、阈值及部署状态完成冻结后进行历史评价。',
         '']
    if region:
        out.extend(header('主动脉与周围圈 Token 重叠', ['队列','n','非零 Jaccard','归一化余弦',
                  '有效 Token 主动脉/周围圈','最大权重 主动脉/周围圈','Top 5 质量 主动脉/周围圈']))
        for split,item in region.items():
            m={key:obj['mean'] for key,obj in item['statistics'].items()}
            out.append(line([split,item['n'],f(m['support_jaccard']),f(m['weight_cosine']),
                             *[' / '.join(f(m[f'{a}_{b}']) for a in ('aorta','peri'))
                               for b in ('effective_n','max_fraction','top5_mass')]]))
        out.extend(['','E14 局部主线固定使用主动脉及对应 Patch 差异。特征级周围圈相似度没有现成紧凑可复用记录，故只报告权重统计。'])
    if upstream:
        checked=upstream['file_release_check']
        out.extend(['',f'GitHub E13 提交核验 {sum(x["match"] for x in checked.values())}/{len(checked)} 项字节对象一致。'
                    '服务器 E13 协议与提交 JSON 值一致，原文件取服务器 SHA256，并与冻结 G4 绑定值完全一致。'
                    '生成与诊断公开说明允许合成 CTA 结合原始平扫和主动脉分割先验。公开说明给出了综合评价的指标示例，'
                    '本报告采用预设内部门槛。'
                    ' [E13 代码版本](https://github.com/tangaii/ISCDM-2026/commit/c003851ba78ecf50f75fabd43bf5541fd2ad6e8b)'
                    ' [Challenge 4 公告](https://www.imagecomputing.org/isicdm2026/#/Challenge/Four)'])
    for block in (val_table(val),oof_table(oof),calibration_table(cal),historical_table(hist),mechanism_table(mechanism),
                  resource_table(records,measurements,acceptance,removed),comparison_table(paired,hist),
                  subgroup_table(),selection_text(final,hist,acceptance),interpretation(val,oof,cal,hist,mechanism,final)):
        out.extend(['',*block])
    out.extend(['','## 权重、命令与限制','',
                '- 全量正式权重为 `runs/G1` 至 `runs/G6` 下 `seed503/best.pt`、`seed1208/best.pt`。'
                '固定步名称沿用 best.pt，成员权重和配置 SHA256 见 `results/val_metrics.json`。',
                '- OOF 权重为 `runs/OOF/fold{1..5}/{G1,G4,G6,Teacher}/seed{503,1208}/best.pt`，'
                '折内与折外身份、Teacher 目标摘要归档于 `results/oof_metrics.json` 和各任务目录。',
                f'- E12 System C 配置为 `{E12}/configs/final_system.json`，E13 G4 配置为 `{E13}/configs/final_system.json`。',
                '- 复现命令、冷启动分片实例与证据索引见 [README.md](README.md)。正式 E14 入口在 '
                '`code/inference.py`，研究权限只覆盖两例已冻结 Val40 原始 NCCT。',
                '- 协议身份见 `configs/protocol.sha256`，最终部署与历史比较冻结见 '
                '`configs/final_system.json`、`configs/historical_evaluation_freeze.json`。'
                '源代码、主要制品及审计 SHA256 索引见 `results/artifact_manifest.json`。',
                '- OOF 标记为 `CLASSIFIER_LEVEL_OOF_WITH_FIXED_GENERATOR`。本轮误差、比较及校准结果用于研究和比赛开发。',
                '- new_Test80 全程隔离。',
                ''])
    if pending:
        out.extend(['仍未完成的任务为 '+', '.join(pending)+'。',''])
    if status!='COMPLETE_AUDITED':
        out.extend(['未通过或未执行阶段详见 `run_state.json`。', ''])
    return '\n'.join(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--finalize',action='store_true')
    args=parser.parse_args()
    trained=list(training_rows())
    phases={'development_audit':('audit.json','PASS'), 'numeric_preflight':('model_preflight.json','PASS'),
            'full':('full_resource_audit.json','COMPLETE'), 'independent_val':('val_metrics.json','COMPLETE'),
            'oof_fit':('oof_resource_audit.json','COMPLETE'), 'oof_replay':('oof-replay_operations.json','COMPLETE'),
            'oof_index':('oof_metrics.json','COMPLETE'),
            'calibration':('calibration.json','COMPLETE'), 'development_pairs':('development_paired_statistics.json','COMPLETE'),
            'deployment':('inference_acceptance.json','PASS'), 'selection':('final_selection.json','FROZEN'),
            'final_deployment_replay':('final_deployment_replay.json','PASS'),
            'historical_audit':('historical_audit.json','PASS'), 'historical_evaluation':('old_test_metrics.json','COMPLETE'),
            'statistics':('paired_statistics.json','COMPLETE'), 'mechanisms':('val_mechanisms.json','COMPLETE')}
    state_checks={key:available(RESULTS/name).get('status','NOT_RUN') for key,(name,want) in phases.items()}
    pending={key:state_checks[key] for key,(name,want) in phases.items() if state_checks[key]!=want}
    all_trained=all(x['status']=='COMPLETE' for x in trained)
    if all_trained and not pending:
        status='COMPLETE_AUDITED'
    elif all_trained and pending=={'deployment':'FAIL'}:
        status='COMPLETE_WITH_LIMITATIONS'
    else:
        status='PARTIAL'
    measure={s:resources_for(s) for s in ('full','oof') if (RUNS/f'{s}_resource_monitor.csv').is_file()}
    if args.finalize and status=='COMPLETE_AUDITED':
        removed=cleanup(trained)
    else:
        removed=available(RESULTS/'cleanup.json')
    report=ROOT/'report.md'
    save_text(report,compose(status,trained,measure,removed))
    if args.finalize:
        atomic_json(RESULTS/'resource_throughput.json',{'method':'contiguous fixed-active scheduler windows',
                                                       'measurements':measure})
        paths=[report, ROOT/'README.md', CONFIGS/'protocol.sha256',
               *sorted((ROOT/'code').glob('*.py')), *sorted(CONFIGS.glob('*.json')),
               *sorted(f for f in RESULTS.glob('*.json') if f.name!='artifact_manifest.json')]
        obj={'at':now(), 'status':status,'files':{str(p.relative_to(ROOT)):sha256(p) for p in paths},
             'fixed_checkpoint_identity_count':sum(x['status']=='COMPLETE' for x in trained),
             'isolated':'new_Test80 untouched'}
        atomic_json(RESULTS/'artifact_manifest.json',obj)
        indicator=available(RESULTS/'final_selection.json').get('decision')
        state('FINAL_REPORT_PUBLISHED',status=status,decision=indicator,phase_status=state_checks,
              pending=pending,report_sha256=sha256(report),manifest_sha256=sha256(RESULTS/'artifact_manifest.json'))
        reference = ROOT/'README.md'
        instructions = reference.read_text()
        commands= instructions.split('## 正式执行命令',1)[1].split('## 原始 NCCT 入口',1)[0]
        append_summary('最终实验报告与复现记录',
                       report.read_text().replace('(README.md)',f'({reference})').rstrip()
                       + f'\n\n### 正式执行命令{commands.rstrip()}'
                       + f'\n\n正式报告文件为 `{report}`，SHA256 `{sha256(report)}`。')
    print(status, pending, flush=True)


if __name__=='__main__':
    main()
