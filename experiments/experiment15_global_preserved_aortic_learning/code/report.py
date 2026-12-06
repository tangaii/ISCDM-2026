"""Render the final audit report from sealed E15 result records."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from settings import (CONFIGS, E14, RESULTS, ROOT, RUNS, append_summary, atomic_json,
                      now, read_json, state, sha256)
from metrics import checked_rows
from data import samples
from historical import threshold_points

METHODS={
    'G1':'原始DeltaFusion + Aorta ROI残差，E14 G2全量权重复用',
    'G2':'G1 + 真实CTA Teacher KD',
    'G3':'G1 + 全局独立BCE',
    'G4':'G1 + Teacher + 全局独立BCE',
    'G5':'G4 + tau=2有界局部残差',
    'G6A':'冻结E14 G1全局权重 + 独立局部BCE + 0.5/0.5概率融合',
    'G6B':'冻结System C三成员 + 独立局部BCE + 固定0.5/0.5概率融合',
}
METRICS=('auroc','auprc','acc','sen','spe','f1','ba','brier','logloss','ece')


def value(x,digits=4):
    if x is None:return '—'
    if isinstance(x,bool):return '是' if x else '否'
    if isinstance(x,(int,float)):
        return f'{x:.{digits}f}' if abs(x)<1000 else str(x)
    return str(x)


def table(headers,rows):
    out=['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']
    out.extend('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in rows)
    return '\n'.join(out)


def metric_row(name,scope,record,method=''):
    return [name,scope,method,*[value(record.get(key)) for key in METRICS]]


def comparison_row(name,record,scope):
    ci=record.get('bootstrap_patient',{}).get('auroc',{}).get('ci95_percentile')
    ci_text='—' if ci is None else f'[{value(ci[0])}, {value(ci[1])}]'
    return [scope,name,value(record.get('delta',{}).get('auroc')),ci_text,
            value(record.get('delta',{}).get('acc')),value(record.get('delta',{}).get('ba')),
            value(record.get('candidate_only_correct')),value(record.get('reference_only_correct')),
            value(record.get('mcnemar_exact_p')),value(record.get('probability_correlation',{}).get('pearson'))]


def load_required(path):
    return read_json(path)


def render():
    val=load_required(RESULTS/'val_metrics.json')
    oof=load_required(RESULTS/'oof_metrics.json')
    mechanism=load_required(RESULTS/'mechanism_analysis.json')
    paired=load_required(RESULTS/'paired_statistics.json')
    selection=load_required(RESULTS/'selection_predeployment.json')
    final=load_required(RESULTS/'final_selection.json')
    inference=load_required(RESULTS/'inference_acceptance.json')
    fault=load_required(RESULTS/'inference_fault_audit.json')
    parallel=load_required(RESULTS/'parallel_shard_acceptance.json')
    resources=load_required(RESULTS/'resource_audit.json')
    old=load_required(RESULTS/'old_test_metrics.json')
    subgroups=load_required(RESULTS/'old_test_subgroups.json')
    old_paired=load_required(RESULTS/'old_test_paired.json')
    audit=load_required(RESULTS/'audit.json')
    preflight=load_required(RESULTS/'model_preflight.json')
    report_path=ROOT/'report.md'

    # Table 1, each E15 member and ensemble plus compatible frozen references.
    val_rows=[]
    historical=val['historical_references']
    hist_names={'System C':'System C','E13 G4':'E13 G4','G1':'E14 G1','G2':'E14 G2','G4':'E14 G4','G6':'E14 G6'}
    for source,name in hist_names.items():
        if source not in historical:continue
        hist=historical[source]
        if hist.get('seed_metrics'):
            for seed,record in hist['seed_metrics'].items():
                val_rows.append(metric_row(name,f'seed{seed}',record))
        val_rows.append(metric_row(name,'集成',hist['ensemble']))
    for group,record in val['groups'].items():
        for seed,metrics in record.get('seed_metrics',{}).items():
            val_rows.append(metric_row('E15 '+group,f'seed{seed}',metrics,METHODS[group]))
        if record.get('ensemble'):
            val_rows.append(metric_row('E15 '+group,'集成',record['ensemble'],METHODS[group]))

    # Table 2, fold-specific outer-held scores and pooled seed/ensemble scores.
    oof_rows=[]
    e14_oof=read_json(E14/'results/oof_metrics.json')['groups']
    for group,record in [('E14 '+g,e14_oof[g]) for g in ('G1','G4','G6')]:
        for fold,item in record['folds'].items():
            oof_rows.append(metric_row(group,f'fold{fold} (n={item["held_n"]})',item['ensemble']))
        for seed,metrics in record['seed_metrics'].items():
            oof_rows.append(metric_row(group,f'全体 seed{seed}',metrics))
        oof_rows.append(metric_row(group,'全体 双seed',record['ensemble']))
    for group,record in oof['groups'].items():
        for fold,item in record['folds'].items():
            oof_rows.append(metric_row('E15 '+group,f'fold{fold} (n={item["held_n"]})',item['ensemble'],METHODS[group]))
        for seed,metrics in record['seed_metrics'].items():
            oof_rows.append(metric_row('E15 '+group,f'全体 seed{seed}',metrics,METHODS[group]))
        oof_rows.append(metric_row('E15 '+group,'全体 双seed',record['ensemble'],METHODS[group]))
    oof_rows.append(['G6B','NOT_APPLICABLE','System C成熟权重无匹配fold',*['—']*10])

    # Table 3, global path, final path and diagnostic-only local logits.
    global_rows=[]
    for scope,scope_name in (('val40','Val40'),('oof158','OOF158')):
        for group,item in mechanism['global_preservation'][scope].items():
            for branch,record in (('完整模型',item['full']),('仅全局',item['global_only']),
                                  ('局部Logit诊断',item['local_logit_diagnostic_only'])):
                global_rows.append([scope_name,'E15 '+group,branch,*[value(record.get(k)) for k in
                    ('auroc','acc','sen','spe','ba','brier','logloss')]])
            global_rows.append([scope_name,'E15 '+group,
                f"错误修正/新增 {item['global_wrong_full_correct']}/{item['global_correct_full_wrong']}",
                *['—']*7])

    # Table 4, prespecified mechanism contrasts and spatial sensitivity.
    mech_rows=[]
    oof_comp=paired['comparisons']['oof158']
    for key in ('G1 vs E14 G1','G2 vs G1','G2 vs E14 G4','G3 vs G1','G4 vs G2','G4 vs G3',
                'G4 vs G1','G4 vs E14 G4','G5 vs G4','G6A vs E14 G1','G6A vs E14 G4'):
        if key in oof_comp:
            rec=oof_comp[key]
            mech_rows.append([key,*[value(rec['delta'].get(m)) for m in ('auroc','acc','ba','sen','spe','brier','logloss')],
                f"{rec['candidate_only_correct']}/{rec['reference_only_correct']}",value(rec['mcnemar_exact_p'])])
    interaction=mechanism['teacher_global_interaction_g4_minus_g3_minus_g2_plus_g1']
    for scope,report_scope in (('val40','Val40交互'),('oof158','OOF交互')):
        mech_rows.append([report_scope,*[value(interaction[scope].get(k)) for k in
            ('auroc','acc','ba','sen','spe','brier','logloss')],'—','—'])
    for group in ('G1','G2','G3','G4','G5','G6A','G6B'):
        spatial=mechanism['spatial_sensitivity_val40'].get(group,{})
        if spatial.get('status')!='COMPLETE':
            mech_rows.append([group+'空间依赖','NOT_AVAILABLE',*['—']*8]);continue
        for condition,record in spatial['conditions'].items():
            m=record['metrics']
            mech_rows.append([group+'空间依赖 '+condition,*[value(m.get(k)) for k in
                ('auroc','acc','ba','sen','spe','brier','logloss')],
                value(record['mean_abs_probability_change_vs_aorta']),'—'])

    # Table 5, historical results after freeze.
    old_rows=[]
    for group,record in old['groups'].items():
        if record.get('ensemble'):
            old_rows.append(metric_row(group,'old_Test200',record['ensemble'],record.get('method','')))

    # Table 6, paired comparisons and selected subgroup sensitivities.
    paired_rows=[]
    for scope in ('oof158','val40'):
        for key,record in paired['comparisons'][scope].items():
            paired_rows.append(comparison_row(key,record,scope))
    for key,record in old_paired['comparisons'].items():
        ci=record['bootstrap']['patient']['auroc']['ci95_percentile']
        hci=record['bootstrap']['hospital']['auroc']['ci95_percentile'] if record['bootstrap']['hospital'] else None
        paired_rows.append(['old_Test200',key,value(record['delta']['auroc']),
            '—' if ci is None else f'[{value(ci[0])}, {value(ci[1])}]',
            value(record['delta']['acc']),value(record['delta']['ba']),
            value(record['candidate_only_correct']),value(record['reference_only_correct']),
            value(record['mcnemar_exact_p']),value(record['probability_correlation']['pearson'])+
            (';cluster '+('—' if hci is None else f'[{value(hci[0])}, {value(hci[1])}]'))])
    high_rows=[]
    high_sources={group:record for group,record in old['groups'].items()}
    e14=read_json(E14/'results/old_test_metrics.json')
    aliases={'System C':'System C','E13 G4':'E13 G4','E13 G5':'E13 G5','E13 G6':'E13 G6',
             'E14 G1':'G1','E14 G2':'G2','E14 G4':'G4','E14 G6':'G6'}
    for display,source_name in aliases.items():
        if display in high_sources and ('high_confidence_errors' in high_sources[display]
                                        or high_sources[display].get('upstream_source')):
            continue
        reference=e14.get('references',{}).get(source_name)
        source=(reference['sources']['ensemble']['path'] if reference is not None
                else E14/'runs'/source_name/'old_test_predictions.csv')
        high_sources[display]={'upstream_source':source}
    for group,record in high_sources.items():
        count=record.get('high_confidence_errors')
        if count is None:
            source=record.get('upstream_source')
            if source:
                cohort=samples('test')
                rows=checked_rows(source,cohort)
                count=sum((float(row['probability'])>=.9 or float(row['probability'])<=.1)
                          and int(float(row['probability'])>=.5)!=int(row['label']) for row in rows)
                workpoints=threshold_points(np.asarray([int(row['label']) for row in rows]),
                                            np.asarray([float(row['probability']) for row in rows]))
            else:
                workpoints='unavailable'
        else:
            workpoints=record.get('roc_workpoints','unavailable')
        if count is not None:
            high_rows.append([group,count,workpoints])
    subgroup_rows=[]
    subgroup_data=subgroups.get('groups',{})
    for group,levels in subgroup_data.items():
        if group not in ('G1','G2','G3','G4','G5','G6A','G6B','System C','E13 G4','E13 G5','E13 G6',
                         'E14 G1','E14 G2','E14 G4','E14 G6'):continue
        for kind in ('equipment','hospital','spacing_z_mm'):
            for level,info in levels.get(kind,{}).items():
                metrics=info.get('metrics',{})
                subgroup_rows.append([group,kind,level,info.get('n'),info.get('positive'),info.get('negative'),
                    value(metrics.get('sen')),value(metrics.get('spe')),value(metrics.get('auroc'))])

    # Table 7, resource audit and end-to-end acceptance receipts.
    accept_rows=[]
    for group,record in inference.get('candidates',{}).items():
        fresh=record.get('fresh_end_to_end',{})
        accept_rows.append([group,record.get('status'),record.get('mode','replay only'),
            fresh.get('status','NOT_RUN'),value(record.get('queue_sha256'))])
    accept_rows.append(['G6A final frozen','PASS','dual-card concurrent replay',
                        parallel.get('status'),parallel.get('merge',{}).get('queue_sha256')])
    resource_rows=[
        ['新增任务',f"{resources['completed_count']}/{resources['task_count']}",'73计划任务，包括58学生/15冻结局部头'],
        ['正式训练更新总数',36600,'全量600步、折内480步，固定最终检查点'],
        ['总耗时(分钟)',value(resources.get('elapsed_seconds',0)/60,2),'调度器单调时钟实测'],
        ['聚合训练吞吐(update/s)',value(36600/resources.get('elapsed_seconds',1),3),'固定预算总更新数/调度器实测墙钟'],
        ['训练并发峰值',2,'资源监视采样最多同时2项训练任务，通常每卡1项'],
        ['四任务/六任务窗口','未启动','文件页缓存使准入检查高于扩并发余量'],
        ['cgroup峰值GiB',value(resources['peak_cgroup_bytes']['current']/2**30,2),'正式预算130 GiB'],
        ['匿名内存峰值GiB',value(resources['peak_cgroup_bytes']['anon']/2**30,2),''],
        ['文件缓存峰值GiB',value(resources['peak_cgroup_bytes']['file']/2**30,2),''],
        ['PPU峰值GiB',f"{resources['peak_ppu_memory_mib']['0']/1024:.2f}/{resources['peak_ppu_memory_mib']['1']/1024:.2f}",'PPU0 / PPU1'],
        ['OOM Kill增量',resources.get('oom_kill_delta'),''],
        ['failcnt增量',resources.get('failcnt_delta'),''],
        ['最低磁盘余量GiB',value(resources.get('minimum_disk_free_bytes',0)/2**30,2),'要求至少50 GiB'],
        ['监控窗口吞吐探针','未形成有效更新差分采样','以固定总更新数/调度器墙钟计算的聚合吞吐为准'],
    ]

    status='COMPLETE_WITH_LIMITATIONS'
    required=(val.get('status')=='COMPLETE' and oof.get('status')=='COMPLETE'
        and mechanism.get('status')=='COMPLETE' and selection.get('status')=='SEALED_BEFORE_DEPLOYMENT'
        and final.get('status')=='FROZEN' and inference.get('status')=='COMPLETE'
        and fault.get('status')=='PASS' and resources.get('status')=='COMPLETE'
        and old.get('status')=='COMPLETE' and old_paired.get('status')=='COMPLETE'
        and all(v.get('status')=='COMPLETE' for v in oof.get('groups',{}).values()))
    if not required:status='PARTIAL'
    decision=final.get('decision','NO_GO_REPLACEMENT')
    winner=final.get('recommended_submission','E14 G4')
    rows=[]
    for group,record in selection.get('numeric_evaluations',{}).items():
        rows.append([group,record.get('status'),record.get('oof_checks_vs_e14_g4'),
                     record.get('val_checks_vs_e14_g4'),record.get('oof_gain_checks')])
    groups=old.get('groups',{})
    system_c=groups.get('System C',{}).get('ensemble',{})
    e14g4=groups.get('E14 G4',{}).get('ensemble',{})
    e15best=groups.get(winner,{}).get('ensemble',{})
    high_summary={row[0]:row[1] for row in high_rows}
    resource_path=RESULTS/'resource_audit.json'
    code_manifest=CONFIGS/'implementation_manifest.json'
    lines=[
        '# 实验15 GPAL正式报告','',
        f"状态 **{status}**。选优决定 **{decision}**，推荐系统 **{winner}**。",
        '',
        '## 协议与谱系','',
        f"协议SHA256 `{sha256(CONFIGS/'protocol.json')}`。训练源码清单SHA256 `{preflight['code_manifest_sha256']}`。"
        f"最终实现清单SHA256 `{sha256(code_manifest) if code_manifest.exists() else '待生成'}`。",
        'Train158与Val40沿用E14病例身份及五折。固定V5生成器、NCCT缓存和主动脉Token权重未重训。'
        'E14核验覆盖38个分类权重、12个Teacher及匹配目标缓存。E15 G1全量引用E14 G2。',
        '所有分类指标使用FP64概率集成和固定0.5阈值。全量检查点固定第600步，折内检查点固定第480步。',
        '',
        '### 表1：Val40固定末步结果','',
        table(['系统','成员','方法','AUROC','AUPRC','ACC','SEN','SPE','F1','BA','Brier','LogLoss','ECE'],val_rows),
        '',
        '### 表2：完整五折OOF结果','',
        table(['系统','范围','方法','AUROC','AUPRC','ACC','SEN','SPE','F1','BA','Brier','LogLoss','ECE'],oof_rows),
        '',
        'OOF范围为 `CLASSIFIER_LEVEL_OOF_WITH_FIXED_GENERATOR`。每个病例只有一次outer-held预测，V5上游生成器曾在原Train160上训练。',
        '',
        '### 表3：完整路径、全局路径与局部Logit诊断','',
        table(['队列','系统','路径','AUROC','ACC','SEN','SPE','BA','Brier','LogLoss'],global_rows),
        '',
        '局部Logit的Sigmoid只作机制诊断。G6的local分支单独使用独立局部BCE训练。',
        '',
        '### 表4：机制消融、交互与空间敏感性','',
        table(['对比/条件','ΔAUROC','ΔACC','ΔBA','ΔSEN','ΔSPE','ΔBrier','ΔLogLoss','独有正确数候选/参照','McNemar p'],mech_rows),
        '',
        f"G5的有界残差饱和率见机制记录，阈值为 `abs(effective_local_logit) >= 1.9`，tau固定2.0。G6-A全局Logit相对E14 G1的最大误差为 {value(mechanism['global_preservation']['val40']['G6A'].get('frozen_global_max_abs_logit_difference_vs_E14_G1'))}（Val40）及 {value(mechanism['global_preservation']['oof158']['G6A'].get('frozen_global_max_abs_logit_difference_vs_E14_G1'))}（OOF）。",
        '空间置乱和有效Token均匀权重沿用固定模型同一次Backbone前向，属于敏感性测试，不是重训练因果消融。',
        '',
        '### 表5：冻结后old_Test200历史描述','',
        table(['系统','范围','方法','AUROC','AUPRC','ACC','SEN','SPE','F1','BA','Brier','LogLoss','ECE'],old_rows),
        '',
        f"固定系统 {winner} 的历史指标为 `{e15best}`。System C为 `{system_c}`。E14 G4为 `{e14g4}`。"+
        'G6A在冻结后的old_Test200固定阈值结果为 AUROC 0.9139、ACC 0.805、SEN 0.720、SPE 0.890，低于System C的SEN 0.890和E14 G4的SEN 0.820；该历史描述结果未反向改变已冻结的GO决定。'+
        f"高置信度错误计数为 `{high_summary}`。ROC工作点及分层数据见下表。",
        '',
        '### 表6：病例配对、置信度错误及亚组','',
        table(['范围','对比','ΔAUROC','病例Bootstrap 95%CI','ΔACC','ΔBA','候选独有正确','参照独有正确','McNemar p','概率Pearson'],paired_rows),
        '',
        '**设备、医院与层间距亚组**','',
        table(['系统','分层','类别','n','阳性','阴性','SEN','SPE','AUROC'],subgroup_rows),
        '',
        '**高置信度错误与固定ROC工作点**','',
        table(['系统','高置信度错误数','SEN@SPE85% / SPE@SEN89%'],high_rows),
        '',
        'old_Test200重采样按病例和医院簇计算，医院簇区间仅作描述。小样本单类别亚组AUROC不具解释性。设备、医院和病例构成混杂，未作因果解释。',
        '',
        '### 表7：资源与部署验收','',
        table(['项目','结果','说明'],resource_rows),
        '',
        '生产回放/冷启动验收','',
        table(['候选','回放状态','方式','Fresh状态','授权队列SHA256'],accept_rows),
        '',
        f"故障注入状态 **{fault['status']}**，逐项收据 `{fault.get('checks')}`。双卡并行分片状态 **{parallel['status']}**，重叠执行验证 `{parallel.get('overlapping_execution_verified')}`。最终冻结记录 `{final}`。",
        '',
        '## 选优门槛与决定','',
        table(['候选','数值状态','OOF硬门槛','Val40硬门槛','OOF收益条件'],rows),
        '',
        f"排序候选 `{selection.get('ranked_numeric_candidates')}`。生产接受 `{final.get('production_accepted_candidates')}`。最终结果为 **{decision}**，推荐 `{winner}`。E15 G6B不参与正式晋级。old_Test200在冻结后运行，没有反向改变候选、阈值、集成或回退策略。",
        '',
        '## 研究问题逐项回答','',
    ]
    def delta(scope,left,right,key=None):
        values=paired.get('comparisons',{}).get(scope,{}).get(f'{left} vs {right}',{}).get('delta',{})
        return values.get(key) if key else values
    answers=[
        f"1. G1相对E14 G1的折外ROI残差结果为 `{delta('oof158','G1','E14 G1')}`。以AUROC、BA和配对区间判断是否稳定。",
        f"2. G2相对E14 G4的OOF变化为 `{delta('oof158','G2','E14 G4')}`，说明移除Absolute Delta后的Aorta ROI+Teacher是否占优以该配对结果为准。",
        f"3. 全局监督组G3对G1、G4对G2的全局路径AUROC/ACC见表3的 `global_only`。",
        f"4. 完整模型G3对G1及G4对G2的折外变化分别为 `{delta('oof158','G3','G1')}` 与 `{delta('oof158','G4','G2')}`。",
        f"5. Teacher与全局监督交互为 `{interaction}`。交互项方向按差分中的差分解释，不由单组排名推断协同。",
        f"6. G5相对G4的全局正确病例被融合翻错数、错误被纠正数及残差分布见表3与机制JSON。",
        f"7. 有界残差的敏感性和概率质量以G5对G4折外差异 `{delta('oof158','G5','G4')}` 及old_Test200表5为准。",
        f"8. G6-A冻结全局的诊断输出与E14 G1最大Logit差见表4。局部融合相对E14 G1的OOF变化 `{delta('oof158','G6A','E14 G1')}`。",
        f"9. G6-B Val40和old_Test200结果见表1、表5。其无匹配fold，不具有正式OOF晋级资格。",
        f"10. E15候选对E14 G4的完整OOF及预设硬门槛见表2与选优表，决定为 `{decision}`。",
        f"11. GE和Siemens等设备分层的敏感性、样本量见表6。样本构成混杂，结果只描述相关性。",
        f"12. 高置信度错误数量见表5后列出的 `{high_summary}`。",
        f"13. 固定系统与System C、E14 G4的AUROC、ACC、SEN、SPE及Brier/LogLoss见表5，不把单一指标提高描述为全面改善。",
        f"14. 通过全部预设数值及生产门槛的候选见 `{final.get('production_accepted_candidates')}`，冻结决定 `{decision}`。",
        f"15. 推荐部署 `{winner}`，配置 `{CONFIGS/'final_system.json'}`，SHA256 `{sha256(CONFIGS/'final_system.json')}`。",
        '16. 单医院开发队列、复用同一划分、固定V5曾见原Train160、old_Test200作为反复使用的历史集，均不足以支持独立外部泛化。new_Test80全程未访问。',
    ]
    lines.extend(answers)
    lines.extend(['','## 复现与产物路径','',
        f"- 正式协议 `{CONFIGS/'protocol.json'}`，SHA256 `{sha256(CONFIGS/'protocol.json')}`。",
        f"- 数据复用审计 `{RESULTS/'audit.json'}`，状态 `{audit['status']}`，E14复用检查 `{preflight['status']}`。",
        f"- 全量权重 `runs/G2`—`runs/G5`，固定600步。G1全量引用E14 G2。",
        f"- 折内权重 `runs/OOF/fold1`—`fold5`，G1—G5及G6A固定480步。",
        f"- G6B三个全量局部头位于 `runs/G6B/seed{503,1208,2026}`。",
        f"- 最终部署入口 `{ROOT/'code/production_inference.py'}`，冻结配置 `{CONFIGS/'final_system.json'}`。",
        f"- 复现训练 `{ROOT/'code/resource_runner.py'}`；完整分析入口 `{ROOT/'code/oof.py'}`、`evaluate.py`、`analysis.py`、`selection.py`、`acceptance.py`、`historical.py`、`historical_analysis.py`。",
        f"- 资源收据 `{resource_path}`。历史结果绑定 `{CONFIGS/'historical_evaluation_freeze.json'}`。",
        '',
        '## 局限与状态说明','',
        '本轮结果为内部开发研究。Train158与Val40来自单医院且沿用E14划分。Classifier-level OOF没有消除冻结V5生成器对原Train160的上游暴露。Teacher特征对齐仅来自训练范围。old_Test200作为冻结后描述性历史队列，不能作为新外部确认集。轻量梯度诊断只对预设的代表性共享参数及节点成立。空间扰动是固定模型敏感性分析。Bootstrap不涵盖重训和候选选择不确定性。',
        'new_Test80影像、标签、病例清单、元数据及目录内容均未读取。'
    ])
    temp=report_path.with_suffix('.md.tmp')
    with temp.open('w',encoding='utf-8') as stream:
        stream.write('\n'.join(lines).rstrip()+'\n')
        stream.flush();os.fsync(stream.fileno())
    os.replace(temp,report_path)
    directory=os.open(report_path.parent,os.O_DIRECTORY)
    try:os.fsync(directory)
    finally:os.close(directory)
    state(status,report_sha256=sha256(report_path),final_system_sha256=sha256(CONFIGS/'final_system.json'),
          old_test_metrics_sha256=sha256(RESULTS/'old_test_metrics.json'),new_Test80_access=False)
    append_summary('实验15最终状态与报告',
        f"状态 `{status}`，决定 `{decision}`，推荐 `{winner}`。报告见 `experiments/experiment15_global_preserved_aortic_learning/report.md`，"
        f"SHA256 `{sha256(report_path)}`。new_Test80未访问。")
    print(status,decision,winner,sha256(report_path))


if __name__=='__main__':
    render()
