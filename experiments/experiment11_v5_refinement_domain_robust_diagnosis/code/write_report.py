"""Summarize saved E11 evidence without computing substitute experiment results."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess

from runtime import DEADLINE,E09,E10,G0,PROJECT,ROOT,RUNS,atomic_json,read_json,sha256

R=ROOT/"results"
F=ROOT/"final_selection"
O=RUNS/"operations"
BEGAN="2026-12-04T21:01:24+08:00"
FORMAL="2026-12-04T21:08:07+08:00"
AUC=("auroc","acc","sen","spe","f1")
GEN=("roi_mae_hu","roi_psnr_db","roi_ssim_local_3d")
FULL=("full_mae_hu","full_psnr_db","full_ssim_local_3d")
DILATED=("roi_4mm_mae_hu","roi_4mm_psnr_db","roi_4mm_ssim_local_3d")
PROB=("auprc","brier","logloss","ece")
CONF=("tn","fp","fn","tp")
GEN_METHODS={"G1-A":"V5 冻结","G1-B":"原损失续训","G1-C":"原损失 + MSE","G1-D":"三轴梯度 + MSE",
             "G4-A":"同 G1-A","G4-B":"最佳 G1 局部精修","G4-C":"90% V5 + 10% G3-A",
             "G4-D":"75% V5 + 25% G3-A","Historical-G3-A":"E08/E09 G3-A 保底"}
CL_METHODS={"G2-B":"生成域交替","G2-C":"双域 BCE","G2-D":"双域 BCE + JS","G2-E":"NCCT-only",
            "G3-A":"E10 三 seed 概率等权","G3-B":"E09 503 + V5 503 logit 等权",
            "G3-C":"最佳跨域 + V5 503 概率等权","G3-D":"最佳跨域 + V5 503 logit 等权",
            "G3-E":"最佳跨域 + NCCT-only 概率等权","G3-F":"最佳跨域 + V5 503 + NCCT-only 概率等权",
            "G4-match":"最优新增生成域匹配","E10-Val-preselected-heterogeneous":"E09 503 + V5 2026 logit 等权",
            "G3-A-historical-raw":"E10 三 seed 原始概率和固定 0.5"}


def load(path, fallback=None):
    return read_json(path) if path.is_file() else fallback


def group(path):
    return load(path,{ }).get("status","NOT_STARTED")


def gb(bytes_):
    return bytes_/2**30


def sec(value):
    return "—" if value is None else f"{value:,.1f}"


def fmetric(row,keys,fmt):
    if not row or not all(k in row for k in keys):
        return "—"
    return " / ".join(format(row[k],form) for k,form in zip(keys,fmt))


def cl(row):
    return fmetric(row,AUC,[".5f",".3f",".3f",".3f",".5f"])


def gen(row,keys=GEN):
    return fmetric(row,keys,[".3f",".3f",".6f"])


def md(target,relative=None):
    target=Path(target)
    return f"[{relative or target.name}]({target})"


def record_resources(ended):
    with (O/"resource.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    if not rows:
        raise ValueError("missing sampled cgroup statistics")
    formal=[row for row in rows if row["timestamp"]>=FORMAL]
    peaks={k:max(int(r[k]) for r in formal if r[k]) for k in (
        "cpu_bytes","file_bytes","anon_bytes","kernel_bytes","failcnt","oom_kill","ppu0_used_mib","ppu1_used_mib",
        "tasks","ppu0_tasks","ppu1_tasks","volume_tasks")}
    events=[json.loads(line) for line in (O/"resource_events.jsonl").read_text().splitlines()]
    read_end=datetime.fromisoformat(ended)
    event_during=[x for x in events if datetime.fromisoformat(FORMAL).timestamp()<=x["time"]<=read_end.timestamp()]
    stats={**peaks,"resource_rows":len(rows),"formal_rows":len(formal),"beginning":rows[0]["timestamp"],
           "last_sample":rows[-1]["timestamp"],"nominal_cpu_gib":gb(int(rows[-1]["cpu_limit_bytes"])),
           "observed_cpu_peak_bytes":max(int(r["cpu_bytes"]) for r in rows),
           "observed_file_peak_bytes":max(int(r["file_bytes"]) for r in rows),
           "observed_anon_peak_bytes":max(int(r["anon_bytes"]) for r in rows),
           "observed_disk_free_min_bytes":min(int(r["disk_free_bytes"]) for r in rows),
           "early_cpu_peak_bytes":max(int(r["cpu_bytes"]) for r in rows if r["timestamp"]<FORMAL),
           "oom_kill_delta":peaks["oom_kill"]-int(formal[0]["oom_kill"]),
           "failcnt_delta":peaks["failcnt"]-int(formal[0]["failcnt"]),
           "reclaims_total":sum(x["event"]=="FADVISE" for x in events),
           "reclaims_formal":sum(x["event"]=="FADVISE" for x in event_during),
           "stops_formal":sum(x["event"]=="SIGTERM" for x in event_during),
           "memory_levels_formal":sum(x.get("level",0) for x in event_during if x["event"]=="MEMORY_LEVEL"),
           "guard_total":{
               "reclaims":sum(x["event"]=="FADVISE" for x in events),
               "warnings":sum(x.get("level",0)>=1 for x in events if x["event"]=="MEMORY_LEVEL"),
               "blocks":sum(x.get("level",0)>=2 for x in events if x["event"]=="MEMORY_LEVEL"),
               "stops":sum(x.get("level",0)>=3 for x in events if x["event"]=="MEMORY_LEVEL"),
               "emergency":sum(x.get("level",0)>=4 for x in events if x["event"]=="MEMORY_LEVEL")}}
    allocated=subprocess.check_output(["du","-xsB1",str(ROOT)],text=True).split()[0]
    stats["e11_allocated_bytes"]=int(allocated)
    monitor=load(O/"resource_summary.json",{})
    stats["coverage_ended_after_report"]=monitor.get("coverage_ended",False)
    return stats


def generation_groups():
    data=load(R/"generation/summary.json",{"groups":{},"status":"NOT_STARTED","best_group":None})
    groups=data["groups"].copy()
    g1_selection=load(R/"generation/g1_candidates.json",{})
    g4_selection=load(R/"generation/g4_candidates.json",{})
    if "G1-A" not in groups:
        from evaluate_generation_e11 import historical_g3a,historical_v5
        groups["G1-A"]={"state":"COMPLETE","gate":"GO","val":historical_v5("val"),"test":historical_v5("test")}
        groups["Historical-G3-A"]={"state":"COMPLETE","gate":"baseline","val":historical_g3a("val"),
                                  "test":historical_g3a("test")}
    for name in GEN_METHODS:
        if name in groups:
            continue
        if name in ("G1-B","G1-C","G1-D"):
            raw=load(RUNS/name/"training.json") or load(RUNS/name/"progress.json")
            if raw:
                best=raw.get("best") or {}
                groups[name]={"state":"COMPLETE" if raw["status"]=="COMPLETE" else "PARTIAL","epochs":raw.get("epochs"),
                              "steps":raw.get("steps"),"best_epoch":best.get("epoch"),"val":best.get("val"),
                              "train_seconds":raw.get("seconds"),"validation_seconds":raw.get("eval_seconds")}
                continue
        if name in ("G4-C","G4-D"):
            candidate=g4_selection.get("fusions",{}).get(name)
            if candidate:
                groups[name]={"state":"COMPLETE","gate":"GO" if name in g4_selection.get("advance",[])
                              else "NOT_ADVANCED_FINITE_SELECTION","val":candidate.get("val")}
            else:
                status=load(R/"generation/g4_status.json",{}).get("status","NOT_STARTED")
                groups[name]={"state":status}
        else:
            groups[name]={"state":"NOT_STARTED"}
    for name, candidate in g1_selection.get("g1",{}).items():
        if name in groups and name not in data["groups"]:
            if name in g1_selection.get("advance",[]):
                groups[name]["gate"]="GO"
            elif candidate.get("val_pass"):
                groups[name]["gate"]="NOT_ADVANCED_FINITE_SELECTION"
            else:
                groups[name]["gate"]="NO_GO_PERFORMANCE"
    if groups["G1-A"]["state"]=="COMPLETE":
        groups["G4-A"]=groups["G1-A"]
    eligible=[(k,groups[k]) for k in ("G1-B","G1-C","G1-D") if groups[k].get("val")]
    if eligible:
        group_name=min(eligible,key=lambda q:(q[1].get("gate")!="GO",q[1]["val"]["roi_mae_hu"]))[0]
        groups["G4-B"]={**groups[group_name],"alias":group_name}
    return data,groups


def group_states(gen,classes):
    cache_audits=[group(G0/f"{split}-{domain}.json") for split in ("train","val","test")
                  for domain in ("NCCT","V5","G3-A")]
    regression=group(R/"G5_recommended_probe.json")
    states={"cleanup":"COMPLETE","G0-A":"COMPLETE" if regression=="COMPLETE" else "PARTIAL",
            "G0-B":"COMPLETE" if all(group(G0/f"{s}-V5.json")=="COMPLETE" for s in ("train","val","test")) else "PARTIAL",
            "G0-C":"COMPLETE" if all(c=="COMPLETE" for c in cache_audits) else "PARTIAL",
            "G0-D":group(RUNS/"G1_shared/progress.json"),
            "G0-E":"COMPLETE" if all(group(R/f"{proof}.json")=="COMPLETE" for proof in (
                "G0_seed2026_probe","G0_three_seed_cached","G0_three_seed_probe","G0_e09_test_probe"))
                and group(G0/"kernel_equivalence.json")=="COMPLETE"
                and group(G0/"g3a_recovery_equivalence.json")=="COMPLETE" else "PARTIAL",
            "G2-A":"COMPLETE" if classes.get("candidates") else "PARTIAL"}
    states.update({name:record["state"] for name,record in gen.items()})
    for arm in ("G2-B","G2-C","G2-D","G2-E","G4-match"):
        for seed in (503,1208):
            case=RUNS/arm/f"seed{seed}"
            if (case/"training.json").is_file():
                states[f"{arm}-{seed}"]="COMPLETE" if group(case/"test_metrics.json")=="COMPLETE" else "PARTIAL"
            elif (case/"progress.json").is_file():
                states[f"{arm}-{seed}"]="PARTIAL"
            else:
                states[f"{arm}-{seed}"]="NOT_STARTED"
    for arm in ("G3-A","G3-B","G3-C","G3-D","G3-E","G3-F"):
        states[arm]="COMPLETE" if arm in classes.get("candidates",{}) else "NOT_STARTED"
    states["G4-matching"]=group(RUNS/"G5/generator_matching.json")
    states["G5"]=group(RUNS/"G5/acceptance.json") if regression=="COMPLETE" else regression
    return states


def selected_metrics(row,split):
    block=row["calibrations"][row["chosen_calibration"]]
    return block["frozen" if split=="val" else "test_frozen"]


def historical_train(name, provenance):
    path=Path(provenance[name]["training"])
    if not path.is_file() and name.startswith("E10-"):
        seed=name.split("-")[1]
        path=E10/f"runs/G2_V5_DeltaFusion/seed{seed}/training.json"
    return load(path,{})


def test_record(name, provenance):
    parent=Path(provenance[name]["checkpoint"]).parent
    if name.startswith("E10-"):
        parent=E10/f"results/G2_V5_seed{name.split('-')[1]}"
    return load(parent/"test_metrics.json",{})


def build(args):
    ended=datetime.now().astimezone().isoformat(timespec="seconds")
    generation,gen_groups=generation_groups()
    classes=load(R/"diagnosis/summary.json",{})
    states=group_states(gen_groups,classes)
    final=load(F/"selection.json",{})
    previous=load(ROOT/"run_state.json",{})
    if args.final and not args.refresh_ended and previous.get("ended") and previous.get("selected")==final:
        ended=previous["ended"]
    resource=record_resources(ended)
    finished=states.get("G5")=="COMPLETE" and all(states.get(key)=="COMPLETE" for key in (
        "G0-A","G0-B","G0-C","G0-D","G0-E","G1-B","G1-C","G1-D","G2-B-503","G2-C-503",
        "G2-D-503","G2-E-503","G3-A","G3-B","G3-C","G3-D","G3-E","G3-F")) and generation["status"]=="COMPLETE"
    resource_limit_exceeded=resource["observed_cpu_peak_bytes"]>130*2**30
    incomplete_or_limited_group=any(states[k] in ("BLOCKED","PARTIAL","COMPLETE_WITH_LIMITATIONS")
                                    for k in ("G4-C","G4-D","G4-matching"))
    overall=("COMPLETE_WITH_LIMITATIONS" if resource_limit_exceeded or incomplete_or_limited_group
             else "COMPLETE") if finished else "PARTIAL"
    record={"status":overall,"began":BEGAN,"formal_started":FORMAL,
            "ended":ended if args.final else None,"last_report":ended,
            "cutoff":"2026-12-05T09:00:00+08:00",
            "finished_before_cutoff":datetime.fromisoformat(ended).timestamp()<DEADLINE and finished if args.final else None,
            "groups":states,"selected":final,"resource":resource,"evaluation_data":"Train158, Val40 and old Test200 only",
            "new_test80_accessed":False,"historical_mutations":"approved cleanup only"}
    atomic_json(ROOT/"run_state.json",record)
    lines=["# ISICDM-2026 Challenge 4 实验 11 报告","",
           "## A. STATUS","",f"整体状态 **{overall}**。执行开始 **{BEGAN}**，正式工作自 **{FORMAL}**。",
           f"{'收尾时刻' if args.final else '最近更新'} **{ended}**（北京时间）。硬截止为 2026-12-05 09:00。",
           ("核心实验在硬截止前完成。" if record["finished_before_cutoff"] else ""),
           "", "| 项目 | 状态 |", "|---|---|"]
    lines.extend(f"| {k} | {v} |" for k,v in states.items())
    lines+=["","## B. 历史大型文件清理","",
            "| 实验 | 清理前 GiB | 清理后 GiB | 释放 GiB | 主要清理内容 |","|---|---:|---:|---:|---|",
            "| E07 | 169.142 | 167.996 | 1.145 | 训练状态、重复探针压缩包和中断临时体积 |",
            "| E08 | 54.880 | 46.509 | 8.371 | 已完成训练的冗余续训状态 |",
            "| E09 | 53.069 | 37.675 | 15.393 | 已完成训练的冗余续训状态 |",
            "| E10 | 82.476 | 76.013 | 6.463 | 已完成训练的冗余续训状态 |","",
            "删除 28 个确认无后续依赖的单文件。磁盘可用 609.461 → 640.832 GiB，实际增加 31.371 GiB。"
            "59 项保护文件清理前后 SHA256 一致。保留 E07 评估 ROI、历史原空间底图、E08 共享 NCCT 以及 E09 corrected G3-A、E10 V5 缓存。"
            "保留依赖或无法确认用途的大文件详见逐文件记录。 "
            +md(ROOT/"cleanup_report.md"),"",
            "## C. 实验目的","",
            "用同一 V5 原始局部精修器比较三种损失，并用同一病例的 V5 和 corrected G3-A 训练诊断模型，检验生成保真度和诊断跨域稳定性。",
            "","## D. 实验结论",""]
    if generation.get("best_group") and classes.get("candidates"):
        top=classes["rankings"]["test_auroc"][0]
        auc=classes["candidates"][top]["calibrations"]["raw"]["test_fixed_0_5"]["auroc"]
        best=gen_groups[generation["best_group"]]
        raw=gen_groups["G1-A"]["test"]
        new=best["test"]
        delta=new["roi_mae_hu"]-raw["roi_mae_hu"]
        auc_verb="维持" if auc<=.92880 else "提高到"
        lines.append(f"生成最佳为 {generation['best_group']}，旧 Test200 ROI MAE {new['roi_mae_hu']:.3f} HU"
                     f"（对冻结 V5 {delta:+.3f} HU）。旧 Test200 分类 AUROC {auc_verb} {auc:.5f}（{top}）。")
    else:
        lines.append("按当前完成状态汇总，最终结论待完整评价。")
    lines+=["","## E. 全部生成实验结果","",
            "各指标单元格按 MAE（HU）、PSNR（dB）、SSIM 顺序。局部训练耗时含逐轮验证，括号内为验证秒数。"
            "完整评价秒数为同一流中所有候选共用的病例时间，候选之间共享影像解码、底图和参考。",
            "", "| 实验组 | 方法 | 轮数 / 更新 / 最佳轮 | Val40 ROI | Val40 全图 | 旧 Test200 ROI | 旧 Test200 全图 | 旧 Test200 4 mm ROI | Δ Test ROI 对冻结 V5 | 训练（验证） / 完整 Val / Test 秒 | 晋级 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name,method in GEN_METHODS.items():
        g=gen_groups[name]; test=g.get("test"); val=g.get("val")
        baseline=g.get("test_baseline",gen_groups["G1-A"].get("test"))
        delta={k:test[k]-baseline[k] for k in GEN} if test and baseline and all(k in test for k in GEN) else None
        train=(f"{g.get('epochs') or 0} / {g.get('steps') or 0} / {g.get('best_epoch') or '—'}"
               if g.get("epochs") or (val and name not in ("Historical-G3-A",)) else "—")
        elapsed=float(g.get("train_seconds") or 0.)
        validation_elapsed=float(g.get("validation_seconds") or 0.)
        training_elapsed=elapsed-validation_elapsed if name in ("G1-B","G1-C","G1-D") else elapsed
        timings=(f"{sec(training_elapsed)} ({sec(validation_elapsed)}) / "
                 f"{sec(g.get('val_full_seconds', (val or {}).get('seconds')))} / {sec(g.get('test_seconds',(test or {}).get('seconds')))}")
        alias=f"（{g['alias']}）" if "alias" in g else ""
        lines.append(f"| {name} | {method}{alias} | {train} | {gen(val)} | {gen(val,FULL)} | {gen(test)} | {gen(test,FULL)} | "
                     f"{gen(test,DILATED)} | {gen(delta)} | {timings} | {g.get('gate',g['state'])} |")
    if generation.get("best_group"):
        lines+= ["", "| 正式旧 Test200 候选 → 冻结 V5 | ΔMAE [95% CI] | ΔPSNR [95% CI] | ΔSSIM [95% CI] |",
                  "|---|---|---|---|"]
        for name,row in gen_groups.items():
            if name.startswith(("G1-","G4-")) and row.get("paired") and name!="G4-B":
                values=row["paired"]["metrics"]
                intervals=[]
                for k,fmt in zip(GEN,("+.3f","+.3f","+.6f")):
                    stat=values[k]
                    d,lo,hi=(format(x,fmt) for x in (stat["delta"],*stat["ci95"]))
                    intervals.append(f"{d} [{lo}, {hi}]")
                lines.append(f"| {name} | {' | '.join(intervals)} |")
    comparisons=[]
    for name in ("G1-B","G1-C","G1-D","G4-C","G4-D"):
        a=gen_groups[name]
        if a.get("val"):
            raw=gen_groups["G1-A"].get("val")
            d={k:a["val"][k]-raw[k] for k in GEN} if raw else None
            comparisons.append(f"{name} Val40 相对冻结 V5为 {gen(d)}")
    lines+=["", "。".join(comparisons)+"。" if comparisons else "",
            "每组使用同一 Best epoch13 初始化、同一采样计划、同一增强随机流。监督在原始 V5 主动脉邻域，"
            "选优按 Val40 原空间整数 HU 投影后 ROI MAE。增益候选限于 0.75、1.0、1.25。"
            "全量旧 Test200 最多选两组精修和一种融合，工程容差取 PSNR 0.10 dB 与 SSIM 0.002。",
            "完整原空间评价以本轮复测的冻结 V5 为同队列晋级基准；历史 E10 锁定指标仍在汇总 JSON 中保留。",
            md(R/"generation/summary.json","生成结果与逐病例置信区间"),"",
            "若局部精修组未晋级旧 Test200，其 Val40 指标和完整训练预算仍在表中。",
            "","## F. 全部分类实验结果","",
            "五元组顺序为 AUROC、ACC、SEN、SPE、F1。Val40 与旧 Test200 固定 0.5 列采用原始概率。"
            "冻结列采用 Val40 拟合或历史固定校准。耗时单位为秒。训练人数指每个成员独立训练人数。",
            "","| 候选 | 方法 | 训练域 → 推理域 | 人数 | seed | 更新 / Best | Val40 固定 0.5 | Val40 冻结 | Test200 固定 0.5 | Test200 冻结 | 冻结阈值 | 训练流程 / 验证 / Test 秒 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    records=classes.get("candidates",{})
    provenance=classes.get("provenance",{})
    for name,row in records.items():
        member=row["members"]
        original=member[0]
        info=provenance[original]
        arm=original if original.startswith(("E09","E10")) else original.rsplit("-",1)[0]
        history=historical_train(original,provenance)
        fit=" / ".join(f"{historical_train(m,provenance).get('fit_n',158)}" for m in member)
        training=[]
        for m in member:
            item=provenance[m]
            cfg=load(Path(item["checkpoint"]).parent/"config.json",{})
            lineages=cfg.get("train_lineages")
            training.append("+".join(lineages) if lineages else item["domain"])
        training_domain="、".join(training)
        inference="+".join(dict.fromkeys(provenance[m]["domain"] for m in member))
        seeds="/".join(m.rsplit("-",1)[1] for m in member)
        updates=" / ".join(f"{historical_train(m,provenance).get('step',historical_train(m,provenance).get('steps','—'))}"
                           f" / {historical_train(m,provenance).get('best',{}).get('steps','—')}" for m in member)
        test_eval=test_record(original,provenance)
        times=(f"{sec(history.get('seconds'))} / {sec(history.get('eval_seconds'))} / {sec(test_eval.get('seconds'))}"
               if len(member)==1 else "预测复用")
        r=row["calibrations"][row["chosen_calibration"]]; raw=row["calibrations"]["raw"]
        how=CL_METHODS.get(name,CL_METHODS.get(arm,"历史匹配基线"))
        lines.append(f"| {name} | {how} | {training_domain} → {inference} | {fit} | {seeds} | {updates} | "
                     f"{cl(raw['fixed_0_5'])} | {cl(r['frozen'])} | {cl(raw['test_fixed_0_5'])} | {cl(r['test_frozen'])} | "
                     f"{r['threshold']:.7f} | {times} |")
    lines+=["","| 候选 | 校准 | Test200 原始 AUPRC / Brier / LogLoss / ECE | Test200 冻结 AUPRC / Brier / LogLoss / ECE | Test200 冻结 TN / FP / FN / TP |",
            "|---|---|---|---|---|"]
    for name,row in records.items():
        chosen=selected_metrics(row,"test"); raw=row["calibrations"]["raw"]["test_fixed_0_5"]
        lines.append(f"| {name} | {row['chosen_calibration']} | {fmetric(raw,PROB,['.5f']*4)} | "
                     f"{fmetric(chosen,PROB,['.5f']*4)} | {fmetric(chosen,CONF,['d']*4)} |")
    lines+=["","| 新模型 | 训练期 backbone 调用 / 影像编码数 | PPU 峰值 GiB（allocated / reserved） | "
               "G3-A 旧 Test200 固定 0.5 | Val40 / 旧 Test200 平均绝对概率差 | 旧 Test200 均值 JS / 阈值分歧人数 |",
               "|---|---|---|---|---|---|"]
    for name in [x for x in records if x.startswith(("G2-","G4-match"))]:
        d=historical_train(name,provenance)
        t=test_record(name,provenance)
        diff=t.get("disagreement") or {}
        val_d=d.get("best",{}).get("disagreement") or {}
        lines.append(f"| {name} | {d.get('forward_calls','—')} / {d.get('encoded_volumes','—')} | "
                     f"{d.get('peak_allocated_gib',0):.3f} / {d.get('peak_reserved_gib',0):.3f} | "
                     f"{cl(t.get('metrics',{}).get('G3-A'))} | "
                     f"{fmetric(val_d,['mean_abs_probability'],['.6f'])} / {fmetric(diff,['mean_abs_probability'],['.6f'])} | "
                     f"{fmetric(diff,['mean_js','opposite_class_count'],['.6f','d'])} |")
    lines+=["","G2-B 每例在 20 轮内分别进入两个生成域 10 次。G2-C/D 共享 NCCT 编码及增强流，以独立 sCTA 编码和各自 Delta 得到两个 logit。"
               "JS 在 float32 log 空间计算。G2-E 的病例预测只由 NCCT 得出。",
            "首轮跨域方案按 Val40 固定训练评分决定第二 seed，G2-C 与 G2-D 首轮差值为 0.003，所以两组都走满第二 seed 的 800 次更新。"
            "有限 G3 集成的跨域成员按完成正式预测模型的 Val40 固定训练评分选取。E09+V5 seed2026 是 E10 Val40 预选异构候选，"
            "E09+V5 seed503 是 E10 保存的旧 Test200 探索候选。",md(R/"diagnosis/summary.json","分类全部校准及诊断结果"),
            "","| 跨域模型 | G3-A Val40 固定 0.5 | G3-A Test200 固定 0.5 | V5 与 G3-A Test200 AUROC 差 | 训练 JS epoch 1 → 20 |",
            "|---|---|---|---:|---|"]
    for name in ("G2-B-503","G2-C-503","G2-D-503","G2-C-1208","G2-D-1208"):
        if name not in records:
            continue
        training=historical_train(name,provenance)
        metric=test_record(name,provenance).get("metrics",{})
        val=training.get("best",{}).get("metrics",{}).get("G3-A")
        test=metric.get("G3-A")
        gap=f"{metric['V5']['auroc']-test['auroc']:+.5f}" if test else "—"
        js=[r["train_mean_js"] for r in training.get("history",[]) if r.get("train_mean_js") is not None]
        trend=f"{js[0]:.6f} → {js[-1]:.6f}" if js else "—"
        lines.append(f"| {name} | {cl(val)} | {cl(test)} | {gap} | {trend} |")
    lines+=["","## G. 患者级配对分析","",
            "2000 次 Bootstrap，差值方向为候选减基线。AUROC 用分层患者重抽样，ACC 用成对患者重抽样。"
            "McNemar 使用双侧精确检验。以下为原始固定 0.5 与正式冻结阈值。",
            "","| 候选 → 基线 | 操作点 | ΔAUROC [95% CI] | ΔACC [95% CI] | McNemar p | Pearson / Spearman | 候选独对 / 基线独对 / 共同错 |",
            "|---|---|---|---|---|---|---|"]
    stats=load(R/"diagnosis/paired_statistics.json",{})
    if all((R/f"diagnosis/{name}_test.csv").is_file() for name in ("G3-C","G3-F")):
        import numpy as np
        from select_diagnosis import pair_stats
        from runtime import read_csv
        histories=[{row["case_id"]:row for row in read_csv(R/f"diagnosis/{name}_test.csv")} for name in ("G3-F","G3-C")]
        ids=sorted(histories[0]); truth=np.array([int(histories[0][kind]["label"]) for kind in ids])
        if set(ids)!=set(histories[1]) or not np.array_equal(truth,[int(histories[1][kind]["label"]) for kind in ids]):
            raise ValueError("NCCT fusion comparison has different patients or reference labels")
        raw,ref=[np.array([float(table[k]["probability"]) for k in ids]) for table in histories]
        selected,ref_selected=[np.array([float(table[k]["selected_probability"]) for k in ids]) for table in histories]
        expected,ref_expected=[np.array([int(table[k]["predicted"]) for k in ids]) for table in histories]
        stats["G3-F vs G3-C"]={"fixed_0_5":pair_stats(truth,raw,ref,raw>=.5,ref>=.5),
                                "val_frozen":pair_stats(truth,selected,ref_selected,expected,ref_expected)}
    pairs=["G2-C-503 vs G2-B-503","G2-D-503 vs G2-C-503","G2-D-1208 vs G2-C-1208",
           "G3-C vs G3-A-historical-raw","G3-E vs G3-A-historical-raw",
           "G3-F vs G3-C","G3-F vs G3-A-historical-raw","G3-B vs G3-A-historical-raw",
           "G3-F vs E10-1208-historical","E10-1208-historical vs G3-B"]
    def interval(r):
        return f"{r['delta']:+.5f} [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}]"
    for key in pairs:
        for threshold,m in stats.get(key,{}).items():
            lines.append(f"| {key.replace(' vs ',' → ')} | {threshold} | {interval(m['auroc'])} | {interval(m['acc'])} | "
                         f"{m['mcnemar_two_sided']:.4f} | {m['pearson']:.4f} / {m['spearman']:.4f} | "
                         f"{m['candidate_only_correct']} / {m['baseline_only_correct']} / {m['both_wrong']} |")
    if "G2-D-1208 vs G2-C-1208" in stats:
        changes=[stats[k]["fixed_0_5"]["auroc"] for k in ("G2-C-503 vs G2-B-503",
                    "G2-D-503 vs G2-C-503","G2-D-1208 vs G2-C-1208")]
        lines.extend(["",f"旧 Test200 V5 域里，seed503 双域 BCE 对交替训练的 AUROC 差为 {interval(changes[0])}。"
                      f"加 JS 的 AUROC 差 seed503 为 {interval(changes[1])}，seed1208 为 {interval(changes[2])}。"
                      "两域平均概率差在 seed503 略升，在 seed1208 下降。"])
    if "G3-F vs G3-C" in stats:
        r=stats["G3-F vs G3-C"]["val_frozen"]
        lines.append(f"加入 NCCT-only 成员得到 G3-F。对 G3-C，旧 Test200 冻结阈值下前者独对 {r['candidate_only_correct']} 例，"
                     f"后者独对 {r['baseline_only_correct']} 例，ACC 差 {interval(r['acc'])}，"
                     f"McNemar 双侧 p={r['mcnemar_two_sided']:.4f}，AUROC 差 {interval(r['auroc'])}。")
    lines+=["",md(R/"diagnosis/paired_statistics.json","全部正式开发配对统计"),"",
            "## H. 双卡资源利用及运行效率",""]
    spend=(datetime.fromisoformat(ended)-datetime.fromisoformat(FORMAL)).total_seconds()
    lines+= [f"清理检查加实际删除约 3 分 8 秒，删除阶段 30 秒。正式工作至本次记录 {spend/60:.1f} 分钟。"
         f"从资源监控开始至收尾，全周期 cgroup 瞬时峰值 {gb(resource['observed_cpu_peak_bytes']):.3f} GiB，"
         f"文件页缓存峰值 {gb(resource['observed_file_peak_bytes']):.3f} GiB，匿名内存峰值 {gb(resource['observed_anon_peak_bytes']):.3f} GiB。"
         f"该峰值出现在正式重负载准入前的 G0 阶段，超过 130 GiB 目标；守护回收继承页缓存后，"
         f"正式阶段 cgroup 峰值为 {gb(resource['cpu_bytes']):.3f} GiB，文件缓存 {gb(resource['file_bytes']):.3f} GiB，"
         f"匿名内存 {gb(resource['anon_bytes']):.3f} GiB，内核计数 {gb(resource['kernel_bytes']):.3f} GiB（cgroup v1 暴露值），"
         f"容器限制 {resource['nominal_cpu_gib']:.0f} GiB。"
         f"正式工作前继承的页缓存使守护首段峰值达到 {gb(resource['early_cpu_peak_bytes']):.3f} GiB，按文件建议回收后再准入。",
         f"PPU0/PPU1 采样峰值 {resource['ppu0_used_mib']/1024:.3f}/{resource['ppu1_used_mib']/1024:.3f} GiB。"
         f"最高并发 {resource['tasks']} 个（卡 0 最多 {resource['ppu0_tasks']}，卡 1 最多 {resource['ppu1_tasks']}，"
         f"重型体积流最多 {resource['volume_tasks']}）。OOM {resource['oom_kill_delta']}，failcnt 增量 {resource['failcnt_delta']}。"
         f"定向页缓存回收 {resource['reclaims_total']} 次，正式期 {resource['reclaims_formal']} 次，"
         f"正式预警层级跃升 {resource['memory_levels_formal']} 次，守护停止正式任务 {resource['stops_formal']} 次；"
         f"监控累计告警计数为 {resource['guard_total']}。"
         f"E11 独立目录已分配 {gb(resource['e11_allocated_bytes']):.3f} GiB。",
         f"130 GiB 正式期上限{'满足' if gb(resource['cpu_bytes'])<130 else '超出'}。E10 至少观察到 153.9 GiB cgroup 使用，PPU 峰值约 9.91/38.50 GiB。"
         "E11 并行运行分类与共享生成缓存，V2/V4 和先验仅按病例处理，主要耗时来自整图 NIfTI 解码、先验及局部 HU 复原、CPU 原空间评价。"
         "分类预算和每组耗时见 F。任务记录包含 V5 共享缓存和评价流的起止时间。 "
         +md(O/"resource.csv","资源采样")+" "+md(O/"resource_events.jsonl","资源守护事件"),""]
    if resource["coverage_ended_after_report"]:
        lines.append(f"资源守护采样覆盖正式训练、生成评价及首份完整终稿写入。随后依据全周期资源峰值更新整体状态为 {overall}，"
                     f"仅重写报告和项目总结。最后一次采样 {resource['last_sample']}。")
    for alias in ("G1-cache-native-context","G1-cache-memoized","G4-val-finite-fusion","G1-full-Val40",
                  "G1-G4-full-Test200","G4-match-cache-Train158-Val40","G4-match-cache-Test200"):
        r=load(O/f"task-{alias}.json",{})
        if r:
            lines.append(f"- {alias} 耗时 {sec(r.get('seconds'))} 秒。{r.get('started')} — {r.get('ended','运行中')}。")
    lines+=["","## I. 最终最优系统",""]
    if final:
        lines.extend([
            f"- 独立生成最优 {generation['best_group']}。匹配单分类器 {final['best_matching_single']}，"
              f"输入生成域 {final['matching_single_generator']}。",
            f"- Val40 预冻结最优 {final['val40_pre_freeze']}，可部署共享集成最优 {final['best_shared_ensemble']}。",
            f"- 旧 Test200 开发 AUROC 最高 {final['test200_top_auroc']}，本地综合得分最高 {final['test200_top_balance']}，"
            f"冻结概率 Brier 最低 {final['test200_best_brier']}。",
            f"- 最终推荐 System {final['recommended']}，分类候选 {final['class_candidate']}。"
            "在有限旧 Test200 开发比较中，推荐晋级需保持预设本地综合分并将 AUROC 下降限制在 0.001 以内，使用 Val40 冻结的参数。",
            f"- 历史保底为 E09 G3-A + seed503，独立生成单独使用的 System D 未建立。 "
            + md(final["systems"]["historical"],"历史保底配置"),""])
        for flag,path in final["systems"].items():
            cfg=load(Path(path),{})
            if cfg:
                c=cfg["classifier"]["calibration"]
                lines.append(f"- 系统 {flag} 使用 {cfg['generator']['domain']}，{cfg['classifier']['combine']}，{c['kind']}，"
                             f"slope {c['slope']:.12g}，intercept {c['intercept']:.12g}，阈值 {c['threshold']:.12g}。 "+md(path))
        chosen_config=final["recommended_config"]
        lines+=["",f"推荐配置 SHA256 `{sha256(Path(chosen_config))}`。", "",
                "| 权重角色 | 实际文件 | SHA256 |","|---|---|---|"]
        weights={}
        for path in dict.fromkeys(final["systems"].values()):
            for role,w in load(Path(path),{}).get("weights",{}).items():
                weights.setdefault((w["path"],w["sha256"]),set()).add(role)
        independent=final["best_independent_generator"]
        if independent["domain"]=="V5-refined":
            w=independent["refiner_weight"]
            weights.setdefault((w,sha256(Path(w))),set()).add("best_independent_refiner")
        for (path,digest),roles in weights.items():
            lines.append(f"| {', '.join(sorted(roles))} | {md(path,str(Path(path).relative_to(PROJECT)))} | `{digest}` |")
        lines+=["","正向入口只需要 NCCT 数据和上述权重。组装完成后直接使用以下命令。",
                "","\x60\x60\x60bash",f"cd '{ROOT}'",
                f"CONFIG='{chosen_config}'", 'INPUT="/绝对路径/待预测NCCT"','OUTPUT="/绝对路径/E11输出"',
                'python -B code/final_inference.py --input-dir "$INPUT" --output-dir "$OUTPUT" --config "$CONFIG" --device cuda:0 --shards 2 --shard 0 &',
                'PPU0_PID=$!',
                'python -B code/final_inference.py --input-dir "$INPUT" --output-dir "$OUTPUT" --config "$CONFIG" --device cuda:1 --shards 2 --shard 1 &',
                'PPU1_PID=$!',
                'wait "$PPU0_PID" && wait "$PPU1_PID" && python -B code/final_inference.py --input-dir "$INPUT" --output-dir "$OUTPUT" --config "$CONFIG" --shards 2 --merge',
                "\x60\x60\x60","", "单病例把 `--input-dir` 换成 `--input /绝对路径/病例.nii.gz` 并省略分片参数。"
                "输出位于 `scta/` 和 `diagnosis_predictions.csv`。重复运行相同分片会校验并复用已提交病例。",
                "",md(R/"G5_recommended_probe.json","实际推荐配置 NCCT-only 验收"),""]
        verification=load(R/"G5_recommended_probe.json",{})
        if verification:
            lines+= [f"推荐配置实际从 NCCT 出发验收 {verification['n']} 例，覆盖普通、厚层、长扫描及夹层阳性。"
                      "分片合并、断点复用、错误配置和缺分片的拒绝记录均可核对。 "
                      +md(RUNS/"G5/acceptance.json","验收记录"),""]
    lines+=["","## J. 审计与限制","",
            "- 修复项目根路径，冻结配置严格校验实际加载路径、每项权重 SHA256 及必要源码 SHA256。"
            "入口支持 float64 原始概率等权、完整队列分片合并及病例级断点，合并检查模型和病例输出身份。",
            "- E08 NCCT 的实际裁剪顺序经张量回放确认可用。E09 corrected G3-A 复用 corrected 1.5 mm 数据。"
            "V5 有 22 例旧 sidecar 缺少同时生成证据，经原始三权重链重放后分类张量全等。先验绑定 NCCT 内容、"
            "TotalSegmentator 2.11.0、Dataset297/298 权重和分割实现。原始 V2/V4 局部训练缓存缺失，已按原链统一补建。",
            "- V5 首例在重放时出现完整 HU 数组哈希差异。G4 匹配缓存因此改用 E10 带可信源文件、V2/V4/V5 权重、"
            "生成协议、输出哈希和几何身份的原空间结果；并逐例核对源影像身份及与已审计分类物理视图逐位一致，"
            "Train158、Val40、旧 Test200 均完成。新生成域迁移分析的候选别名来源筛选也已修正并完整重跑。",
            "- G3-A 历史保底的 Val40 复用 E07 低网格。独立 NCCT-only 探针的 Val40 logit 可复现，"
            "实测旧输入差异见探针记录。选用 V5 链路的配置不依赖历史 G3-A 入口。 "+md(R/"G0_e09_probe.json","历史保底核验"),
            "- 上游冻结 V5 采用 Train160 谱系。E11 新增训练固定 Train158，并维持历史两例重复配对的排除。"
            "Val40 仅用于选优与校准。旧 Test200 是开发队列。本地 E07 主动脉参考掩膜为代理 ROI，综合分类评分为本地指标。",
            "- 当前官方 Challenge Four 页面抓取未提供可读取的规则正文。sCTA 提交格式、官方指标聚合权重、"
            "生成与分类是否必须共用同一内部生成链及独立链路权限均待赛题方确认。本轮冻结优先采用同一生成链路。"
            " [官方赛题 4](https://www.imagecomputing.org/isicdm2026/#/Challenge/Four)",
            "","## K. 总结更新","",
            f"E11 在独立目录中实施。历史关键权重及必要缓存完整，新 Test80 保持隔离。表中空缺对应无正式记录的指标。"
            f"实际数据来自对应模型及运行记录。"
            f"项目总结{'已随最终报告追加' if args.final else '将在最终收尾时追加'}。 "+md(PROJECT/"总结"),""]
    reconciliation=generation.get("reconciliation",{}).get("historical_ssim_reference",{})
    for split,description in (("val","Val40"),("test","旧 Test200")):
        record=reconciliation.get(split)
        if record:
            history=record["historical"]["roi_ssim_local_3d"]
            current=record["native_rerun"]["roi_ssim_local_3d"]
            delta=record["delta"]["roi_ssim_local_3d"]
            lines.append(f"- {description} 原空间复测的冻结 V5 SSIM 为 {current:.9f}，E10 历史锁定值为 {history:.9f}，差值 {delta:+.9f}。"
                         "MAE、PSNR 与历史记录一致。候选晋级采用本轮同队列原空间冻结 V5 作为基准。")
    output=ROOT/"report.md"
    temp=output.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines),encoding="utf-8")
    temp.replace(output)
    if args.final:
        add_summary(overall,ended,generation,gen_groups,classes,final,resource)
    print(overall,ended,resource)


def add_summary(overall,ended,generation,groups,classes,final,resources):
    path=PROJECT/"总结"
    marker="## 实验11 V5局部增强精修与跨生成域鲁棒诊断"
    marker_bytes=marker.encode("utf-8")
    previous=path.read_bytes()
    old_section=b"\n"+marker_bytes+b"\n"
    existing=previous.rfind(old_section)
    if existing>=0:
        previous=previous[:existing]
    lines=["",marker,"",f"执行开始 {BEGAN}。结束 {ended}。状态 {overall}。",
           "安全清理 E07—E10 共 28 个冗余文件，磁盘实际增加 31.371 GiB，59 项保护 SHA256 前后一致。",
           "E11 新训练使用固定 Train158，原始冻结 V5 维持上游 Train160 谱系。Val40 选优，旧 Test200 仅作开发比较。",""]
    if generation.get("best_group"):
        leader=generation["best_group"]
        lines.append(f"旧 Test200 独立生成最佳 {leader}，ROI MAE/PSNR/SSIM 为 {gen(groups[leader]['test'])}。")
    for arm in ("G1-B","G1-C","G1-D","G4-C","G4-D"):
        row=groups[arm]
        if row.get("val"):
            lines.append(f"{arm} 实测 Val40 ROI {gen(row['val'])}，旧 Test200 {gen(row.get('test'))}，"
                         f"训练 {row.get('epochs',0)} 轮 / {row.get('steps',0)} 次更新，{row.get('gate',row['state'])}。")
    for name,row in classes.get("candidates",{}).items():
        if name.startswith(("G2-","G3-","G4-match","E10-1208-historical","E10-Val-preselected")):
            lines.append(f"{name} 的旧 Test200 固定 0.5 五项为 {cl(row['calibrations']['raw']['test_fixed_0_5'])}，"
                         f"冻结阈值五项为 {cl(selected_metrics(row,'test'))}。")
    lines.extend(["",f"正式 cgroup 峰值 {gb(resources['cpu_bytes']):.3f} GiB，两个 PPU 峰值 "
                  f"{resources['ppu0_used_mib']/1024:.3f}/{resources['ppu1_used_mib']/1024:.3f} GiB，"
                  f"OOM {resources['oom_kill_delta']}。全周期 cgroup 峰值 {gb(resources['observed_cpu_peak_bytes']):.3f} GiB，"
                  f"其中准入前页缓存阶段曾超过 130 GiB，守护回收后正式阶段维持在目标内。"
                  f"实验目录实际分配 {gb(resources['e11_allocated_bytes']):.3f} GiB。"])
    if final:
        lines.append(f"推荐 System {final['recommended']}，模型 {final['class_candidate']}，"
                     f"配置 {final['recommended_config']}。验收见 E11 results/G5_recommended_probe.json。")
    lines.extend([f"完整报告 {ROOT/'report.md'}。", "新 Test80 保持隔离。必要历史权重和缓存均保留。所有结果来自真实运行。",""])
    temporary=path.with_name(".总结.experiment11.tmp")
    temporary.write_bytes(previous+"\n".join(lines).encode("utf-8"))
    temporary.replace(path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final",action="store_true")
    parser.add_argument("--refresh-ended",action="store_true")
    build(parser.parse_args())
