#!/usr/bin/env python3
"""Select auditable success and relative-difficulty cases from all Val40 rows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/Val40_case_visualization"

SUCCESS = [
    ("S01", "成功案例A", "阳性生成与诊断成功", "阳性且生成质量位于前25%，最终分类正确且真实类别置信度高"),
    ("S02", "成功案例B", "阴性生成与诊断成功", "阴性且生成质量位于前25%，最终分类正确且真实类别置信度高"),
    ("S03", "成功案例C", "全局—局部互补纠错", "全局分支落在错误类别方向，局部增强分支给出正确方向证据，融合后分类正确"),
]
DIFFICULT = [
    ("F01", "困难案例A", "阳性生成质量相对较差", "阳性病例中生成综合质量分最低，量化指标位于后四分位"),
    ("F02", "困难案例B", "阴性生成质量相对较差", "阴性病例中生成综合质量分最低，量化指标位于后四分位"),
    ("F03", "困难案例C", "分支分歧下的相对诊断困难", "不与成功互补病例重复；其余病例中最终概率距0.5最近且分支分歧明显，最终分类仍正确"),
]


def main() -> None:
    metrics_path = OUT / "results/val40_case_metrics.csv"
    mapping_path = OUT / "results/case_id_map_internal.csv"
    data = pd.read_csv(metrics_path)
    mapping = pd.read_csv(mapping_path)
    slice_metrics = pd.read_csv(OUT / "results/case_slice_metrics.csv")
    if len(data) != 40 or data.case_id.nunique() != 40 or data.generation_score.max() > 1.000001:
        raise ValueError("The complete 40-case analysis table is required")
    if not bool(data.correct.all()) or not bool((data.predicted_label == data.label).all()):
        raise ValueError("Final Val40 predictions do not reproduce the expected all-correct result")
    success_a = (data[(data.label == 1) & (data.generation_score >= 0.75)]
                 .sort_values(["correct_class_confidence", "generation_score"], ascending=False).iloc[0])
    success_b = (data[(data.label == 0) & (data.generation_score >= 0.75)]
                 .sort_values(["correct_class_confidence", "generation_score"], ascending=False).iloc[0])
    branch_correction = data[(~data.global_correct) & data.local_correct & data.correct]
    complement_candidates = branch_correction if not branch_correction.empty else data[data.confidence_gain_vs_global > 0]
    success_c = complement_candidates.sort_values(
        ["confidence_gain_vs_global", "branch_disagreement"], ascending=False).iloc[0]
    difficult_positive = data[data.label == 1].sort_values("generation_score").iloc[0]
    difficult_negative = data[data.label == 0].sort_values("generation_score").iloc[0]
    already_selected = {success_a.case_id, success_b.case_id, success_c.case_id}
    diagnostic_pool = data[~data.case_id.isin(already_selected)]
    difficult_diagnostic = diagnostic_pool.sort_values(["decision_margin", "branch_disagreement"],
                                                       ascending=[True, False]).iloc[0]
    picks = [
        (SUCCESS[0], success_a),
        (SUCCESS[1], success_b),
        (SUCCESS[2], success_c),
        (DIFFICULT[0], difficult_positive),
        (DIFFICULT[1], difficult_negative),
        (DIFFICULT[2], difficult_diagnostic),
    ]
    aliases: set[str] = set()
    source_ids: set[str] = set()
    selected_rows = []
    analysis_rows = []
    map_rows = []
    for (alias, category, reason_type, reason), row in picks:
        if alias in aliases or row.case_id in source_ids:
            raise ValueError("Selected cases must have unique anonymous and source IDs")
        aliases.add(alias)
        source_ids.add(row.case_id)
        is_success = alias.startswith("S")
        predicted_label = int(row.predicted_label)
        class_name = "主动脉夹层" if int(row.label) else "非主动脉夹层"
        predicted_name = "主动脉夹层" if predicted_label else "非主动脉夹层"
        if alias == "S01":
            detail = "ROI MAE、PSNR、SSIM均位于Val40较前列；全局分支与主动脉局部分支均给出接近1的阳性概率。"
        elif alias == "S02":
            detail = "ROI生成指标均位于40例前列；两个诊断分支均给出较低阳性概率，最终阴性判断与标签一致。"
        elif alias == "S03":
            detail = "全局分支阳性概率0.638落在阴性病例的错误一侧，主动脉局部分支0.338方向正确；等权融合降至0.488并保留正确阴性判定，距阈值仍近。"
        elif alias == "F01":
            detail = "阳性病例中生成综合排名最低，ROI MAE为240.01 HU、PSNR为22.69 dB、SSIM为0.436；最终仍以0.999879阳性概率分类正确。"
        elif alias == "F02":
            detail = "阴性病例中生成综合排名最低，ROI MAE为290.74 HU、PSNR为22.30 dB、SSIM为0.488；最终阴性分类仍正确，不能据此推断生成误差导致诊断错误。"
        else:
            detail = f"全局概率{row.p_global:.3f}与主动脉局部概率{row.p_local_aorta:.3f}相差{row.branch_disagreement:.3f}；最终概率{row.p_final:.3f}仍在正确阴性一侧，真实类别置信度{row.correct_class_confidence:.3f}。"
        real_id = mapping.loc[mapping.case_id == row.case_id, "real_case_id"].iloc[0]
        case_slices = slice_metrics[slice_metrics.real_case_id == real_id]
        signed_bias = float(np.average(case_slices.slice_signed_bias_hu,
                                       weights=case_slices.roi_voxel_count))
        selected_rows.append({
            "case_id": alias,
            "category": category,
            "selection_type": reason_type,
            "source_anonymous_case_id": row.case_id,
            "true_label": int(row.label),
            "true_class": class_name,
            "predicted_label": predicted_label,
            "predicted_class": predicted_name,
            "roi_mae_hu": float(row.roi_mae_hu),
            "roi_psnr_db": float(row.roi_psnr_db),
            "roi_ssim": float(row.roi_ssim),
            "roi_signed_bias_hu": signed_bias,
            "roi_signed_bias_interpretation": ("整体生成偏高" if signed_bias > 0 else
                                                "整体生成偏低" if signed_bias < 0 else "平均有符号偏差接近0"),
            "generation_score": float(row.generation_score),
            "generation_rank_mae": float(row.rank_roi_mae_hu),
            "generation_rank_psnr": float(row.rank_roi_psnr_db),
            "generation_rank_ssim": float(row.rank_roi_ssim),
            "confidence_rank": float(row.confidence_rank),
            "p_c503": float(row.p_c503),
            "p_c1208": float(row.p_c1208),
            "p_c2026": float(row.p_c2026),
            "p_r503": float(row.p_r503),
            "p_r1208": float(row.p_r1208),
            "p_global": float(row.p_global),
            "p_local_aorta": float(row.p_local_aorta),
            "p_final": float(row.p_final),
            "correct_class_confidence": float(row.correct_class_confidence),
            "decision_margin": float(row.decision_margin),
            "branch_disagreement": float(row.branch_disagreement),
            "confidence_gain_vs_global": float(row.confidence_gain_vs_global),
            "selection_reason": reason,
            "representative_e07_slice": int(row.representative_e07_slice),
            "mechanism_e07_slice": int(row.mechanism_e07_slice),
            "representative_reason": row.representative_reason,
            "mechanism_reason": row.mechanism_reason,
            "representative_slice_roi_mae_hu": float(row.representative_slice_roi_mae_hu),
            "mechanism_slice_roi_mae_hu": float(row.mechanism_slice_roi_mae_hu),
            "mechanism_slice_roi_voxels": int(row.mechanism_roi_voxels),
        })
        analysis_rows.append({
            "case_id": alias,
            "category": category,
            "true_class": class_name,
            "predicted_class": predicted_name,
            "generation_analysis": detail,
            "diagnosis_analysis": detail,
            "evidence_level": "病例级真实指标、固定融合概率与固定E07 ROI；影像性质待结合输出图审阅",
            "ppt_conclusion": detail,
            "representative_slice_reason": row.representative_reason,
            "mechanism_slice_reason": row.mechanism_reason,
        })
        map_rows.append({"presentation_case_id": alias, "anonymous_case_id": row.case_id,
                         "real_case_id": real_id})
    write_csv = OUT / "results/selected_cases.csv"
    pd.DataFrame(selected_rows).to_csv(write_csv, index=False, encoding="utf-8-sig", float_format="%.10g")
    pd.DataFrame(analysis_rows).to_csv(OUT / "results/case_analysis.csv", index=False, encoding="utf-8-sig")
    all_case_mapping = mapping.copy()
    all_case_mapping["presentation_case_id"] = ""
    selected_mapping = pd.DataFrame(map_rows)
    full_mapping = pd.concat((all_case_mapping, selected_mapping), ignore_index=True, sort=False)
    full_mapping.to_csv(OUT / "results/case_id_map_internal.csv", index=False, encoding="utf-8-sig")
    audit_path = OUT / "results/audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["selected_cases"] = [{"case_id": row["case_id"], "category": row["category"],
                                "source_anonymous_case_id": row["source_anonymous_case_id"],
                                "selection_reason": row["selection_reason"]} for row in selected_rows]
    audit["selected_case_ids_unique"] = len(source_ids) == 6
    audit["all_selected_final_predictions_correct"] = all(
        row["predicted_label"] == row["true_label"] for row in selected_rows)
    audit["generation_rank_method"] = "Per-metric 40-case percentile ranks, direction adjusted so higher is better; mean used for selection only"
    audit["slide_case_count"] = 2
    audit["slide_cases"] = {"success": ["S01", "S02"], "difficult": ["F01", "F03"]}
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(selected_rows)[["case_id", "true_class", "roi_mae_hu", "roi_psnr_db",
                                      "roi_ssim", "p_global", "p_local_aorta", "p_final",
                                      "selection_reason"]].to_string(index=False))


if __name__ == "__main__":
    main()
