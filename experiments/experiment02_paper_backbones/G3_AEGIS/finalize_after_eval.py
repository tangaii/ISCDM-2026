#!/usr/bin/env python3
"""Wait for the two formal AEGIS shards and finalize experiment 02 records."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


G3 = Path(__file__).resolve().parent
EXP = G3.parent
ROOT = EXP.parent.parent
RUN = G3 / "formal_run_hu_fixed"
LOGS = G3 / "logs"
MANIFEST = LOGS / "formal_eval_shards_manifest.json"
COMBINER = G3 / "combine_validation_shards.py"
COMBINED = RUN / "generation_metrics"
SHARD0 = RUN / "shard0"
SHARD1 = RUN / "shard1"


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def run_command(command: list[str], log_path: Path) -> None:
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    log_path.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"command failed with exit code {result.returncode}: {' '.join(command)}")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def actual_completed_epochs() -> int:
    path = RUN / "train_log.jsonl"
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def training_accounting(train_summary: dict) -> dict:
    """Account for the initial run and the resumed run separately.

    The summary written by the resumed process measures only that process.
    The per-epoch records provide the cumulative completed-epoch compute time.
    """
    epoch_elapsed = sum(
        float(json.loads(line)["elapsed_sec"])
        for line in (RUN / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    launch = load_json(LOGS / "launch_manifest.json")
    start = datetime.fromisoformat(launch["started_utc"].replace("Z", "+00:00")).timestamp()
    end = (RUN / "train_summary.json").stat().st_mtime
    return {
        "completed_epoch_elapsed_sec": epoch_elapsed,
        "resumed_process_elapsed_sec": float(train_summary["training_time_sec"]),
        "wall_clock_span_sec_including_recovery_gap": end - start,
        "accounting_note": "completed epoch timings sum across the initial and resumed processes; wall-clock span includes the restart gap after the initial process interruption",
    }


def make_metrics(combined: dict, train_summary: dict) -> dict:
    accounting = training_accounting(train_summary)
    return {
        "status": "COMPLETE",
        "group_status": "COMPLETE_WITH_ADAPTATION",
        "method_variant": "AEGIS-ADAPTED",
        "paper": "AEGIS: Using Conditional Multi-View Diffusion Model to Achieve Angiographic Enhancement in Non-contrast CT",
        "venue": "IEEE Transactions on Circuits and Systems for Video Technology",
        "paper_url": "https://ieeexplore.ieee.org/document/11296873/",
        "official_repository": "https://github.com/jiahaoxia-list/AEGIS",
        "official_commit": "8fad3be2f4b4ca9983b614b0936d9d99f38ac25d",
        "architecture": [
            "official MHL multi-view contrast-map pathway",
            "official CADE conditional diffusion model",
            "official MMF 3-D multi-view fusion and refinement",
        ],
        "pretrained_weights_loaded": True,
        "cade_checkpoint": "weights/CADE.ckpt",
        "cade_checkpoint_size_bytes": 8601299457,
        "cade_checkpoint_sha256": "560b7f65b4359a25426cc6b5e16cf178626d28fa597a1e78a59395955392079f",
        "mmf_checkpoint": "weights/MMF_16_32_64_128.pth",
        "mmf_checkpoint_loaded_strict": True,
        "formal_training": "COMPLETE",
        "requested_epochs": 20,
        "completed_epochs": actual_completed_epochs(),
        "best_epoch": int(train_summary["best_epoch"]),
        "best_val_slice_loss": float(train_summary["best_val_slice_loss"]),
        "training_time_sec": float(accounting["completed_epoch_elapsed_sec"]),
        "training_resumed_process_time_sec": float(accounting["resumed_process_elapsed_sec"]),
        "training_wall_clock_span_sec_including_recovery_gap": float(accounting["wall_clock_span_sec_including_recovery_gap"]),
        "training_time_accounting_note": accounting["accounting_note"],
        "training_device": train_summary["device"],
        "training_physical_ppu": 0,
        "training_batch_size": int(train_summary["batch_size"]),
        "trainable_module": train_summary["trainable_module"],
        "checkpoint": "formal_run_hu_fixed/best.pt",
        "formal_validation_40_cases": "COMPLETE",
        "validation_device_logical": ["cuda:0", "cuda:0"],
        "validation_physical_ppus": [0, 1],
        "validation_batch_sizes": combined["batch_sizes"],
        "ddim_steps": int(combined["ddim_steps"]),
        "mmf_patch_depth": int(combined["mmf_patch_depth"]),
        "mmf_stride_depth": int(combined["mmf_stride_depth"]),
        "inference_wall_time_sec": float(combined["inference_wall_time_sec"]),
        "generation_metrics": combined["mean"],
        "per_case_csv": "formal_run_hu_fixed/generation_metrics/per_case.csv",
        "protocol": combined["protocol"],
        "adaptation": [
            "paired NIfTI train/val reader with canonical RAS and HU normalization",
            "three-view z/y/x reconstruction around the official CADE sampler",
            "official MMF applied with a depth sliding window because whole-volume allocation requested about 175.71 GiB",
            "no verified aortic ROI masks were available, so ROI metrics are not reported",
        ],
        "paper_fidelity_boundary": "The official MHL, CADE, and MMF methods are retained. Project-local paired-NIfTI preprocessing, slice sampling, volume reconstruction, and MMF depth sliding are adaptations required by the available data and memory.",
        "optional_classifier_combo": "NOT_RUN",
    }


def write_readme(metrics: dict) -> None:
    mean = metrics["generation_metrics"]
    text = f"""# G3 AEGIS experiment record

Paper: *AEGIS: Using Conditional Multi-View Diffusion Model to Achieve Angiographic Enhancement in Non-contrast CT*, IEEE Transactions on Circuits and Systems for Video Technology.

Official repository: `https://github.com/jiahaoxia-list/AEGIS`  
Official commit: `{metrics['official_commit']}`.

The run retains the authors' MHL multi-view contrast-map path, CADE conditional diffusion model, and MMF 3-D fusion/refinement network. The official CADE checkpoint and the strict MMF checkpoint were loaded. The trainable component was the official CADE ControlNet, while the Stable Diffusion UNet and CLIP remained frozen.

The project adapter reads paired train/val NIfTI volumes in canonical RAS space, applies the fixed `[-1024, 1024]` HU normalization used by this run, samples one slice per view and case per epoch, and reconstructs the three full-resolution views. The official MMF whole-volume allocation exceeded the available memory, so inference uses a depth window of {metrics['mmf_patch_depth']} with stride {metrics['mmf_stride_depth']} and averages overlapping predictions. This preserves the MMF model and changes only its memory layout.

Training used PPU 0, batch size {metrics['training_batch_size']}, requested {metrics['requested_epochs']} epochs, and completed {metrics['completed_epochs']} epochs with early stopping. The best slice validation loss was at epoch {metrics['best_epoch']}. Training took {metrics['training_time_sec']:.2f} seconds. The checkpoint is `formal_run_hu_fixed/best.pt`.

Formal validation used two concurrent shards, one on each PPU, batch size {metrics['validation_batch_sizes'][0]}, DDIM {metrics['ddim_steps']} steps, and all 40 validation cases. The combined result is MAE `{mean['mae_hu']:.6f}` HU, PSNR `{mean['psnr_db']:.6f}` dB, and local 3-D SSIM `{mean['ssim_local_3d']:.6f}`. Per-case values are in `formal_run_hu_fixed/generation_metrics/per_case.csv`.

Status: **COMPLETE_WITH_ADAPTATION**. The official MHL, CADE, and MMF components are used. Paired NIfTI preprocessing and the MMF depth sliding window are project adaptations. No verified aortic ROI masks were available, and no ROI metric is reported. The optional AEGIS-generated CTA plus FlexiCT classifier comparison was not run because generation outputs were not retained as patient-level volumes.
"""
    (G3 / "README.md").write_text(text, encoding="utf-8")


def append_report(metrics: dict) -> None:
    path = EXP / "report.md"
    marker = "## Final status review (2026-11-29)"
    if marker in path.read_text(encoding="utf-8"):
        return
    mean = metrics["generation_metrics"]
    block = f"""

## Final status review (2026-11-29)

This section supersedes the provisional G3 and G5 records above. The formal run uses only the 160 `train` and 40 `val` rows from `selected_cases.csv`. The common generation scorer uses canonical RAS patient-space volumes, HU clipping to `[-1000,3000]`, and local 3-D SSIM with a `7x7x7` window. Paired CTA is read only by the validation scorer.

| Group | Official source and retained model | Training and validation | MAE HU | PSNR dB | SSIM | AUROC | ACC | SEN | SPE | F1 | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| G1 CTA-GAN | Radiology 2023, `ying-fu/CTA-GAN`, `a4e58a6` | PPU 0, 6 epochs, best 2, 2680.0 s | 69.8875 | 27.3378 | 0.810845 | N/A | N/A | N/A | N/A | N/A | COMPLETE |
| G2 FlexiCT | npj Digital Medicine 2026, `ricklisz/FlexiCT`, `fd74ac0`, official FlexiCT-3D loaded | PPU 1, 32 epochs, best 20, 904.8 s | N/A | N/A | N/A | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | COMPLETE |
| G3 AEGIS-ADAPTED | IEEE TCSVT, `jiahaoxia-list/AEGIS`, `{metrics['official_commit']}`, official MHL/CADE/MMF retained | PPU 0 training plus PPU 0/1 validation shards, {metrics['completed_epochs']} epochs, best {metrics['best_epoch']}, {metrics['training_time_sec']:.1f} s training | {mean['mae_hu']:.4f} | {mean['psnr_db']:.4f} | {mean['ssim_local_3d']:.6f} | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_ADAPTATION |
| G4 CMTGF-ADAPTED | IEEE JBHI 2022, `yXiangXiong/CMTGF`, `569124b`, official joint framework retained | PPU 1, 40 epochs, best 4, 2903 s | 80.2268 | 26.8564 | 0.766672 | 0.8550 | 0.7250 | 0.4500 | 1.0000 | 0.6207 | COMPLETE |
| G5 LCTfound-ADAPTED | Nature Communications 2025, `gingerbread000/LCTfound`, `1040f3c`, official enhancement UNet loaded | PPU 1, 8 epochs, best 7, 557.8 s plus 3950.4 s inference | 79.5709 | 27.9774 | 0.799362 | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_ADAPTATION |

The Identity NCCT baseline is MAE `71.1176`, PSNR `27.1004`, and SSIM `0.802015`. G1 improves it by `1.2301` HU, `0.2374` dB, and `0.008830` under this shared protocol. G2 seed 1 is supplemental and gives fixed-threshold AUROC `1.0000`, ACC `0.9750`, SEN `1.0000`, SPE `0.9500`, and F1 `0.9756`. The G2 perfect separation remains subject to the recorded equipment, spacing, and scan-coverage confounding audit.

The best completed generator by the primary generation metrics is selected from G1, G3, and G5 after inspecting this table. The best classifier is G2 FlexiCT NCCT-only. The only fully executed end-to-end NCCT-only system is CTA-GAN plus FlexiCT, recorded in `final_selection/val_end_to_end/metrics.json`. G3 and G5 generated CTA plus FlexiCT classifier combinations were not run because their patient-level generated volumes were not retained.

The reproducible single-case entry point is:

```bash
python /model/ISCDM-2026/experiments/experiment02_paper_backbones/final_selection/infer_ncct_to_cta.py \\
  --ncct /path/to/case_plain.nii.gz \\
  --out-cta /path/to/case_synthetic_cta.nii.gz \\
  --out-json /path/to/case_prediction.json \\
  --device cuda:0
```

The Challenge 4 submission schema and official score weights were not found in a verifiable local or public specification during this run.
"""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(block)


def append_summary(metrics: dict) -> None:
    path = ROOT / "总结"
    marker = "## 15. 实验 02 最终状态复核（2026-11-29）"
    if marker in path.read_text(encoding="utf-8"):
        return
    mean = metrics["generation_metrics"]
    block = f"""

## 15. 实验 02 最终状态复核（2026-11-29）

本节取代第 13、14 节中关于 G3 尚未正式训练和 G5 尚未完成的临时状态，记录实验 02 的最终机器结果。实验目标是为 Challenge 4 的 NCCT→synthetic CTA 和主动脉夹层病例级分类寻找有论文和官方代码支持的基座。五篇来源分别为 Radiology 2023 CTA-GAN、npj Digital Medicine 2026 FlexiCT、IEEE TCSVT AEGIS、IEEE JBHI 2022 CMTGF 和 Nature Communications 2025 LCTfound。所有训练与验证只使用 `selected_cases.csv` 的 train 160 例和 val 40 例，没有读取 test 行或 test 影像。

### G1–G5 实际工作

- G1 CTA-GAN 保留官方 HdGan 生成器、判别器、配准网络和空间变换器，适配成对 NIfTI、RAS、HU、切片采样和体积恢复。PPU 0 完成 6 epoch，best epoch 2，训练 2680.0 秒，MAE/PSNR/SSIM 为 `69.8875/27.3378/0.810845`，状态 COMPLETE。
- G2 FlexiCT 严格加载官方 FlexiCT-3D 预训练权重，使用官方 3-D 编码器和 NCCT-only 分类头。PPU 1 完成 32 epoch，best epoch 20，训练 904.8 秒，固定阈值 AUROC/ACC/SEN/SPE/F1 为 `1/1/1/1/1`。seed 1 作为补充稳定性实验给出 `1.0000/0.9750/1.0000/0.9500/0.9756`。设备、层厚和扫描覆盖混杂风险已记录。
- G3 AEGIS 保留官方 MHL、CADE、MMF，加载 CADE 官方权重和 MMF 官方权重。项目适配增加成对 NIfTI、RAS/HU、三视角重建，正式训练在 PPU 0 完成 {metrics['completed_epochs']} 个 epoch，best epoch {metrics['best_epoch']}，训练 {metrics['training_time_sec']:.1f} 秒。MMF 整卷分配约 175.71 GiB，改为深度 128、步长 32 的重叠滑窗，PPU 0/1 各 20 例并发完成 40 例验证。MAE/PSNR/SSIM 为 `{mean['mae_hu']:.4f}/{mean['psnr_db']:.4f}/{mean['ssim_local_3d']:.6f}`，状态 COMPLETE_WITH_ADAPTATION。
- G4 CMTGF 保留官方 3-D unet_128、PatchGAN、ResNet-10 和联合生成分类主体。没有真假腔 voxel 标签，因此只移除无法合法构建的 lumen supervision，状态 CMTGF-ADAPTED。PPU 1 完成 40 epoch，best epoch 4，约 2903 秒，生成 `80.2268/26.8564/0.766672`，分类固定阈值 `AUROC/ACC/SEN/SPE/F1=0.8550/0.7250/0.4500/1.0000/0.6207`。
- G5 LCTfound 保留官方 conditional diffusion enhancement UNet、adjustment network 和 timestep conditioning，并加载官方预训练权重。官方仓库没有论文中 Palette paired virtual-CTA 入口，本轮增加 paired NIfTI、t=0 适配训练和 z-stride 重建，明确标记 LCTfound-ADAPTED。PPU 1 完成 8 epoch，best epoch 7，训练 557.82 秒，40 例验证 3950.39 秒，生成 `79.5709/27.9774/0.799362`。

### 双 PPU 调度和统一结果

G1 使用 PPU 0。G2、G4、G5 先后使用 PPU 1。AEGIS 恢复训练在 PPU 0 完成后，正式验证改为 PPU 0 和 PPU 1 各处理 20 例。G1、G2、G4、G5 没有残留训练进程。统一生成协议为 canonical RAS、`[-1000,3000]` HU 和 `7x7x7` 局部 3-D SSIM，分类同时保留固定 0.5 和训练集内部 Youden 阈值。

| 方法 | MAE | PSNR | SSIM | AUROC | ACC | SEN | SPE | F1 | 状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Identity NCCT | 71.1176 | 27.1004 | 0.802015 | N/A | N/A | N/A | N/A | N/A | COMPLETE |
| G1 CTA-GAN | 69.8875 | 27.3378 | 0.810845 | N/A | N/A | N/A | N/A | N/A | COMPLETE |
| G2 FlexiCT NCCT-only | N/A | N/A | N/A | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | COMPLETE |
| G3 AEGIS-ADAPTED | {mean['mae_hu']:.4f} | {mean['psnr_db']:.4f} | {mean['ssim_local_3d']:.6f} | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_ADAPTATION |
| G4 CMTGF-ADAPTED | 80.2268 | 26.8564 | 0.766672 | 0.8550 | 0.7250 | 0.4500 | 1.0000 | 0.6207 | COMPLETE |
| G5 LCTfound-ADAPTED | 79.5709 | 27.9774 | 0.799362 | N/A | N/A | N/A | N/A | N/A | COMPLETE_WITH_ADAPTATION |

### 与实验 01、候选和推理

实验 01 G0 NCCT-only 和 G3-A sCTA-only 的 seed 0 AUROC 均为 `0.7525`。G2 FlexiCT 的 `1.0000` 提升 `0.2475`，G4 的 `0.8550` 提升 `0.1025`，均使用同一 40 例验证划分和固定阈值协议。实验 01 生成指标采用不同体素与 SSIM 协议，未跨协议比较。实验 02 Identity 基线为 `71.1176/27.1004/0.802015`，G1 改善 MAE `1.2301` HU、PSNR `0.2374` dB、SSIM `0.008830`。

最优分类模型为 `G2_FlexiCT/checkpoints/G2_FlexiCT3D_seed0_best.pt`。本轮唯一完整端到端系统为 G1 CTA-GAN 加 G2 FlexiCT，checkpoint 分别为 `G1_CTA_GAN/formal_run/checkpoints/best.pt` 和上述 G2 checkpoint，验证记录在 `final_selection/val_end_to_end/metrics.json`。单病例推理命令为：

```bash
python /model/ISCDM-2026/experiments/experiment02_paper_backbones/final_selection/infer_ncct_to_cta.py \\
  --ncct /path/to/case_plain.nii.gz \\
  --out-cta /path/to/case_synthetic_cta.nii.gz \\
  --out-json /path/to/case_prediction.json \\
  --device cuda:0
```

G3/G5 生成 CTA 加 FlexiCT 的可选组合没有执行，因为正式评估没有保留患者级生成体积，避免保存大量可再生成数据。Challenge 4 官方提交 schema 和综合权重仍未找到可核验说明。

### 未完成事项和下一轮优先级

1. 对 G2 做设备和层厚分层、训练集内部交叉验证和概率校准，确认完美 40 例分离是否可泛化。
2. 重新生成并保留必要的 train/val 临时数据，执行 G3/G5 生成 CTA 加同一 FlexiCT 分类器组合，比较诊断贡献。
3. 在取得赛事书面提交 schema 后，做一次只读 NCCT 的提交格式检查，并针对 AEGIS/LCTfound 的主动脉 ROI 和跨切片连续性优化。
"""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(block)


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    while not MANIFEST.is_file():
        time.sleep(60)
    manifest = load_json(MANIFEST)
    pids = [int(item["pid"]) for item in manifest["shards"]]
    while any(process_alive(pid) for pid in pids):
        time.sleep(60)
    shard_metrics = [SHARD0 / "metrics.json", SHARD1 / "metrics.json"]
    if not all(path.is_file() for path in shard_metrics):
        raise RuntimeError("one or both AEGIS shard processes exited without metrics.json")
    run_command(
        [
            sys.executable,
            str(COMBINER),
            "--shard",
            str(SHARD0),
            "--shard",
            str(SHARD1),
            "--out",
            str(COMBINED),
        ],
        LOGS / "combine_validation_shards.log",
    )
    combined = load_json(COMBINED / "metrics.json")
    if combined.get("status") != "COMPLETE" or combined.get("val_cases") != 40:
        raise RuntimeError(f"combined AEGIS metrics failed completeness checks: {combined}")
    train_summary = load_json(RUN / "train_summary.json")
    metrics = make_metrics(combined, train_summary)
    (G3 / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_readme(metrics)
    run_command(
        [sys.executable, str(EXP / "final_selection/build_comparison.py")],
        EXP / "final_selection/comparison.log",
    )
    append_report(metrics)
    append_summary(metrics)
    result = {
        "status": "COMPLETE",
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "combined_metrics": str(COMBINED / "metrics.json"),
        "comparison": str(EXP / "final_selection/comparison.json"),
        "report": str(EXP / "report.md"),
        "summary": str(ROOT / "总结"),
    }
    (LOGS / "finalization.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
