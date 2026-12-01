"""Screen every NIfTI and pair without consulting external labels or scoring predictions."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / "runs/G0_audit"
SPLITS = {"train": 160, "val": 40, "test": 200}
SUFFIXES = {"plain": "_plain_0000.nii.gz", "enhance": "_enhance.nii.gz"}
BINS = ("<0.8", "0.8–<1.5", "1.5–<2.5", ">=2.5")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_audit_metadata():
    fields = ("id", "split", "patient_group", "equipment", "hospital", "spacing_z_nifti", "scan_coverage_mm", "aorta_z_span_mm")
    with (ROOT / "selected_cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [{key: row[key].strip() for key in fields} for row in csv.DictReader(stream)]
    return rows


def spreadsheet_identity(csv_ids):
    path = ROOT / "主动脉配准数据400例_标签.xlsx"
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    tag = "{" + ns["x"] + "}"
    result = {}
    with ZipFile(path) as workbook:
        strings = []
        if "xl/sharedStrings.xml" in workbook.namelist():
            root = ET.fromstring(workbook.read("xl/sharedStrings.xml"))
            strings = ["".join(node.text or "" for node in element.iter(tag + "t")) for element in root]
        for sheet in sorted(name for name in workbook.namelist() if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")):
            cols = collections.defaultdict(list)
            columns = set()
            tree = ET.fromstring(workbook.read(sheet))
            for row in tree.findall(".//x:row", ns):
                for cell in row.findall("x:c", ns):
                    addr = cell.get("r")
                    prefix = addr.rstrip("0123456789")
                    if row.get("r") == "1" or prefix in columns:
                        if cell.get("t") == "inlineStr":
                            value = "".join(node.text or "" for node in cell.iter(tag + "t"))
                        else:
                            value = cell.findtext("x:v", "", ns)
                            if value and cell.get("t") == "s":
                                value = strings[int(value)]
                        if row.get("r") == "1":
                            if value.strip().lower() in {"id", "case_id", "病例id", "病例编号", "病例号", "样本id", "编号"}:
                                columns.add(prefix)
                        elif value:
                            cols[prefix].append(value.strip())
            result[sheet] = {
                column: {"rows": len(values), "unique": len(set(values)), "matches_csv_id": len(set(values) & csv_ids)}
                for column, values in cols.items()
            }
    return {"sha256": digest(path), "id_columns": result}


def discover():
    accepted, unrecognized = {}, []
    for split, modality in itertools.product(SPLITS, SUFFIXES):
        directory = ROOT / "训练验证" / split / modality
        suffix = SUFFIXES[modality]
        files = {}
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.name.endswith(suffix) and path.name != suffix:
                files[path.name.removesuffix(suffix)] = path
            elif path.is_file() and path.name.endswith((".nii", ".nii.gz")):
                unrecognized.append(str(path.relative_to(ROOT)))
        accepted[(split, modality)] = files
    return accepted, unrecognized


def rounded_stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return None
    p05, p50, p95 = np.percentile(values, (5, 50, 95))
    return dict(n=len(values), min=float(values.min()), p05=float(p05), median=float(p50),
                p95=float(p95), max=float(values.max()), mean=float(values.mean()), sd=float(values.std()))


def local_axes(image):
    transform = nib.orientations.io_orientation(image.affine)
    order = np.argsort(transform[:, 0])
    spacing = np.asarray(image.header.get_zooms()[:3])[order]
    size = np.asarray(image.shape)[order]
    out_transform = nib.orientations.ornt_transform(transform, nib.orientations.axcodes2ornt(("R", "A", "S")))
    affine = image.affine @ nib.orientations.inv_ornt_aff(out_transform, image.shape)
    return size, spacing, affine


def inspect(path):
    entry = {"path": str(path.relative_to(ROOT)), "size_bytes": path.stat().st_size}
    try:
        image = nib.load(path)
        if len(image.shape) != 3 or min(image.shape) < 7:
            raise ValueError(f"unsupported shape {image.shape}")
        if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8:
            raise ValueError("invalid affine")
        header_spacing = np.asarray(image.header.get_zooms()[:3])
        if not np.isfinite(header_spacing).all() or (header_spacing <= 0).any():
            raise ValueError("invalid voxel spacing")
        size, spacing, canonical = local_axes(image)
        dtype = image.get_data_dtype()
        raw = np.asarray(image.dataobj.get_unscaled())
        if raw.shape != image.shape:
            raise ValueError("payload shape differs from header")
        slope, intercept = float(image.dataobj.slope), float(image.dataobj.inter)
        if not math.isfinite(slope) or not math.isfinite(intercept):
            raise ValueError("invalid NIfTI proxy scaling")
        if np.issubdtype(dtype, np.integer):
            nonfinite = 0
            raw_min = float(raw.min())
            raw_max = float(raw.max())
            mean = float(raw.mean(dtype=np.float64))
        else:
            finite = np.isfinite(raw)
            nonfinite = int(raw.size - np.count_nonzero(finite))
            if nonfinite == raw.size:
                raise ValueError("volume contains no finite voxels")
            values = raw[finite] if nonfinite else raw
            raw_min, raw_max = float(values.min()), float(values.max())
            mean = float(values.mean(dtype=np.float64))
        sample = raw[::11, ::11, ::17].astype(np.float64) * slope + intercept
        sample = sample[np.isfinite(sample)]
        quantiles = np.percentile(sample, [1, 5, 50, 95, 99]).tolist() if sample.size else None
        del raw
        col_norms = nib.affines.voxel_sizes(image.affine)
        canonical_norms = nib.affines.voxel_sizes(canonical)
        direction = image.affine[:3, :3] / col_norms[None, :]
        hu_min, hu_max = sorted([raw_min * slope + intercept, raw_max * slope + intercept])
        with nib.openers.ImageOpener(str(path)) as stream:
            header = image.header_class.from_fileobj(stream, check=False)
        stored_slope, stored_intercept = header.get_slope_inter()
        entry.update(
            ok=not nonfinite and hu_min < hu_max,
            shape=list(image.shape), canonical_shape=size.tolist(),
            spacing_mm=header_spacing.tolist(), canonical_spacing_mm=spacing.tolist(),
            affine_spacing_mm=col_norms.tolist(), affine=image.affine.tolist(),
            orientation=list(nib.aff2axcodes(image.affine)), direction=direction.tolist(),
            qform_code=int(image.header["qform_code"]), sform_code=int(image.header["sform_code"]),
            scl_slope=slope, scl_inter=intercept, header_effective_slope=stored_slope,
            header_effective_inter=stored_intercept, dtype=str(dtype),
            si_coverage_mm=float(np.abs(canonical[2, :3]) @ size),
            canonical_fov_mm=(canonical_norms * size).tolist(), voxels=int(np.prod(size)),
            hu_min=hu_min, hu_max=hu_max, hu_mean=mean * slope + intercept,
            hu_sample_percentiles=quantiles, nonfinite_voxels=nonfinite, sha256=digest(path),
            header_affine_spacing_disagreement=not np.allclose(header_spacing, col_norms, atol=1e-4, rtol=1e-4),
        )
        if nonfinite or hu_min == hu_max:
            entry["error"] = "non-finite voxels" if nonfinite else "constant HU volume"
    except Exception as exc:
        entry.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    return entry


def thickness_bin(z):
    return BINS[0] if z < 0.8 else BINS[1] if z < 1.5 else BINS[2] if z < 2.5 else BINS[3]


def summarize(cases):
    result = {}
    for split in SPLITS:
        group = [item for item in cases if item["split"] == split]
        volumes = [item["plain"] for item in group if item.get("plain", {}).get("ok")]
        scans = {
            name: rounded_stats([scan[key] for scan in volumes])
            for name, key in (("coverage_mm", "si_coverage_mm"), ("voxel_count", "voxels"))
        }
        scans.update({
            key: [rounded_stats([scan[key][axis] for scan in volumes]) for axis in range(3)]
            for key in ("canonical_spacing_mm", "canonical_shape", "canonical_fov_mm")
        })
        scans["z_bins"] = dict(collections.Counter(thickness_bin(scan["canonical_spacing_mm"][2]) for scan in volumes))
        for modality in SUFFIXES:
            valid = [item[modality] for item in group if item.get(modality, {}).get("ok")]
            scans[modality + "_hu"] = {field: rounded_stats([v[field] for v in valid])
                                       for field in ("hu_min", "hu_mean", "hu_max")}
            scans[modality + "_sample_percentiles"] = [
                rounded_stats([v["hu_sample_percentiles"][i] for v in valid if v["hu_sample_percentiles"]])
                for i in range(5)
            ]
        result[split] = {
            "n": len(group),
            "valid_pairs": sum(item["eligible"] for item in group),
            "equipment": dict(collections.Counter(item["equipment"] or "(unknown)" for item in group)),
            "hospitals": dict(collections.Counter(item["hospital"] or "(unknown)" for item in group)),
            "metadata_aorta_span_over_336mm": sum(
                item["aorta_z_span_mm"].replace(".", "", 1).isdigit() and float(item["aorta_z_span_mm"]) > 336
                for item in group
            ),
            **scans,
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    started = time.monotonic()
    rows = read_audit_metadata()
    metadata_ids = {row["id"] for row in rows}
    workbook = spreadsheet_identity(metadata_ids)
    files, unrecognized = discover()
    id_counts = collections.Counter(row["id"] for row in rows)
    group_splits = collections.defaultdict(set)
    for row in rows:
        group_splits[row["patient_group"]].add(row["split"])
    group_overlap = {key for key, splits in group_splits.items() if len(splits) > 1}
    counts = {}
    for (split, modality), paths in files.items():
        expected = {row["id"] for row in rows if row["split"] == split}
        actual = set(paths)
        counts[f"{split}/{modality}"] = {"n": len(actual), "missing_ids": sorted(expected - actual), "extra_ids": sorted(actual - expected)}

    all_paths = [path for subset in files.values() for path in subset.values()]
    records = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(inspect, path): path for path in all_paths}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            records[futures[future]] = future.result()
            if index % 40 == 0 or index == len(futures):
                print(f"G0 decoded and hashed {index}/{len(futures)} NIfTI in {time.monotonic() - started:.1f}s", flush=True)
    by_digest = collections.defaultdict(list)
    for path, entry in records.items():
        if entry.get("sha256"):
            by_digest[entry["sha256"]].append(path)
    duplicate_paths = {path for paths in by_digest.values() if len(paths) > 1 for path in paths}
    cases = []
    for row in rows:
        split, case_id = row["split"], row["id"]
        entry = dict(row)
        failures = []
        if id_counts[case_id] != 1:
            failures.append("duplicate CSV ID")
        if not row["patient_group"] or row["patient_group"] in group_overlap:
            failures.append("missing or cross-split patient_group")
        for modality in SUFFIXES:
            path = files.get((split, modality), {}).get(case_id)
            if path is None:
                failures.append(f"missing {modality}")
            else:
                entry[modality] = records[path]
                if not records[path]["ok"]:
                    failures.append(f"{modality}: {records[path]['error']}")
                if path in duplicate_paths:
                    failures.append(f"exact duplicate compressed file: {modality}")
        if all(entry.get(modality, {}).get("ok") for modality in SUFFIXES):
            plain, enhance = entry["plain"], entry["enhance"]
            diff = float(np.max(np.abs(np.asarray(plain["affine"]) - enhance["affine"])))
            entry["paired_affine_max_abs"] = diff
            if plain["shape"] != enhance["shape"] or diff > 1e-4:
                failures.append("paired shape/affine mismatch")
            if not np.allclose(plain["spacing_mm"], enhance["spacing_mm"], rtol=0, atol=1e-4):
                failures.append("paired header spacing mismatch")
        entry.update(eligible=not failures, failures=failures)
        cases.append(entry)
    summary = summarize(cases)
    complete = (not any(row["failures"] for row in cases) and not unrecognized
                and all(not row["missing_ids"] and not row["extra_ids"] for row in counts.values())
                and {split: stats["n"] for split, stats in summary.items()} == SPLITS)
    report = {
        "status": "COMPLETE" if complete else "COMPLETE_WITH_LIMITATIONS",
        "elapsed_seconds": time.monotonic() - started,
        "csv_sha256": digest(ROOT / "selected_cases.csv"),
        "worksheet_identity": workbook, "files_discovered": len(records),
        "files_decoded": sum("canonical_shape" in record for record in records.values()),
        "filename_counts": counts, "unrecognized_filenames": unrecognized,
        "global_unique_ids": len(metadata_ids), "cross_split_patient_group_n": len(group_overlap),
        "exact_duplicate_file_groups": sum(len(paths) > 1 for paths in by_digest.values()),
        "summary": summary, "cases": cases,
        "audit_scope": "Independent file integrity and descriptive imaging statistics. No outcome labels, model prediction, or voxelwise enhancement quality score.",
    }
    save_json(OUT / "audit.json", report)
    lines = ["# G0 影像与域偏移审计", "", f"状态 **{report['status']}**。完整解码 {report['files_decoded']}/{len(records)} 个 NIfTI，唯一 ID {len(metadata_ids)} 个，跨划分 patient_group {len(group_overlap)} 个。逐文件影像头、强度统计、文件哈希和排除原因见 audit.json。", "",
             "| 划分 | CSV 病例 | 合格配对 | Z 间距均值 mm | Z 间距中位数 mm | Z≥2.5 mm | SI 覆盖中位数 mm |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for split, record in summary.items():
        z = record["canonical_spacing_mm"][2] or {"mean": float("nan"), "median": float("nan")}
        coverage = record["coverage_mm"] or {"median": float("nan")}
        lines.append(f"| {split} | {record['n']} | {record['valid_pairs']} | {z['mean']:.4f} | {z['median']:.4f} | {record['z_bins'].get('>=2.5', 0)} | {coverage['median']:.1f} |")
    lines.extend(["", "层间距取 canonical RAS 的 NIfTI 头。SI 覆盖由 affine 测算。设备和医院来自数据清单。", ""])
    for split, record in summary.items():
        equipment = "，".join(f"{key} {n}" for key, n in record["equipment"].items())
        hospitals = "，".join(f"{key} {n}" for key, n in record["hospitals"].items())
        lines.append(f"- {split} 设备 {equipment}。医院 {hospitals}。")
    lines.extend(["", "强度分布使用完整体积 HU 极值和均值，以及确定性网格抽样的 p01、p05、p50、p95、p99。各病例及三组汇总均保存在 audit.json。"])
    failures = [case for case in cases if case["failures"]]
    if failures:
        lines.extend(["", "## 暂停推理的病例", ""])
        lines.extend(f"- {case['split']}/{case['id']}。{'，'.join(case['failures'])}。" for case in failures)
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"G0 {report['status']} with {len(failures)} excluded cases after {report['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
