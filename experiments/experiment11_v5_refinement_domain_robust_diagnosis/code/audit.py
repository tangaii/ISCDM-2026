"""Bind historical classifier tensors to fixed cases, geometry and actual lineage."""
import argparse
from pathlib import Path
import re
import time

import nibabel as nib
import numpy as np

from runtime import (DHW, E07, E08, E09, E10, G0, GEN_ROOT, LINEAGES, VERSION, V5_HASHES, atomic_json,
                     audit_path, cache_path, cases, checked_weights, drop, identity, json_digest,
                     ncct_path, read_json, sha256, stop_signal, v5_output)
from views import physical_view

NCCT_PROTOCOL = "e08-native-1p5mm-center-hu-f32-v1"
V5_PROTOCOL = {"status": "COMPLETE", "recipe": "aorta-v5-residual-3d-2mm-v1",
               "precision": "bf16", "channels_last_3d": True, "compact_batch_size": 96,
               "native_reconstruction_batch_size": 24, "dtype": "int16"}
SAMPLE_IDS = {"CT201604050519", "CT201707310619", "CT201604030139", "CT0041", "656584"}


def source_geometry(path):
    raw = nib.load(str(path), mmap=True)
    orientation = nib.orientations.io_orientation(raw.affine)
    transform = nib.orientations.ornt_transform(orientation, nib.orientations.axcodes2ornt(("R", "A", "S")))
    shape = tuple(raw.shape[n] for n in np.argsort(transform[:, 0]))
    affine = raw.affine @ nib.orientations.inv_ornt_aff(transform, raw.shape)
    spacing = tuple(raw.header.get_zooms()[n] for n in np.argsort(transform[:, 0]))
    return raw, shape, affine, spacing


def actual_view(path):
    image = nib.as_closest_canonical(nib.load(str(path), mmap=True))
    data = np.asarray(image.dataobj, dtype=np.float32)
    result, bounds = physical_view(data, image.header.get_zooms()[:3])
    del data, image
    drop(path)
    return result, [list(part) for part in bounds]


def array_comparison(path, volume):
    candidate = np.load(path, mmap_mode="r", allow_pickle=False)
    diff = np.asarray(candidate - volume)
    result = {"bitwise_equal": bool(np.array_equal(candidate, volume)),
              "max_abs_hu": float(np.abs(diff).max()),
              "mean_abs_hu": float(np.abs(diff).mean(dtype=np.float64))}
    del candidate, diff
    drop(path)
    return result


def check_array(path, metadata, bounds):
    assert metadata["bounds_dhw"] == bounds and metadata["shape_dhw"] == list(DHW)
    assert metadata["dtype"] == "float32"
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    assert data.shape == DHW and data.dtype == np.float32 and np.isfinite(data).all()
    for axis, (lo, hi) in enumerate(bounds):
        assert 0 <= lo < hi <= DHW[axis]
        if lo:
            assert np.all(data.take(range(lo), axis=axis) == -1000)
        if hi < DHW[axis]:
            assert np.all(data.take(range(hi, DHW[axis]), axis=axis) == -1000)
    del data
    digest = sha256(path)
    assert metadata["cache_sha256"] == digest
    return identity(path, digest)


def origin_index():
    logs = {}
    for p in sorted(GEN_ROOT.glob("*.log")):
        if not p.name.startswith(("gpu0", "gpu1")):
            continue
        for line in p.read_text(errors="replace").splitlines():
            match = re.fullmatch(r"Saved and verified (/.+_enhance\.nii\.gz)", line)
            if match:
                logs[str(Path(match[1]))] = str(p)
    return logs


def validate_v5_native(source, generated, source_record, native, logs):
    side = generated.with_name(generated.name + ".json")
    item = read_json(side)
    assert str(generated) in logs, "no contemporaneous 'Saved and verified' E10 generation record"
    assert item["source"] == {k:v for k,v in source_record.items() if k != "sha256"}
    assert item["weights_sha256"] == V5_HASHES
    assert all(item.get(k) == v for k,v in V5_PROTOCOL.items())
    image = nib.load(str(generated), mmap=True)
    assert image.shape == native.shape and np.allclose(image.affine, native.affine, atol=1e-5, rtol=0)
    assert item["shape_xyz"] == list(image.shape) and np.allclose(item["affine"], image.affine, atol=1e-5, rtol=0)
    assert image.get_data_dtype() == np.dtype("int16") and (image.dataobj.slope, image.dataobj.inter) == (1, 0)
    for key in ("qform_code", "sform_code"):
        assert int(image.header[key]) == item[key]
    assert np.isfinite([item["hu_min"], item["hu_max"]]).all()
    output_sha = sha256(generated)
    assert output_sha == item["output_sha256"]
    return {"native": identity(generated, output_sha), "sidecar": identity(side, sha256(side)),
            "origin_log": logs[str(generated)], "weights_sha256": V5_HASHES, "recipe": item["recipe"]}


def g3a_origin(split, case_id, source_record, shape, affine, metadata):
    proc = E09 / "code/prepare_classifier.py"
    inputs = metadata["refiner_inputs"]
    assert len(inputs) == (0 if split == "test" else 2)
    if split == "test":
        return {"method": "E09 corrected transient full native reconstruction",
                "builder_sha256": sha256(proc), "archived_native_full_cohort": False,
                "generated_view_sha256": metadata["cache_sha256"]}
    paired, coarse = (Path(p) for p in inputs)
    assert paired == E07 / f"runs/G2_madunet/cache/{split}/{case_id}.npy"
    assert coarse == E07 / f"runs/G4_aorta_refinement/coarse_cache/{split}/{case_id}.npy"
    a, b = [read_json(p.with_suffix(".json")) for p in (paired, coarse)]
    assert a["signature"]["source_sha256"] == b["source_sha256"]
    assert b["checkpoint_sha256"] == LINEAGES["G3-A"]["generator_sha256"]
    assert np.allclose(a["resampled_affine_ras"], b["output_affine_ras"], atol=1e-5, rtol=0)
    assert (not source_record.get("sha256") or source_record["sha256"] == b["source_sha256"]), "changed G3-A source"
    return {"method": "E09 corrected full native reconstruction from E07 paired/coarse",
            "refiner_inputs": [str(p) for p in (paired, coarse)], "source_sha256": b["source_sha256"],
            "builder_sha256": sha256(proc), "generated_view_sha256": metadata["cache_sha256"]}


def audit_domain(domain, splits):
    started = time.monotonic()
    weights = {"NCCT": ("flexict",), "G3-A": ("g1", "g3a_refiner"),
               "V5": ("v2", "v4", "v5_refiner")}[domain]
    weight_info = checked_weights(weights)
    logs = origin_index() if domain == "V5" else {}
    stop = stop_signal()
    for split in splits:
        manifest_path = audit_path(split, domain)
        prior = {}
        if manifest_path.is_file():
            prior = read_json(manifest_path)["cases"]
        nc = read_json(audit_path(split, "NCCT"))["cases"] if domain != "NCCT" else {}
        registry, errors = {}, {}
        for row in cases(split):
            if stop:
                break
            case_id = row["id"]
            source = ncct_path(split, case_id)
            path = cache_path(split, domain, case_id)
            try:
                old = prior.get(case_id)
                if old and identity(source) == {k:v for k,v in old["source"].items() if k!="sha256"}:
                    cache = old["cache"]
                    if (identity(cache["path"]) == {k:v for k,v in cache.items() if k!="sha256"} and
                        (domain != "V5" or "native" not in old["generation"] or identity(old["generation"]["native"]["path"]) ==
                         {k:v for k,v in old["generation"]["native"].items() if k!="sha256"})):
                        registry[case_id] = old
                        continue
                native, shape, affine, spacing = source_geometry(source)
                metadata = read_json(path.with_suffix(".json"))
                source_record = identity(source, sha256(source)) if domain == "NCCT" else nc[case_id]["source"]
                assert metadata["source_path"] == source_record["path"]
                assert metadata["source_stamp"] == [source_record["size"], source_record["mtime_ns"]]
                if domain == "NCCT":
                    assert metadata["protocol"] == NCCT_PROTOCOL
                    assert metadata["native_shape_xyz"] == list(shape)
                    assert np.allclose(metadata["native_affine_ras"], affine, atol=1e-5, rtol=0)
                    assert np.allclose(metadata["spacing_xyz"], spacing, atol=1e-6, rtol=0)
                    bounds = metadata["bounds_dhw"]
                    comparison = None
                    if case_id in SAMPLE_IDS or not registry:
                        view, expected_bounds = actual_view(source)
                        assert expected_bounds == bounds
                        comparison = array_comparison(path, view)
                        assert comparison["bitwise_equal"]
                    generated = None
                else:
                    bounds = nc[case_id]["bounds"]
                    assert all(metadata[k] == v for k,v in LINEAGES[domain].items())
                    comparison = None
                    if domain == "G3-A":
                        generated = g3a_origin(split, case_id, source_record, shape, affine, metadata)
                    else:
                        repair = G0 / "v5_repairs" / f"{case_id}.json"
                        if repair.is_file():
                            repair_record = read_json(repair)
                            generated = repair_record["generation"]
                            assert repair_record["source"] == source_record
                            path = Path(repair_record["cache"]["path"])
                            if path != cache_path(split, domain, case_id):
                                metadata = read_json(path.with_name(path.name+".json"))
                            comparison = repair_record["comparison"]
                        else:
                            native_path = v5_output(split, case_id)
                            assert metadata["native_scta"] == str(native_path)
                            assert metadata["native_shape_xyz"] == list(native.shape)
                            assert np.allclose(metadata["native_affine"], native.affine, atol=1e-5, rtol=0)
                            generated = validate_v5_native(source, native_path, source_record, native, logs)
                            if case_id in SAMPLE_IDS or not registry:
                                view, expected_bounds = actual_view(native_path)
                                comparison = array_comparison(path, view)
                                assert expected_bounds == bounds and comparison["bitwise_equal"]
                file_record = check_array(path, metadata, bounds)
                registry[case_id] = {"case_id": case_id, "source": source_record, "cache": file_record,
                                     "bounds": bounds, "spacing_z": float(spacing[2]), "generation": generated,
                                     "comparison": comparison, "label": int(row["label"])}
            except (OSError, ValueError, AssertionError, KeyError) as error:
                errors[case_id] = f"{type(error).__name__}: {error}"
            if (len(registry)+len(errors)) % 32 == 0:
                print(split, domain, len(registry), len(errors), flush=True)
        expected = len(cases(split))
        manifest = {"split": split, "domain": domain, "n": len(registry), "expected": expected,
                    "status": "COMPLETE" if len(registry) == expected else "PARTIAL", "cases": registry,
                    "errors": errors, "weights": weight_info, "physical_protocol": VERSION,
                    "seconds": time.monotonic() - started}
        atomic_json(manifest_path, manifest)
        print(split, domain, manifest["status"], len(registry), expected, errors, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("NCCT", "G3-A", "V5"))
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"),
                        default=("train", "val", "test"))
    args = parser.parse_args()
    G0.mkdir(parents=True, exist_ok=True)
    audit_domain(args.domain, args.splits)


if __name__ == "__main__":
    main()
