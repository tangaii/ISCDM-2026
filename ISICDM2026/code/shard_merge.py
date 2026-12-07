"""Validate disjoint inference shards and atomically publish their summary."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "code"))
import infer


def portable_identity(record):
    return {key:value for key,value in record.items() if key not in ("path", "mtime_ns")}


def read_ids(path):
    raw=[line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(raw)!=len(set(raw)):
        raise ValueError(f"duplicate case ID in shard list {path}")
    return raw


def verify_shard_csv(path, records):
    with Path(path).open("r",newline="",encoding="utf-8") as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames != ["case_id","predicted_label","probability"]:
            raise ValueError(f"invalid shard prediction header {path}")
        rows=list(reader)
    expected=[]
    for record in sorted(records,key=lambda item:item["case_id"]):
        expected.append({"case_id":record["case_id"],
                         "predicted_label":str(record["predicted_label"]),
                         "probability":format(record["p_final"],'.17g')})
    actual=[{"case_id":row["case_id"],"predicted_label":row["predicted_label"],
             "probability":format(float(row["probability"]),'.17g')} for row in rows]
    if actual != expected:
        raise ValueError(f"shard CSV differs from case receipts {path}")


def merge_shards(run_dir, input_dir, shard_ids=("gpu0","gpu1")):
    run_dir=Path(run_dir).resolve(strict=True)
    input_dir=Path(input_dir).resolve(strict=True)
    manifest=infer.read_json(PACKAGE_ROOT/"audit/input_manifest.json")
    config,config_hash=infer.load_config()
    protocol_hash=infer.sha256(infer.PROTOCOL_PATH)
    code_hash=infer.source_snapshot_sha256()
    if (manifest.get("status")!="FROZEN_AUTHORIZED_TEST80"
            or manifest.get("config_sha256")!=config_hash
            or manifest.get("protocol_sha256")!=protocol_hash):
        raise ValueError("frozen Test80 manifest does not match model and protocol")
    expected={row["case_id"]:row for row in manifest["records"]}
    if len(expected)!=80:
        raise ValueError("frozen Test80 manifest must contain 80 unique IDs")
    actual_inputs={row["case_id"]:row for row in infer.discover_inputs(input_dir)}
    if set(actual_inputs)!=set(expected):
        raise ValueError("actual input case set differs from frozen Test80")
    for case_id,row in actual_inputs.items():
        if portable_identity(row)!=expected[case_id]:
            raise ValueError(f"actual input identity differs from frozen Test80 for {case_id}")

    shard_case_sets=[]
    shard_summaries=[]
    all_records={}
    for shard_id in shard_ids:
        ids=read_ids(run_dir/"shards"/f"{shard_id}.txt")
        if not ids or not set(ids).issubset(expected):
            raise ValueError(f"invalid or empty frozen case assignment for {shard_id}")
        if any(set(ids).intersection(previous) for previous in shard_case_sets):
            raise ValueError("shards contain overlapping case IDs")
        shard_case_sets.append(set(ids))
        summary=infer.read_json(run_dir/"shards"/f"{shard_id}_summary.json")
        if (summary.get("status")!="COMPLETE" or summary.get("shard_id")!=shard_id
                or summary.get("config_sha256")!=config_hash
                or summary.get("protocol_sha256")!=protocol_hash):
            raise ValueError(f"shard completion record is invalid for {shard_id}")
        completed=summary.get("completed_case_ids")
        if not isinstance(completed,list) or len(completed)!=len(set(completed)) or set(completed)!=set(ids):
            raise ValueError(f"shard completion IDs differ from assignment for {shard_id}")
        final_members=summary.get("final_member_predictions")
        new_forwards=summary.get("new_member_forwards")
        reused=summary.get("reused_member_predictions")
        new_predictions=summary.get("new_member_predictions")
        if (final_members!=len(ids)*5 or not isinstance(new_forwards,int)
                or not isinstance(reused,int) or not isinstance(new_predictions,int)
                or new_forwards<0 or reused<0 or new_predictions<0
                or new_predictions+reused!=final_members or new_forwards<new_predictions):
            raise ValueError(f"shard member-forward accounting is invalid for {shard_id}")
        shard_records=[]
        for case_id in ids:
            receipt=infer.read_json(run_dir/"cases"/f"{case_id}.json")
            image_path=run_dir/"scta"/f"{case_id}_enhance.nii.gz"
            infer.validate_completed_case(receipt,{**actual_inputs[case_id],"path":str(input_dir/f"{case_id}{infer.INPUT_SUFFIX}")},
                                          run_dir,config,config_hash,protocol_hash,
                                          generated_path=image_path,code_hash=code_hash)
            all_records[case_id]=receipt
            shard_records.append(receipt)
        verify_shard_csv(run_dir/"shards"/f"{shard_id}_predictions.csv",shard_records)
        shard_summaries.append(summary)
    union=set().union(*shard_case_sets) if shard_case_sets else set()
    if union!=set(expected) or len(all_records)!=80:
        raise ValueError("shards are missing frozen Test80 case IDs")
    code_hashes={item.get("source_snapshot_sha256") for item in shard_summaries}
    if len(code_hashes)!=1 or None in code_hashes:
        raise ValueError("shard source snapshot identities differ")
    ordered=[all_records[case_id] for case_id in sorted(expected)]
    infer.write_summary(ordered,run_dir,
                        new_member_forwards=sum(item["new_member_forwards"] for item in shard_summaries),
                        reused_member_predictions=sum(item["reused_member_predictions"] for item in shard_summaries),
                        config_hash=config_hash,protocol_hash=protocol_hash,
                        code_hash=next(iter(code_hashes)))
    summary_path=run_dir/"run_summary.json"
    merged=infer.read_json(summary_path)
    merged.update({"final_state":"SUBMISSION_RESULTS_READY","shards":list(shard_ids),
                   "final_member_predictions":400,"new_member_forwards":sum(item["new_member_forwards"] for item in shard_summaries),
                   "new_member_predictions":sum(item["new_member_predictions"] for item in shard_summaries),
                   "reused_member_predictions":sum(item["reused_member_predictions"] for item in shard_summaries),
                   "expected_case_set_verified":True})
    infer.atomic_json(summary_path,merged)
    return merged


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--input-dir",type=Path,required=True)
    parser.add_argument("--shard-ids",nargs="+",default=("gpu0","gpu1"))
    args=parser.parse_args()
    result=merge_shards(args.run_dir,args.input_dir,args.shard_ids)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
