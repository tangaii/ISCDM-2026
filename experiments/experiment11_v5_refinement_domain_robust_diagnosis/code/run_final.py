"""Complete generator matching if needed, then freeze and run the recommendation on both PPUs."""
from pathlib import Path
import time

from evaluate_generation_e11 import GENERATION_RESULT
from run_generation import complete,ensure,start
from runtime import G0,ROOT,RUNS,atomic_json,audit_path,cases,ncct_path,read_json,sha256,stop_signal

FINAL=ROOT/"final_selection"
FINAL_RUN=RUNS/"G5"


def make_queue():
    destinations=FINAL_RUN/"input_ncct"
    destinations.mkdir(parents=True,exist_ok=True)
    roles={"val":{"CT201604030139":"positive","CT201707310619":"long"},
           "test":{"1087979-369":"thick-slice","CT0041":"ordinary"}}
    participants=[]
    for split,part in roles.items():
        allowed={r["id"]:r for r in cases(split)}
        for case,role in part.items():
            if case not in allowed:
                raise ValueError("probe case outside historical development cohorts")
            source=ncct_path(split,case)
            destination=destinations/source.name
            if not destination.exists():
                destination.symlink_to(source)
            if destination.resolve()!=source.resolve():
                raise ValueError("probe NCCT symlink changed")
            participants.append({"case_id":case,"cohort":split,"role":role,"path":str(source)})
    atomic_json(FINAL_RUN/"source_queue.json",{"status":"COMPLETE","n":len(participants),"source":"NCCT only",
                                              "participants":participants})
    return destinations


def run_cpu(name,*args):
    return start(name,args[0],*args[1:]).wait()


def run_probes(config, inputs, output, task, shared):
    command=["--config",str(config),"--input-dir",str(inputs),"--output-dir",str(output),
             "--generation-cache",str(shared),"--shards","2"]
    jobs=[start(f"{task}-PPU{device}","final_inference",*command,"--shard",str(device),device=device,gib=19)
          for device in (0,1)]
    codes=[job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError(f"two-PPU inference failed in {task}: {codes}")
    if run_cpu(f"{task}-merge","final_inference",*command,"--merge"):
        raise RuntimeError(f"shard merge failed in {task}")
    return command


def matched(selected):
    domain=selected["domain"]
    if domain=="V5":
        atomic_json(FINAL_RUN/"generator_matching.json",{"status":"NOT_STARTED",
                    "reason":"frozen V5 remained the independent generation winner"})
        return
    ensure("G4-match-cache-Train158-Val40","matched_cache","build","--splits","train","val",
           device=1,gib=23,volume=True,ready=audit_path("val",domain),retries=2)
    training=RUNS/"G4-match"/"seed503"/"training.json"
    test_audit=audit_path("test",domain)
    fit=None if complete(training) else start("G4-match-503","diagnosis","G4-match","--matched-domain",domain,
                                                device=0,gib=16)
    evaluation=None if complete(test_audit) else start("G4-match-cache-Test200","matched_cache","build","--splits","test",
                                                        device=1,gib=23,volume=True)
    if fit is not None and (fit.wait() or not complete(training)):
        ensure("G4-match-503","diagnosis","G4-match","--matched-domain",domain,
               device=0,gib=16,ready=training,retries=1)
    if evaluation is not None and (evaluation.wait() or not complete(test_audit)):
        ensure("G4-match-cache-Test200","matched_cache","build","--splits","test",
               device=1,gib=23,volume=True,ready=test_audit,retries=1)
    outputs=(RUNS/"G4-match"/"seed503"/"test_metrics.json",ROOT/"results/diagnosis/new_domain_transfer.json")
    commands=(("G4-match-503-test","diagnosis",("G4-match","--matched-domain",domain,"--evaluate","test"),0,10),
              ("G4-new-domain-transfer","matched_cache",("transfer",),1,10))
    jobs=[start(name,module,*args,device=device,gib=gib) for (name,module,args,device,gib),output in zip(commands,outputs)
          if not complete(output)]
    result=[p.wait() for p in jobs]
    if any(result):
        raise RuntimeError(f"matching or transfer evaluation failed: {result}")
    atomic_json(FINAL_RUN/"generator_matching.json",{"status":"COMPLETE","domain":domain,
                "exact_train_and_val":str(audit_path("val",domain)),"exact_test":str(audit_path("test",domain))})


def main():
    stopper=stop_signal()
    while not stopper and not complete(GENERATION_RESULT):
        time.sleep(5)
    if stopper:
        return
    FINAL_RUN.mkdir(parents=True,exist_ok=True)
    try:
        matched(read_json(GENERATION_RESULT)["best_generator"])
    except RuntimeError as error:
        atomic_json(FINAL_RUN/"generator_matching.json",{"status":"COMPLETE_WITH_LIMITATIONS","reason":str(error)})
    if stopper:
        return
    ensure("G3-frozen-comparison","select_diagnosis")
    ensure("G5-freeze","freeze")
    chosen=read_json(FINAL/"selection.json")
    config=Path(chosen["recommended_config"])
    inputs=make_queue()
    output=FINAL_RUN/"recommended"
    prior_record=output/"inference_record.json"
    if prior_record.is_file() and read_json(prior_record).get("config_sha256")!=sha256(config):
        output=FINAL_RUN/f"recommended_{sha256(config)[:8]}"
    command=run_probes(config,inputs,output,"G5-fresh-recommended",FINAL_RUN/"generation")
    ensure("G5-verify-recommended","verify_probes","--config",str(config),"--output",str(output),
           "--report",str(ROOT/"results/G5_recommended_probe.json"))
    cases_dir=output/"case"
    before={str(p):sha256(p) for p in cases_dir.glob("*.json")}
    if start("G5-resume-shard","final_inference",*command,"--shard","0",device=0,gib=19).wait():
        raise RuntimeError("NCCT-only per-case resume failed")
    if before!={str(p):sha256(p) for p in cases_dir.glob("*.json")}:
        raise RuntimeError("previously accepted outputs changed on resume")
    if run_cpu("G5-refuse-wrong-shard","final_inference",*command[:-2],"--shards","3","--merge")==0:
        raise RuntimeError("verified merge unexpectedly accepted an incorrect shard count")
    shard=output/"shard_001.json"
    withheld=shard.with_suffix(".withheld")
    shard.replace(withheld)
    try:
        if run_cpu("G5-refuse-incomplete","final_inference",*command,"--merge")==0:
            raise RuntimeError("verified merge unexpectedly accepted an incomplete expected NCCT queue")
    finally:
        withheld.replace(shard)
    other=Path(chosen["systems"]["C"])
    alternative=next((Path(p) for p in chosen["systems"].values() if Path(p).resolve()!=config.resolve()),None)
    if alternative is not None:
        different=command[:]
        different[1]=str(alternative)
        if run_cpu("G5-refuse-wrong-config","final_inference",*different,"--merge")==0:
            raise RuntimeError("verified merge unexpectedly accepted a different frozen configuration")
    atomic_json(FINAL_RUN/"acceptance.json",{"status":"COMPLETE","config":str(config),
                "config_sha256":sha256(config),"case_count":len(before),"resumed_without_regeneration":True,
                "merged_on_two_ppus":True,"wrong_shard_count_rejected":True,"missing_shard_rejected":True,
                "wrong_config_rejected":alternative is not None,"verified_outputs":before})
    if other.resolve()!=config.resolve() and not stopper:
        backup_out=FINAL_RUN/"e10_fallback"
        run_probes(other,inputs,backup_out,"G5-e10-fallback",G0/"probe_generation")
        ensure("G5-verify-e10-fallback","verify_probes","--config",str(other),"--output",str(backup_out),
               "--report",str(ROOT/"results/G5_e10_fallback_probe.json"))
    if not stopper:
        ensure("G5-final-report","write_report","--final",retries=0)
        marker=RUNS/"operations/monitor.stop"
        marker.touch()
        deadline=time.monotonic()+8
        resource=marker.with_name("resource_summary.json")
        while time.monotonic()<deadline and not read_json(resource)["coverage_ended"]:
            time.sleep(.5)
        ensure("G5-final-report-with-resources","write_report","--final",retries=0)


if __name__=="__main__":
    main()
