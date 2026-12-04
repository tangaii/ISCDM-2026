"""Launch the three audited cross-domain arms and NCCT-only historical probes."""
from pathlib import Path
import subprocess
import sys
import time

from runtime import G0, ROOT, RUNS, cases, ncct_path, read_json, stop_signal

OPS=RUNS/"operations"
PY=sys.executable


def runner(name,command,device=None,budget=14,volume=False):
    call=[PY,"-B","code/ops.py","run"]
    if device is not None:
        call+=["--gpu",str(device),"--gpu-gib",str(budget)]
    if volume:
        call+=["--volume"]
    return subprocess.Popen([*call,name,"--",PY,"-B",*command],cwd=ROOT)


def queue():
    path=G0/"probe_ncct"
    path.mkdir(parents=True,exist_ok=True)
    tags={"val":{"CT201707310619","CT201604030139"},"test":{"CT0041"}}
    for split,choices in tags.items():
        ids={r["id"] for r in cases(split)}
        if not choices.issubset(ids):
            raise ValueError("historical probes must use the designated allowed development split")
        for name in choices:
            src=ncct_path(split,name)
            path_=path/src.name
            if not path_.is_symlink():
                path_.symlink_to(src)
    return path


def main():
    stop=stop_signal()
    repair=G0/"v5_repair_queue.json"
    while not repair.is_file() and not stop:
        time.sleep(3)
    if stop:
        return
    stream=read_json(OPS/"task-G1-local-cache-stream.json")
    if stream["status"]=="RUNNING":
        import os,signal
        cmd=Path(f"/proc/{stream['pid']}/cmdline")
        if cmd.is_file() and b"code/local_cache.py" in cmd.read_bytes():
            # Current case has an atomic commit and the sampler will resume by case.
            os.kill(stream["pid"],signal.SIGTERM)
    if runner("audit-V5-repaired",["code/audit.py","V5","--splits","train","val"]).wait():
        raise SystemExit("V5 repair audit failed")
    for split in ("train","val"):
        if read_json(G0/f"{split}-V5.json")["status"]!="COMPLETE":
            raise SystemExit(f"{split} V5 lineage is incomplete")
    training=[]
    for arm,device in (("G2-B",0),("G2-C",1),("G2-D",0)):
        command=["code/diagnosis.py",arm,"--device",f"cuda:{device}"]
        training.append((arm,device,runner(f"{arm}-503",command,device,22 if arm!="G2-B" else 14)))
    prep=runner("G1-cache-native-context",["code/local_cache.py","--device","cuda:1"],1,28,True)
    if any(job.wait()!=0 for arm,device,job in training):
        raise SystemExit("one or more full classifier arms failed")
    evals=[]
    for arm,device,job in training:
        evals.append(runner(f"{arm}-503-test",["code/diagnosis.py",arm,"--device",f"cuda:{device}","--evaluate","test"],
                            device,10))
    for job in evals:
        if job.wait():
            raise SystemExit("classifier Test200 prediction failed")
    if runner("G3-initial",["code/select_diagnosis.py"]).wait():
        raise SystemExit("G3 comparison failed")
    candidates={arm:read_json(RUNS/arm/"seed503"/"training.json")["best"]["score"] for arm,_,_ in training}
    arm=max(candidates,key=candidates.get)
    if runner(f"{arm}-1208",["code/diagnosis.py",arm,"--seed","1208","--device","cuda:0"],0,22).wait():
        raise SystemExit("seed1208 training failed")
    if runner(f"{arm}-1208-test",["code/diagnosis.py",arm,"--seed","1208","--device","cuda:0","--evaluate","test"],0,10).wait():
        raise SystemExit("seed1208 test evaluation failed")
    if runner("G3-final",["code/select_diagnosis.py"]).wait():
        raise SystemExit("final finite G3 failed")
    # This runner leaves the subprocess registered independently for G1.
    print("G2 and G3 complete",flush=True)


if __name__=="__main__":
    main()
