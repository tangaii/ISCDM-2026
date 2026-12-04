"""Run the shared-cache refiner arms, finite Val40 selection and combined development evaluation."""
from pathlib import Path
import subprocess
import sys
import time

from evaluate_generation_e11 import ARMS, GENERATION_DIR, G1_CANDIDATES, G4_CANDIDATES, GENERATION_RESULT
from local_cache import CACHE
from runtime import ROOT, RUNS, atomic_json, read_json, sha256, stop_signal


def start(name, module, *args, device=None, gib=12, volume=False, low_priority=False):
    command=[sys.executable,"-B","code/ops.py","run"]
    if device is not None:
        command+=["--gpu",str(device),"--gpu-gib",str(gib)]
    if volume:
        command.append("--volume")
    if low_priority:
        command+=["--priority","1"]
    command += [name,"--",sys.executable,"-B",f"code/{module}.py",*args]
    if device is not None:
        command+=["--device",f"cuda:{device}"]
    return subprocess.Popen(command,cwd=ROOT)


def complete(path):
    return path.is_file() and read_json(path).get("status")=="COMPLETE"


def current_evaluation(path):
    if not complete(path):
        return False
    recorded=read_json(path).get("evaluation",{})
    return all(recorded.get(str(source))==sha256(source)
               for source in (ROOT/"code/local_cache.py",ROOT/"code/evaluate_generation_e11.py"))


def ensure(name, module, *args, ready=None, retries=1, check=complete, **kwargs):
    for attempt in range(retries+1):
        if ready is not None and check(ready):
            return
        code=start(name,module,*args,**kwargs).wait()
        if code==0 and (ready is None or check(ready)):
            return
        if code==99:
            break
        if attempt<retries:
            time.sleep(4)
    raise RuntimeError(f"could not finish {name}")


def main():
    stopped=stop_signal()
    while not stopped and not complete(CACHE/"progress.json"):
        operation=RUNS/"operations/task-G1-cache-memoized.json"
        if operation.is_file() and read_json(operation).get("status")=="EXITED":
            ensure("G1-cache-resumed","local_cache",device=1,gib=27,volume=True,
                   ready=CACHE/"progress.json",retries=2)
        time.sleep(5)
    if stopped:
        return
    plan=CACHE/"sample_plan.npz"
    if not plan.is_file():
        ensure("G1-common-plan","refine","plan")
    jobs={}
    for arm,device in zip(ARMS,(0,1,0)):
        if not complete(RUNS/arm/"training.json"):
            jobs[arm]=(device,start(arm,"refine",arm,device=device,gib=9))
    val_fusion=GENERATION_DIR/"val-fusion"/"summary.json"
    fusion=None
    if not current_evaluation(val_fusion):
        fusion=start("G4-val-finite-fusion","evaluate_generation_e11","val-fusion",
                     device=1,gib=24,volume=True,low_priority=True)
    for arm,(device,job) in jobs.items():
        result=RUNS/arm/"training.json"
        if job.wait() or not complete(result):
            ensure(arm,"refine",arm,device=device,gib=9,ready=result,retries=2)
    ensure("G1-first-selection","evaluate_generation_e11","pick-g1")
    first=read_json(G1_CANDIDATES)
    lead=first["ranked_at_gain_1"][:2]
    viable=[arm for arm in lead if first["g1"][arm]["val"]["roi_mae_hu"]<=first["val_baseline"]["roi_mae_hu"]]
    # Check the top-ranked continuation even when gain 1.0 narrowly misses the gate.
    if not viable:
        arm=lead[0]
        if first["g1"][arm]["val"]["roi_mae_hu"]<=first["val_baseline"]["roi_mae_hu"]+1.0:
            viable=[arm]
    gains=[(arm,start(arm+"-gains","refine",arm,"--gains",device=i,gib=8))
           for i,arm in enumerate(viable) if not (RUNS/arm/"val_gains.json").exists()]
    for arm,job in gains:
        if job.wait():
            raise RuntimeError(f"finite gains failed for {arm}")
    ensure("G1-final-selection","evaluate_generation_e11","pick-g1")
    if fusion is not None:
        code=fusion.wait()
        if code or not current_evaluation(val_fusion):
            atomic_json(GENERATION_DIR/"g4_status.json",{"status":"PARTIAL" if val_fusion.is_file() else "BLOCKED",
                        "reason":"native Val40 fusion stream interrupted or failed its lineage check",
                        "exit_code":code})
    if not stopped:
        ensure("G1-full-Val40","evaluate_generation_e11","val-g1",device=0,gib=21,volume=True,
               ready=GENERATION_DIR/"val-g1"/"summary.json",check=current_evaluation)
        try:
            ensure("G1-G4-full-Test200","evaluate_generation_e11","test-all",device=1,gib=25,volume=True,
                   ready=GENERATION_DIR/"test-all"/"summary.json",retries=2,check=current_evaluation)
        except RuntimeError:
            if not G4_CANDIDATES.is_file() or not read_json(G4_CANDIDATES)["advance"] or stopped:
                raise
            atomic_json(GENERATION_DIR/"g4_test_status.json",{"status":"BLOCKED",
                        "reason":"combined native old-Test200 evaluation could not complete"})
            ensure("G1-full-Test200","evaluate_generation_e11","test-all","--without-fusion",
                   device=1,gib=22,volume=True,ready=GENERATION_DIR/"test-refiner"/"summary.json",
                   check=current_evaluation)
        ensure("G1-G4-selection","evaluate_generation_e11","summary",ready=GENERATION_RESULT)


if __name__=="__main__":
    main()
