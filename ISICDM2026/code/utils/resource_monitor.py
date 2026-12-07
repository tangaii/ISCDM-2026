"""Sample host cgroup memory, disk and accelerator utilization."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time
from datetime import datetime, timezone

MEMORY_ROOT = Path('/sys/fs/cgroup/memory')


def read_int(path):
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def memory_stat():
    result={}
    try:
        for line in (MEMORY_ROOT / 'memory.stat').read_text().splitlines():
            key,value=line.split()
            if key in ('rss','cache','mapped_file','inactive_file','active_file'):
                result[key]=int(value)
    except OSError:
        pass
    return result


def gpu_stat():
    command=['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits']
    try:
        output=subprocess.check_output(command,text=True,stderr=subprocess.DEVNULL,timeout=5)
        return [[part.strip() for part in row.split(',')] for row in output.splitlines()]
    except (OSError,subprocess.SubprocessError):
        return []


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--disk-path',type=Path,required=True)
    parser.add_argument('--interval',type=float,default=5)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('a',newline='',encoding='utf-8') as stream:
        while True:
            row={'at_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),
                 'memory_current_bytes':read_int(MEMORY_ROOT/'memory.usage_in_bytes'),
                 'memory_limit_bytes':read_int(MEMORY_ROOT/'memory.limit_in_bytes'),
                 'memory_failcnt':read_int(MEMORY_ROOT/'memory.failcnt'),
                 'memory_max_usage_bytes':read_int(MEMORY_ROOT/'memory.max_usage_in_bytes'),
                 'memory_events':{},'memory_stat':memory_stat(),'gpus':gpu_stat(),
                 'disk_free_bytes':shutil.disk_usage(args.disk_path).free}
            try:
                oom = (MEMORY_ROOT/'memory.oom_control').read_text().splitlines()
                row['memory_events'] = {key:int(value) for key,value in (line.split() for line in oom)}
            except OSError: pass
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            stream.flush()
            time.sleep(args.interval)

if __name__=='__main__': main()
