import csv, re, subprocess, sys, time
from datetime import datetime
from pathlib import Path
pid=int(sys.argv[1]); ppu=int(sys.argv[2]); out=Path(sys.argv[3]); out.parent.mkdir(parents=True,exist_ok=True)
header=['timestamp','task_pid','ppu','used_mib','total_mib','util_percent','temperature_c']
seen=out.exists()
with out.open('a',newline='') as f:
 w=csv.DictWriter(f,fieldnames=header)
 if not seen: w.writeheader()
 while Path('/proc') .joinpath(str(pid)).exists():
  try: s=subprocess.run(['ppu-smi'],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=5).stdout
  except Exception: s=''
  lines=s.splitlines(); card=None
  for i,line in enumerate(lines):
   m=re.search(r'\|\s*(\d+)\s+PPU-ZW810E',line)
   if m: card=int(m.group(1))
   if card==ppu and 'MiB /' in line:
    mm=re.search(r'(\d+)MiB\s*/\s*(\d+)MiB',line); um=re.search(r'(\d+)%',line)
    temp=None
    if i: tm=re.search(r'(\d+)C',lines[i-1]); temp=tm.group(1) if tm else ''
    if mm:
     w.writerow({'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'task_pid':pid,'ppu':ppu,'used_mib':mm.group(1),'total_mib':mm.group(2),'util_percent':um.group(1) if um else '','temperature_c':temp or ''}); f.flush()
    break
  time.sleep(10)
