"""Same-machine performance guard against the published single-worker baseline."""
import json
from pathlib import Path
import subprocess
from statistics import median
import sys

def compare(python, folder):
    rows=[]
    for k in range(5):
        for exe in [python,sys.executable][::(-1)**k]:
            result=subprocess.check_output([exe,str(Path(__file__).with_name('growth.py')),
                                            folder,'slabs','memory','1'],text=True)
            rows.append(json.loads(result))
    if len({row["sha256"] for row in rows})!=1:
        raise RuntimeError("single-worker labels or hierarchy changed")
    timings={}
    for row in rows:
        timings.setdefault(row['version'],[]).append(row["seconds"])
    if len(timings)!=2:
        raise ValueError("use an interpreter with a different baseline version")
    old,new=[median(values) for values in timings.values()]
    print(json.dumps(dict(seconds=timings, baseline=old,candidate=new,ratio=new/old)),flush=True)
    if new>old*1.2:
        raise SystemExit("Median above 120% of previous time. Inspect the raw runs.")

if __name__=='__main__':
    compare(sys.argv[1],'.')
