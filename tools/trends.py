"""Collect versioned same-runner results for GitHub Actions."""
import json
import os
import platform
from pathlib import Path
from statistics import median
import subprocess
import sys


def measure(old, destination):
    report = dict(commit=os.getenv("GITHUB_SHA"), platform=platform.platform(), cases=[])
    summary = ["### Dendrogram construction", "",
               "| Case | Workers | Baseline | Candidate | Change |",
               "|---|---:|---:|---:|---:|"]
    for case, workers in [("slabs",1),("joined",4),("mosaic",4)]:
        rows = []
        for i in range(3):
            for exe in [old, sys.executable][::(-1)**i]:
                cmd = [exe, str(Path(__file__).with_name("growth.py")), ".", case, "memory", str(workers)]
                rows.append(json.loads(subprocess.check_output(cmd,text=True)))
        if len({r["sha256"] for r in rows}) != 1:
            raise ValueError(f"{case} labels or hierarchy changed")
        versions = list(dict.fromkeys(r["version"] for r in rows))
        if len(versions)!=2:
            raise ValueError("use two different versions")
        a,b = [median(r["seconds"] for r in rows if r["version"]==v) for v in versions]
        report["cases"].append(dict(case=case, workers=workers, ratio=b/a, runs=rows))
        summary.append(f"| {case} | {workers} | {versions[0]} · {a*1000:.1f} ms | "
                       f"{versions[1]} · {b*1000:.1f} ms | {(b/a-1):+.1%} |")
    destination.write_text(json.dumps(report,indent=2)+"\n")
    print("\n".join(summary))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as f:
            print("\n".join(summary),file=f)


if __name__ == "__main__":
    measure(sys.argv[1],Path(sys.argv[2]))
