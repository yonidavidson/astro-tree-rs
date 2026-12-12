"""Verify GOODS-N F435W against a previous wheel and upstream on cutouts."""
import hashlib
import json
import resource
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from astropy.io import fits
import numpy as np
from astro_tree_rs import build
from astro_tree_rs.cli import verify

opts = dict(min_value=.004, min_delta=.003, min_npix=20)
def run(path, mode):
    data = fits.getdata(path, memmap=True)
    with TemporaryDirectory() as scratch:
        memory=mode.startswith("ram")
        start = perf_counter()
        tree = build(data, **opts, workers=1 if mode in ("numpy","ram1") else 4,
                     scratch=None if memory else scratch, tie_order="numpy" if memory or mode=="parallel" else mode)
        elapsed = perf_counter()-start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        digest = hashlib.sha256(tree.index_map)
        digest.update(tree.to_newick().encode())
        print(json.dumps(dict(version=version("astro-tree-rs"),mode=mode,
                              shape=data.shape, seconds=elapsed, peak_KiB=peak,
                              structures=len(tree),leaves=len(tree.leaf_ids),
                              partitions=tree.growth_partitions,sha256=digest.hexdigest())))
        del tree

if __name__ == "__main__":
    path = Path(sys.argv[1])
    if sys.argv[2] in ("numpy","mapped","parallel","ram1","ram4"):
        run(path, sys.argv[2])
    elif len(sys.argv)==4 and sys.argv[3]=="compare":
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!="11e767459955805ea0e90de38ddf127c0bb113f2ef9545c21f859f092a335ac4":
                raise ValueError("unexpected mosaic")
        for i in range(3):
            for exe in [sys.argv[2], sys.executable][::(-1)**i]:
                raw = subprocess.check_output([exe,__file__,path,"ram4"], text=True)
                if json.loads(raw)["sha256"] != "dad0dc34d69ff734994a9979c82297a10641a9374b0317cf667ca700b756cfcb":
                    raise ValueError("label or hierarchy mismatch")
                print(raw.strip(), flush=True)
    else:
        import astrodendro as ad
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream,"sha256").hexdigest()=="11e767459955805ea0e90de38ddf127c0bb113f2ef9545c21f859f092a335ac4"
        data = fits.getdata(path, memmap=True)
        selected=sum(np.count_nonzero(data[i:i+512]>opts["min_value"]) for i in range(0,len(data),512))
        for i in (4096,8192,10240,14336):
            x=data[i:i+512,i:i+512].copy()
            ref=ad.Dendrogram.compute(x,**opts)
            actual=build(x,workers=4,**opts)
            verify(actual,ref)
            assert actual.to_newick()==ref.to_newick()
            print(json.dumps(dict(start=i,side=512,reference_count=len(ref),matched=True)),flush=True)
        print(json.dumps(dict(selected=int(selected))),flush=True)
        hashes=[]
        old, new = sys.argv[2], sys.executable
        jobs = [(old,"numpy"), (new,"mapped"), (new,"numpy")]
        jobs += [(py, "numpy") for py in (new, old, old, new)]
        for py,mode in jobs:
            raw=subprocess.check_output([py,__file__,path,mode],text=True)
            hashes.append(json.loads(raw)["sha256"])
            print(raw.strip(),flush=True)
        assert len(set(hashes)) == 1
