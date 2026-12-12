"""Compare a baseline interpreter against this checkout's installed wheel on Linux."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def worker(root, case, mode, workers):
    import numpy as np
    from astro_tree_rs import build
    from astropy.io import fits
    from survey import INPUTS

    if case=="mosaic":
        rng = np.random.default_rng(108)
        data = rng.integers(0, 10, (2048,2048)).astype("f4")
        data[rng.random(data.shape)>.15] = 0
        opts = dict(min_value=0, min_delta=1, min_npix=3)
    elif case in ("slabs","joined"):
        data = np.random.default_rng(33).integers(1, 128, (128,128,128)).astype("f4")
        data[::32] = 0
        if case=="joined":
            data[::32,64,64]=1
        opts = dict(min_value=0, min_delta=50, min_npix=200)
    else:
        name, sha, cutoff, delta = INPUTS[case]
        path = Path(root)/name
        with path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest() != sha:
                raise ValueError("unexpected input")
        data = fits.getdata(path)
        opts = dict(min_value=cutoff, min_delta=delta, min_npix=20)
    with TemporaryDirectory() as folder:
        t0 = perf_counter()
        t = build(data, **opts, workers=workers, scratch=folder if mode=="disk" else None)
        elapsed = perf_counter()-t0
        sig = hashlib.sha256(t.index_map)
        sig.update(t.to_newick().encode())
        print(json.dumps(dict(case=case, version=version("astro-tree-rs"), workers=workers,
                              mode=mode, seconds=elapsed, partitions=getattr(t,'growth_partitions',1),
                              structures=len(t), sha256=sig.hexdigest())))
        del t


def compare(root, old):
    for case, mode in [('slabs','memory'), ('joined','memory'), ('HI4PI','memory'), ('HI4PI','disk')]:
        signature = None
        for iteration in range(4):
            jobs = [(old,1), (old,4), (sys.executable,1), (sys.executable,4)]
            for python, workers in jobs[iteration:]+jobs[:iteration]:
                raw = subprocess.check_output([python,__file__,root,case,mode,str(workers)],text=True)
                row = json.loads(raw)
                if signature is not None and row['sha256'] != signature:
                    raise ValueError("labels or tree differ")
                signature = row['sha256']
                print(raw.strip(),flush=True)


if __name__ == "__main__":
    if len(sys.argv)==5:
        worker(*sys.argv[1:4],int(sys.argv[4]))
    else:
        compare(*sys.argv[1:])
