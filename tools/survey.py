"""Linux benchmark. Run python tools/survey.py DATA_DIR after downloading inputs."""
import hashlib
import json
import platform
import resource
import statistics
import subprocess
import sys
from pathlib import Path
from time import perf_counter

INPUTS = {
    "HI4PI": ("reduced_TAN_C14.fits", "010d3ef026fa9c363f1b7c5cb4fe13b91587128f40066af57eac2ec6fbf946a7", 1., .5),
    "Herschel": ("herschel-350.fits.gz", "5c2adeb5a9a26d18936c6adbff4b7eb73eae724ead4a2b18ff81f5db89afe9e1", 3., .5),
}


def measure(folder, name, backend):
    import numpy as np
    import astrodendro
    from astropy.io import fits
    from importlib.metadata import version
    from astro_tree_rs import compute

    file, digest, cutoff, delta = INPUTS[name]
    path = Path(folder) / file
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Check input {file}")
    data = fits.getdata(path)
    start = perf_counter()
    if backend == "reference":
        t = astrodendro.Dendrogram.compute(data, cutoff, delta, 20)
    else:
        t = compute(data, cutoff, delta, 20, backend="rust")
    seconds = perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    labels = hashlib.sha256(np.ascontiguousarray(t.index_map)).hexdigest()
    topology = [(s.idx, [c.idx for c in s.children], s.vmin, s.vmax,
                 s.get_peak(), s.get_npix()) for s in t]
    signature = json.dumps(topology, default=lambda x: x.item()).encode()
    print(json.dumps(dict(dataset=name, shape=data.shape, backend=backend,
                          seconds=seconds, peak_MiB=rss, structures=len(t),
                          leaves=len(t.leaves), labels=labels,
                          tree=hashlib.sha256(signature).hexdigest(),
                          python=platform.python_version(), numpy=np.__version__,
                          astrodendro=astrodendro.__version__, package=version("astro-tree-rs"))))


def main(folder, backends):
    for name in INPUTS:
        records = []
        for repeat in range(3):
            for backend in backends[::(-1)**repeat]:
                line = subprocess.check_output([sys.executable, __file__, folder,
                                                "--worker", name, backend], text=True)
                print(line.strip(), flush=True)
                records.append(json.loads(line))
        if len({(r['labels'], r['tree']) for r in records}) != 1:
            raise ValueError("Inconsistent results")
        for backend in backends:
            runs = [r for r in records if r["backend"] == backend]
            print(name, backend, *(statistics.median(r[k] for r in runs)
                                   for k in ["seconds", "peak_MiB"]), file=sys.stderr)


if __name__ == "__main__":
    if sys.argv[2:3] == ["--worker"]:
        measure(sys.argv[1], *sys.argv[3:])
    else:
        main(sys.argv[1], sys.argv[2:] or ["reference", "rust"])
