"""Compare compute-only timings and whole-process memory on Linux."""
import hashlib
import json
from pathlib import Path
import resource
import statistics
import subprocess
import sys
from time import perf_counter


def measure(path, backend):
    from astropy.io import fits
    from astro_tree_rs import compute
    data = fits.getdata(path)
    start = perf_counter()
    tree = compute(data, 1.0, 0.3, 20, backend=backend)
    seconds = perf_counter() - start
    print(json.dumps([seconds, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                      len(tree), len(tree.leaves)]))


def compare(path):
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != "de4d44cd2841d34cfe98915ab322f83e302f13b9599ef8629079249e53ad6d49":
        raise ValueError("expected Astropy's L1448 sample FITS file")
    runs = {"rust": [], "python": []}
    for i in range(3):
        for backend in list(runs)[::(-1)**i]:
            raw = subprocess.check_output([sys.executable, __file__, path, backend])
            runs[backend].append(json.loads(raw))
    for backend, rows in runs.items():
        print(backend, rows, "medians", list(map(statistics.median, zip(*rows))))
    from astropy.io import fits
    from astro_tree_rs import compute
    from astro_tree_rs.cli import verify
    data = fits.getdata(path)
    verify(*(compute(data, 1.0, 0.3, 20, backend=b) for b in runs))
    print("Labels, topology, extrema, peaks and counts agree.")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        measure(*sys.argv[1:])
    else:
        compare(sys.argv[1])
