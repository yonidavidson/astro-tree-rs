"""Validate HI4PI workflows in fresh processes, including a supplied v0.3 interpreter."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def worker(source, folder, mode):
    import astropy.units as u
    from astropy.io import fits
    from astropy.wcs import WCS
    from astrodendro import ppv_catalog
    import numpy as np
    from astro_tree_rs import compute
    if mode not in ("upstream", "previous"):
        from astro_tree_rs import build, catalog
    path = Path(folder) / (mode + ".h5")
    disk = mode == "disk"
    workers = 1 if mode == "serial" else 4
    start = perf_counter()
    data, header = fits.getdata(source, header=True, memmap=disk)
    options = dict(min_value=1., min_delta=.5, min_npix=20, wcs=WCS(header))
    if mode in ("previous", "upstream"):
        tree = compute(data, backend="python" if mode == "upstream" else "rust", **options)
        built = perf_counter()
        table = ppv_catalog(tree, {"data_unit": u.K, "vaxis": 0},
                            fields=["x_cen", "y_cen", "v_cen"], verbose=False)
        analyzed = perf_counter()
        tree.save_to(path)
    else:
        tree = build(data, workers=workers, scratch=folder if disk else None, **options)
        built = perf_counter()
        table = catalog(tree, workers=workers)
        analyzed = perf_counter()
        tree.save_to(path, workers=workers)
    end = perf_counter()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    # Validation is deliberately outside the timed interval.
    np.save(Path(folder)/(mode + ".npy"),
            np.column_stack([table[k] for k in ("_idx", "x_cen", "y_cen", "v_cen")]))
    print(json.dumps(dict(mode=mode, package=version("astro-tree-rs"), total=end-start,
                          read_and_build=built-start, catalog=analyzed-built,
                          hdf5=end-analyzed, peak_MiB=rss, bytes=path.stat().st_size)))


def compare(source, previous=None):
    import numpy as np
    from astro_tree_rs import load
    from survey import INPUTS
    with open(source, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != INPUTS["HI4PI"][1]:
            raise ValueError("expected HI4PI sample")
    modes = ["upstream", "serial", "parallel", "disk"]
    if previous:
        modes.insert(1,"previous")
    for i in range(3):
        with TemporaryDirectory() as folder:
            for mode in modes[::(-1)**i]:
                python = previous if mode == "previous" else sys.executable
                run = subprocess.check_output([python, __file__, source, folder, mode], text=True)
                print(run.strip(), flush=True)
            def read(name):
                return load(Path(folder)/(name+".h5")), np.load(Path(folder)/(name+".npy"))
            ref, centers = read("upstream")
            for mode in modes[1:]:
                tree, table = read(mode)
                np.testing.assert_array_equal(tree.index_map, ref.index_map)
                np.testing.assert_array_equal(tree.data, ref.data)
                np.testing.assert_allclose(table, centers, rtol=0, atol=1e-8)
                if tree.to_newick() != ref.to_newick():
                    raise ValueError("tree mismatch")


if __name__ == "__main__":
    if len(sys.argv) == 4:
        worker(*sys.argv[1:])
    else:
        compare(*sys.argv[1:])
