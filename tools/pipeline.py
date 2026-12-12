"""Time FITS read, tree construction, centroid catalog and HDF5 output."""
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
from astrodendro import ppv_catalog
import numpy as np
from astro_tree_rs import compute
from astro_tree_rs.cli import verify


def run(path, output, backend):
    start = perf_counter()
    data, header = fits.getdata(path, header=True, memmap=False)
    tree = compute(data, 1.0, 0.5, 20, wcs=WCS(header), backend=backend)
    built = perf_counter()
    # Supply only intensity units so the centroids are in array coordinates.
    catalog = ppv_catalog(tree, {"data_unit": u.K, "vaxis": 0},
                          fields=["x_cen", "y_cen", "v_cen"], verbose=False)
    analyzed = perf_counter()
    tree.save_to(output)
    elapsed = perf_counter() - start
    print(json.dumps(dict(backend=backend, total=elapsed, read_and_build=built-start,
                          catalog=analyzed-built, structures=len(tree))), flush=True)
    return tree, catalog


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        for i in range(3):
            results = {}
            for backend in ["rust", "python"][::(-1)**i]:
                gc.collect()
                results[backend] = run(sys.argv[1], Path(folder)/f"{i}-{backend}.h5", backend)
            a, b = results["rust"], results["python"]
            verify(a[0], b[0])
            np.testing.assert_array_equal(a[1]["_idx"], b[1]["_idx"])
            for field in ("x_cen", "y_cen", "v_cen"):
                np.testing.assert_allclose(a[1][field], b[1][field], atol=1e-8, rtol=0)
            del a, b, results
