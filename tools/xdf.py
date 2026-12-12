"""Compare the Hubble XDF F435W mosaic with astrodendro. Supply the original FITS path."""
import hashlib
import json
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import astrodendro as ad
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

from astro_tree_rs import build, catalog
from astro_tree_rs.cli import verify

with open(sys.argv[1], "rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != "d85c70b39c2b8d72194615ac77a85bb0a84fa0b2e998a749c41162bf5bc2327b":
        raise ValueError("Unexpected XDF file")
data, h = fits.getdata(sys.argv[1], header=True, memmap=True)
opts = dict(min_value=.002, min_delta=.001, min_npix=12, wcs=WCS(h))
start = perf_counter()
ref = ad.Dendrogram.compute(data, **opts)
print(json.dumps(dict(mode="reference", seconds=perf_counter()-start, structures=len(ref),
                      shape=data.shape, leaves=len(ref.leaves))), flush=True)
centers = ad.pp_catalog(ref, {"data_unit": u.electron/u.s}, fields=["x_cen","y_cen"], verbose=False)
for block in [None, 524287, 4194304]:
    with TemporaryDirectory() as folder:
        start = perf_counter()
        tree = build(data, **opts, workers=4, scratch=folder if block else None, block_pixels=block or 4194304)
        elapsed = perf_counter()-start
        verify(tree, ref)
        assert tree.to_newick() == ref.to_newick()
        table = catalog(tree, workers=4)
        np.testing.assert_array_equal(table['_idx'], centers['_idx'])
        errors = [float(np.max(np.abs(table[k]-centers[k]))) for k in ('x_cen','y_cen')]
        assert max(errors) < 1e-7
        print(json.dumps(dict(mode="scratch" if block else "memory", seconds=elapsed,
                              block=block, max_pixel_errors=errors, labels_and_tree_equal=True)), flush=True)
        del tree
