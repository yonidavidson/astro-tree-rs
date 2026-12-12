"""Check external tie handling on the two survey samples in validation/README.md."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
from astropy.io import fits

from astro_tree_rs import build
from survey import INPUTS

for name, (file, digest, threshold, delta) in INPUTS.items():
    path = Path(sys.argv[1])/file
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"unexpected file {file}")
    data = fits.getdata(path)
    params = dict(min_value=threshold, min_delta=delta, min_npix=20)
    ref = build(data, **params)
    for mode in ("flat","auto","checked"):
        with TemporaryDirectory() as folder:
            try:
                result = build(data, scratch=folder, tie_order=mode, workers=4,
                               block_pixels=131071, **params)
            except ValueError as exc:
                if mode != "checked" or "equal selected intensities" not in str(exc):
                    raise
                assert not list(Path(folder).iterdir())
                print(json.dumps(dict(input=name, mode=mode, ties_rejected=True)),flush=True)
                continue
            mismatches = int(np.count_nonzero(result.index_map != ref.index_map))
            hierarchy = result.to_newick() == ref.to_newick()
            if mode != "flat" and (mismatches or not hierarchy):
                raise ValueError("external ordering mismatch")
            print(json.dumps(dict(input=name, mode=mode, mismatches=mismatches,
                                  hierarchy_equal=hierarchy)),flush=True)
            del result
