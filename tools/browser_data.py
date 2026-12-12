"""Compile the shared tree engine for the L1448 interactive example."""
import hashlib
from pathlib import Path
import subprocess
import sys
import os
from tempfile import TemporaryDirectory
from astropy.io import fits
import numpy as np

source = Path(sys.argv[1])
if hashlib.sha256(source.read_bytes()).hexdigest() != "de4d44cd2841d34cfe98915ab322f83e302f13b9599ef8629079249e53ad6d49":
    raise ValueError("expected Astropy L1448 cube")
cube = fits.getdata(source).astype("<f4")
# Ship only the samples needed above the minimum slider value.
idx = np.flatnonzero(cube.ravel()>1.)
idx = idx[np.argsort(cube.ravel()[idx], kind="stable")[::-1]]
records = np.empty(len(idx), dtype=[("pos","<u4"),("v","<f4")])
records["pos"],records["v"] = idx,cube.ravel()[idx]
projection = np.nanmax(cube,axis=0)
np.clip(projection*60,0,255).astype("u1").tofile("docs/l1448.map")
with TemporaryDirectory() as tmp:
    data = Path(tmp)/"samples"
    records.tofile(data)
    subprocess.run(["rustc","--edition=2021","--crate-type=cdylib","--target=wasm32-unknown-unknown",
                    "-C","opt-level=3","-C","panic=abort","-C","strip=symbols","web/engine.rs",
                    "-o","docs/tree.wasm"],env=dict(os.environ,L1448_SAMPLES=str(data)),check=True)
