# astro-tree-rs

Experimental Rust accelerator for [astrodendro](https://github.com/dendrograms/astrodendro)
0.3.1. The Python entry point returns a Dendrogram. One research use is
identifying molecular clouds with [SCIMES](https://github.com/Astroua/SCIMES/blob/master/scimes/scimes.py).
[Issue 114](https://github.com/dendrograms/astrodendro/issues/114) includes a
historical compute timing on Taurus data. Its main concern was catalog
analysis, a separate operation this prototype does not accelerate.

## Try it

With Rust stable and Python 3.12 installed, run from the checkout:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install . scipy
python -m unittest -v
python benchmark.py
python compare.py
```

```python
from importlib.resources import files
from astropy.io import fits
from astro_tree_rs import compute

cube = fits.getdata(files('astrodendro')/'tests/benchmark_data/3d.fits')
tree = compute(cube, min_value=4.5, min_npix=20)
print(len(tree), len(tree.leaves))
```

NumPy orders the selected pixels to retain upstream behavior on ties.
Rust follows connected components with path compression and records
branch relationships separately. Python rebuilds Structure objects and
indexes the grouped pixels without sorting the background.

## Measurements

Median milliseconds of four alternating warm calls on AMD EPYC 9V74,
Python 3.12.14, NumPy 2.3.5 and Rust 1.88 release. Includes selection,
sorting, tree construction and Python index creation. Excludes FITS I/O,
garbage collection between calls and downstream analysis.

| Upstream case | Stock | Rust + sparse index | Python + sparse index | Rust in control run |
|---|---:|---:|---:|---:|
| 2d1 | 87.54 | 2.37 | 29.50 | 3.14 |
| 2d2 | 78.70 | 6.01 | 32.05 | 6.57 |
| 2d3 | 75.78 | 2.54 | 30.93 | 3.04 |
| 3d1 | 106.16 | 4.00 | 78.28 | 4.30 |
| 3d2 | 111.42 | 11.51 | 83.00 | 13.29 |
| 3d3 | 108.05 | 3.92 | 74.44 | 4.24 |
| Synthetic 80 × 96 × 96 | — | — | 2541.98 | 168.69 |

The six cases use two bundled FITS inputs and three pruning settings each.
See results.txt and control.txt for individual times in seconds. The
control replaces upstream indexing with the same sparse index class,
grouping foreground pixels from Python's label map. Rust already has
those groups. The difference includes algorithm and data layout changes.
No comparison with a JIT compiler or other compiled library was made.
initial.txt records the first Rust implementation using upstream indexing.

Checks cover exact labels, traversal, child IDs, min/max, counts and peaks.
Random tests also compare sorted values with and without subtrees.
Pixel enumeration order can differ. Supported scope is nonempty 2D/3D
float32/64 arrays, finite values or NaNs, ordinary face adjacency and
standard min_value, min_delta and min_npix. Custom callbacks and periodic
boundaries are unsupported. Uses private internals. Tree mutation, file
round trips and downstream catalogs have not been validated. Full-size
observations and memory use need testing before scientific deployment.
The prototype allocates full-size buffers including float64 data and
component labels. See LICENSE for upstream credits.

## Film and GitHub Pages

[Watch the 14-second film](docs/structure.mp4) or open docs/index.html locally.
The animation uses the 400 × 400 image from astrodendro 0.3.1, with
min_value=2.5 and min_npix=20. The particle rendering exaggerates intensity
as height. The gold markers show leaf peaks of the largest trunk. They
move into a schematic tree whose junctions use the computed branch heights.
The background stars are decorative. The film has no audio.

To regenerate the included MP4 and JPEG, install FFmpeg with libx264,
install the package as above, then run:

```sh
python -m pip install Pillow scipy
python tools/render.py
```

The static website has no build step. Serve main's /docs directory with
GitHub Pages. The bundled tools/publish.sh uses an authenticated GitHub
CLI for yonidavidson. It creates the public repository if missing, pushes
without force and requests Pages if disabled. Run it only to publish.
