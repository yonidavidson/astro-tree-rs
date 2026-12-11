# astro-tree-rs

Build astronomical dendrograms from images and spectral cubes in Rust, then use
[astrodendro](https://github.com/dendrograms/astrodendro) for analysis, plotting
and serialization. [Watch the film and compare timings](https://yonidavidson.github.io/astro-tree-rs/).

## Install 0.2.0

Use a fresh virtual environment. The prebuilt wheel is for x86-64 Linux
with glibc 2.34+ and standard CPython 3.10+ (tested with 3.12). No Rust
compiler is needed for this wheel.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install https://yonidavidson.github.io/astro-tree-rs/downloads/astro_tree_rs-0.2.0-cp310-abi3-manylinux_2_34_x86_64.whl
astro-tree --help
```

For a source build, install a current stable Rust toolchain and platform
linker, then run `python -m pip install .` from a checkout. Other platforms
have not been validated. This project depends on astrodendro 0.3.1 internals.
We constrain NumPy to 2.0–2.3 because NumPy 2.5.5 failed upstream position
angle and catalog tests. The tested version is 2.3.5.

## Use Python

Change your constructor import to `from astro_tree_rs import Dendrogram`.
The standalone `compute` function accepts the same arguments.

```python
from importlib.resources import files
from astropy.io import fits
from astro_tree_rs import Dendrogram

image = fits.getdata(files("astrodendro") / "tests/benchmark_data/2d.fits")
tree = Dendrogram.compute(image, min_value=2.5, min_npix=20)
print(tree.compute_backend, len(tree))  # rust 37
print(tree.leaves[0].get_peak())
```

* Use `backend="rust"` to require acceleration or `backend="python"` for the
  reference implementation. The default `"auto"` delegates unsupported calls
  to astrodendro. Importing this package does not patch astrodendro.
* Rust supports nonempty 2D and 3D float32/64 NumPy arrays, standard
  pruning, NaN backgrounds and face connectivity. For periodic boundaries,
  pass `neighbours=astro_tree_rs.periodic_neighbours([0, 1])` after importing
  the module. The axes follow NumPy order.
* Custom callbacks, verbose progress, integer arrays, other dimensions and
  certain scalar parameter types use Python. The backend marker belongs to
  the computed object and is not serialized. Catalogs, I/O, pruning after
  construction and the viewer are supplied by astrodendro.
* Pixel enumeration order can differ. Compare pixel sets and allow for
  floating-point summation differences. Use finite intensities or NaNs.
  Memory still scales with input and selected pixels. The Rust owner map
  costs four bytes per voxel. Fewer than 2³²−1 pixels may be selected.
  Large survey mosaics, distributed arrays and out-of-core processing
  have not been validated.

## Run on an observation

This example downloads the [Astropy L1448 ¹³CO sample](https://github.com/astropy/astropy-data/tree/gh-pages/l1448).
The thresholds illustrate usage. Choose cutoffs appropriate to your data
and noise level.

```sh
curl -fLO https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/l1448/l1448_13co.fits
astro-tree l1448_13co.fits tree.fits --min-value 1 --min-delta 0.3 --min-npix 20 --verify
```

Expect 139 structures and 73 leaves. Use a new output name ending in
`.fits`, `.h5` or `.hdf5`. Read the result with
`Dendrogram.load_from("tree.fits")`. The file is an astrodendro tree,
not a copy of the input FITS extensions. Use `--hdu 1` for the first
extension instead of the primary HDU. Repeat `--periodic-axis` for each
wrapped axis. The CLI will not overwrite an existing file. It requires a
filesystem with hard links. The optional `--verify` constructs both trees
in memory and checks labels, ordered hierarchy, extrema, peaks and counts
before saving. Start with a cutout on memory-constrained machines.

## Evidence and reproduction

The L1448 cube (53 × 105 × 105) took **101 ms vs 1,582 ms** for tree
construction, with median peak process memory of **86 vs 126 MiB**.
All labels, hierarchy, extrema, peak locations and counts matched.
These are three fresh Linux processes per implementation. RSS includes
imports and data loading. Timings exclude file I/O and analysis.
See [raw measurements](observation.txt). A single small cube cannot
predict performance or scientific validity for another dataset.

| FITS case | Stock ms | Rust ms | Python sparse ms | Rust in control ms |
|---|---:|---:|---:|---:|
| 2d1 | 83.21 | 2.29 | 34.63 | 2.43 |
| 2d2 | 86.10 | 6.29 | 37.10 | 8.02 |
| 2d3 | 78.19 | 2.24 | 33.26 | 2.57 |
| 3d1 | 120.53 | 4.40 | 97.87 | 4.74 |
| 3d2 | 123.50 | 11.92 | 84.95 | 13.97 |
| 3d3 | 113.82 | 4.34 | 84.24 | 4.53 |
| Synthetic 80 × 96 × 96 | — | — | 2914.03 | 189.54 |

Four alternating warm calls per implementation on AMD EPYC 9V74, Python
3.12.14, NumPy 2.3.5, Astropy 8.0.3 and Rust 1.88 release. These are
medians including Python object reconstruction. Six FITS cases use two
bundled inputs with three pruning settings. In the control, Python uses
the same sparse index class, grouping pixels from its label map. Rust
already has those groups. This compares implementations, including
algorithm and data layout changes. See [raw runs](results.txt) and
[control runs](control.txt). initial.txt is historical prototype data.

From the source checkout with Rust installed, run:

```sh
python -m pip install '.[test]' PyQt6
python -m pytest -q test_tree.py test_usage.py
QT_QPA_PLATFORM=offscreen python tools/test_upstream.py
python benchmark.py
python compare.py
python tools/observe.py l1448_13co.fits
```

The upstream suite passed 133 tests in our CPython 3.12 Linux environment
with offscreen Qt. The runner temporarily redirects the upstream constructor
inside the test process. Of 51 completed calls, 24 used Rust and 27 used the
Python compatibility path. Local tests cover 100 randomized trees, periodic
edges, catalog centroids, fallback behavior and CLI round trips with WCS.
Check a representative sample against upstream before publishing science.

## Film and website

Open docs/index.html locally or serve main's /docs directory with GitHub
Pages. The film uses the 400 × 400 2d1 input. Height represents intensity.
Gold markers track leaf peaks into the largest tree. The background stars
are decorative. Install Pillow, SciPy and FFmpeg with libx264 and run
`python tools/render.py` to regenerate the MP4 and poster.
See [LICENSE](LICENSE) for upstream credits.
