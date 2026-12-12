# astro-tree-rs

Build astronomical dendrograms from images and spectral cubes in Rust, then use
[astrodendro](https://github.com/dendrograms/astrodendro) for analysis, plotting
and serialization. [Watch the film and compare timings](https://yonidavidson.github.io/astro-tree-rs/).

## Install 0.3.0

Install from [PyPI](https://pypi.org/project/astro-tree-rs/) in a fresh
Python 3.12 environment. Pip selects the wheel for your platform.
You don't need a Rust compiler.

```sh
python -m venv .venv
. .venv/bin/activate
# On Windows PowerShell use .venv\Scripts\Activate.ps1 instead
python -m pip install astro-tree-rs
astro-tree --help
```

For reproducibility, pin `astro-tree-rs==0.3.0`. You can also
[download the release wheels and checksums](https://github.com/yonidavidson/astro-tree-rs/releases/tag/v0.3.0).

| System | Wheel platform |
|---|---|
| Linux x86-64 with glibc | manylinux x86_64 |
| Windows x86-64 | win_amd64 |
| macOS on Apple Silicon | macosx arm64 |
| macOS on Intel | macosx x86_64 |

[Try the notebook](examples/first-tree.ipynb) for an offline example with
peak identification, plotting, validation and a FITS round trip.
Install Jupyter in the same environment to run it.

For a source build, install a current stable Rust toolchain and platform
linker, then run `python -m pip install .` from a checkout. CI tests the four platforms above with Python 3.12. This project depends on astrodendro 0.3.1 internals.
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
  Memory still scales with input and selected pixels. Rust transfers pixel buffers into NumPy, avoiding Python coordinate
  tuples for every selected pixel. The Rust owner map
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

**A full HI4PI workflow took 1.59 s instead of 10.60 s (6.7×)**.
This includes FITS input, construction, an astrodendro centroid catalog and
compressed HDF5 tree output. All 431 structure IDs matched, and all three
centroids agreed within 1e-8 pixels per structure.

### Construction only

| Observation | Input size | Upstream | Rust | Peak MiB upstream → Rust |
|---|---|---:|---:|---:|
| HI4PI | 450 × 150 × 150 | 9,366 ms | 118 ms | 1,003 → 154 |
| Herschel 350 µm | 1530 × 1719 | 1,932 ms | 32 ms | 271 → 96 |
| L1448 ¹³CO | 53 × 105 × 105 | 1,374 ms | 23 ms | 127 → 65 |

Medians of three fresh processes per backend. RSS includes imports and
input loading. Labels, ordered topology, extrema, peaks and counts matched
on all three inputs. See [validation and raw runs](validation/README.md)
and [L1448 measurements](observation.txt). Performance depends on thresholds,
signal density and machine. These tests do not establish full-survey capacity.

### Smaller regression cases

| FITS case | Stock ms | Rust ms | Python sparse ms | Rust in control ms |
|---|---:|---:|---:|---:|
| 2d1 | 77.50 | 1.18 | 31.52 | 1.23 |
| 2d2 | 79.38 | 5.72 | 30.39 | 5.63 |
| 2d3 | 75.53 | 1.18 | 27.96 | 1.25 |
| 3d1 | 108.70 | 1.60 | 67.26 | 1.54 |
| 3d2 | 113.45 | 10.04 | 68.52 | 10.24 |
| 3d3 | 107.46 | 1.39 | 67.84 | 1.45 |
| Synthetic 80 × 96 × 96 | — | — | 2579.88 | 49.28 |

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
