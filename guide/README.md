# astro-tree-rs

Build astronomical dendrograms from images and spectral cubes, measure
sources and explore their hierarchy in Python. The Rust engine supports
standalone analysis and [astrodendro](https://github.com/dendrograms/astrodendro)
compatibility. [Watch the film and compare timings](https://yonidavidson.github.io/astro-tree-rs/).

## Install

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

For reproducibility, pin the exact version you tested. You can also
[download the release wheels and checksums](https://github.com/yonidavidson/astro-tree-rs/releases).

| System | Wheel platform |
|---|---|
| Linux x86-64 and ARM64 with glibc | manylinux x86_64 and aarch64 |
| Windows x86-64 | win_amd64 |
| macOS on Apple Silicon | macosx arm64 |
| macOS on Intel | macosx x86_64 |

[Try the notebook](../examples/first-tree.ipynb) for an offline example with
peak identification, plotting, validation and a FITS round trip.
Install Jupyter in the same environment to run it.

For a source build, install a current stable Rust toolchain and platform
linker, then run `python -m pip install .` from a checkout. CI tests the five platforms above with Python 3.12 and Linux x86-64 with 3.10, 3.11 and 3.13. The compatibility API depends on astrodendro 0.3.1 internals.
We constrain NumPy to 2.0–2.3 because NumPy 2.5.5 failed upstream position
angle and catalog tests. The tested version is 2.3.5.

### Install without astrodendro

From a source checkout with Rust and a fresh Python environment, build a
local wheel with the same engine and a `+standalone` version suffix.

```sh
python -m pip install "maturin>=1.7,<2"
python tools/standalone.py
python -m pip install --find-links target/standalone "astro-tree-rs==0.9.0+standalone"
```

Use the compact API or floating-point CLI below. The compatibility API,
64-bit integer CLI, bundled example notebook and `--verify` require the standard installation.

## Compact trees and catalogs

For floating-point and 8/16/32-bit integer images and cubes, use this API to compute, measure, save
and load trees without importing astrodendro. The wheel still installs
astrodendro for existing scripts, plotting and reference checks.

```python
from astropy.io import fits
from astro_tree_rs import build, catalog, load

data = fits.getdata("l1448_13co.fits")
tree = build(data, min_value=1, min_delta=0.3, min_npix=20)
table = catalog(tree, workers=4)
tree.save_to("cloud.h5", workers=4)
print(len(load("cloud.h5")), table[:3])
```

Catalog rows include descendants, pixel counts, summed intensities,
weighted centroids and axis dispersions in pixels (x, y and optionally v,
with velocity on NumPy axis 0). Rust parallelizes label initialization and assignment, moment accumulation
and HDF5 chunk compression. Pass `workers=4` to `build` to also
grow independent slabs concurrently. Each slab follows the original
global intensity permutation, preserving tie order.
Astropy and h5py handle metadata and reading. Rust writes FITS image
blocks and prepares shuffled, compressed HDF5 chunks. Loading is eager.

## Noise and measurement errors

A fixed brightness threshold can select more false peaks in noisy regions.
For a local threshold, provide independently estimated noise in the same units
as the signal. The RMS can be a scalar, a sky map shared by all channels or
an array broadcastable to the observation. Values must be finite and positive.
Use plain numeric arrays and put NaN in the signal at excluded locations.

```python
import numpy as np
from astro_tree_rs import build_snr, uncertainty_catalog

image = np.array([[6., 0., 6.], [7., 0., 8.]])
rms = np.array([1., 1., 3.])
tree = build_snr(image, rms, min_snr=4, min_delta=0, min_npix=2)
measurements = uncertainty_catalog(tree, rms, data=image)
print(measurements["intensity_sum", "intensity_sum_err"])
# The left source sums to 13 with standard deviation sqrt(2).
```

The entire hierarchy, including contrasts and merge levels, uses signal
divided by RMS. The tree stores this dimensionless array. Keep the original
intensities and pass them as `data=` for measurement. The SNR flag survives
compact FITS and HDF5 round trips. For a normal intensity tree from `build`,
`uncertainty_catalog(tree, rms)` uses the input data directly.

For a fixed subtree with summed intensity S, independent errors σᵢ and
intensity-weighted coordinate c, the sum variance is Σ σᵢ². The first-order
centroid variance is Σ σᵢ² (xᵢ − c)² / S². Columns ending in `_err` give
one standard deviation. Coordinates use pixels and channels without wrapping.
Zero-sum centroids are undefined. Near-zero sums can make linear propagation
unreliable. This model excludes uncertainty in membership, calibration,
background fitting and correlated noise. Beam smoothing and resampling
often correlate pixels. Use a covariance model or independent simulated
noise realizations for those cases. A pixel sum is not a calibrated flux.

### SpectralCube input

Install `python -m pip install "astro-tree-rs[cube]"`. This example assumes
kelvin brightness. Use compatible units for your cube.

```python
from spectral_cube import SpectralCube
from astropy import units as u
from astro_tree_rs import build_cube

cube = SpectralCube.read("observation.fits")
tree = build_cube(cube, 1*u.K, min_delta=300*u.mK, min_npix=20)
```

The adapter converts quantity thresholds to the cube unit, masks excluded
samples with NaN and passes through WCS in spectral, row, column array
order. The tree stores numeric brightness. Retain the original cube unit
when interpreting a catalog. This adapter materializes the cube in memory.

## Physical catalogs

For a cube with square spatial pixels and a constant channel width, supply
the calibration from your observation. These example values are illustrative.

```python
import astropy.units as u
from astro_tree_rs import physical_catalog

measurements = physical_catalog(
    tree, data_unit=u.Jy/u.beam, spatial_scale=1*u.arcsec,
    beam_major=6*u.arcsec, beam_minor=4*u.arcsec,
    velocity_scale=0.25*u.km/u.s, workers=4)
print(measurements["major_sigma", "minor_sigma", "radius", "integrated_flux"])
```

Pass a matching Astropy WCS to `build(..., wcs=wcs)` for additional
`world_0`, `world_1` and optional `world_2` columns in FITS axis order.
These transform the pixel centroid at zero origin. For periodic data,
positions return to the image before transformation. Use `wrap=False`
for ordinary unwrapped coordinates. The reported angle runs from image
+x toward +y in degrees. Angular sizes are observed dispersions without
beam deconvolution. Moment sizes assume nonnegative weights.

Flux is summed across voxels in Jy. The optional integrated flux multiplies
by the channel width. Jy/beam assumes Gaussian FWHMs and the upstream
1.1331 area factor. Jy and Jy/sr equivalents are supported. K requires
`frequency` and assumes Rayleigh–Jeans brightness temperature at that
frequency. Use consistent input scales. The CLI accepts the same metadata.

```sh
astro-tree cube.fits tree.h5 --min-value 0.03 --workers 4 --catalog sources.ecsv --data-unit Jy/beam --spatial-scale 1arcsec --beam-major 6arcsec --beam-minor 4arcsec --velocity-scale 0.25km/s
```

### Interactive viewer

```python
from astro_tree_rs import view
import matplotlib.pyplot as plt

figure = view(tree)
plt.show()
```

Click a pixel or vertical branch to select a subtree. Scroll over the map
to change channels. Use an interactive Matplotlib backend. Standalone
installations need Matplotlib separately.

## Python compatibility

Change your constructor import to `from astro_tree_rs import Dendrogram`.
The `compute` function accepts the same arguments.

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
* Rust supports nonempty 2D and 3D float32/64 and 8/16/32-bit signed or unsigned NumPy arrays, standard
  pruning, NaN backgrounds and face connectivity. For periodic boundaries,
  pass `neighbours=astro_tree_rs.periodic_neighbours([0, 1])` after importing
  the module. The axes follow NumPy order.
* Custom callbacks, verbose progress, 64-bit integer arrays, other dimensions and
  certain scalar parameter types use Python. The backend marker belongs to
  the computed object and is not serialized. Catalogs, I/O, pruning after
  construction and the viewer are supplied by astrodendro.
* Pixel enumeration order can differ. Compare pixel sets and allow for
  floating-point summation differences. Use finite intensities or NaNs.
  Memory still scales with input and selected pixels. Rust transfers pixel buffers into NumPy, avoiding Python coordinate
  tuples for every selected pixel. The Rust owner map
  costs four bytes per voxel. Fewer than 2³²−1 pixels may be selected.
  For large mosaics, use the compact `build` API with scratch space. Distributed input arrays
  are unsupported by `compute`.

## Integer images

Use an explicit cutoff for integer inputs, especially unsigned images
whose minimum is zero. Upstream default subtraction can wrap. Compact
growth uses the original integer permutation and exact float64 differences
for up to 32-bit inputs. Compatibility mode delegates signed ranges that
can overflow the upstream pruning subtraction including at zero contrast.
The CLI supports 64-bit integers via astrodendro. FITS images that require
BSCALE/BZERO conversion may need to be opened without scratch mapping.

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
in memory and checks labels, ordered hierarchy and heights
before saving. Start with a cutout on memory-constrained machines.

### Larger files

```sh
mkdir scratch
astro-tree l1448_13co.fits cloud-large.h5 --min-value 1 --min-delta 0.3 --min-npix 20 --workers 4 --catalog cloud.ecsv --scratch scratch
```

Use an uncompressed, memory-mappable floating-point FITS image.
The CLI cleans temporary files. In Python, pass a C-contiguous array
and a fresh scratch directory to `build`. Keep its `labels.i32` file
until you release the tree. Budget four disk bytes per voxel for labels
plus sorting files and output. Tree nodes still use RAM.
NumPy ordering is the default. Rust now reads selected values and positions
directly via the global permutation, removing two temporary sorted files
(16 bytes per selected pixel). Scratch space for that sort is 12 bytes
per selected float32 pixel or 16 for float64, in addition to the label map.
The permutation needs one in-memory index per selected pixel.

| `--tie-order` | Behavior with scratch space |
|---|---|
| `numpy` | Follow the installed NumPy sort order, including ties. |
| `mapped` | Use the installed NumPy quicksort with a file-backed index array. Preserves tied order. Requires scratch. |
| `auto` | Merge sorted blocks and retry with mapped ordering if any selected values tie. |
| `checked` | Merge sorted blocks and reject ties before publishing a tree. Use this when the permutation would exceed RAM. |
| `flat` | Resolve ties by descending flat index. This can change assignments relative to astrodendro. |

External sorting uses two files totaling 16 bytes per selected pixel.
Use `--block-pixels` to set the sort block size. Merge bookkeeping scales
with nonempty blocks. Tree metadata and catalog memory still depend on
the number of structures. Use `--compression none` for raw HDF5.

### Parallel growth

For sparse 2D images with at least 65,536 selected samples, at most
25% foreground and no periodic axes, v0.8 can divide a large mosaic
into narrow horizontal regions. It follows connected pixels across
each boundary and keeps crossing sources together. A wide source can
force a wider region or serial fallback. The number of regions can
exceed the number of workers. For eligible disk-backed images this path
also works with one worker. It uses an additional four-byte label per
selected sample to write the final dense map in one sequential pass. All workers retain global NumPy tie
order. The returned IDs follow global pixel order.

For other layouts the engine seeks up to eight independent slabs on the first axis, with
at least 32,768 selected pixels per worker on average. If two slabs touch,
the first possible connection is the brightest boundary edge, measured by
the lower of its two endpoint intensities. The engine can grow all pixels
strictly brighter than that level independently. It joins the partial
trees before processing the boundary level and all its ties in global order.
This preserves pruning decisions and label IDs. For early connections,
first-axis periodicity, small inputs or external merges, growth stays serial.
Inspect `tree.growth_partitions` immediately after construction.

For memory pressure from tied values use `--scratch DIR --tie-order mapped`.
On 64-bit systems this adds eight disk bytes per selected voxel for
indices. Mapped pages may remain resident. This avoids a full anonymous
index array, but does not limit total process memory. Nodes, output
metadata and catalog tables still grow with structure count. Use an
uncompressed floating-point FITS file. On disks with slow random access
the default order can be substantially faster.

## Optional analysis tools

Install the source checkout with
`python -m pip install ".[distributed,opencl]"` for both optional backends.

* `as_astrodendro(tree)` rebuilds an upstream object from compact labels
  without repeating tree growth. It supports upstream pruning, plotting
  and analysis. The labels and WCS are copied. Pixel data are shared.
  Coordinate order and peak selection among ties can differ. Use
  `compute` for custom callbacks during construction.
* `distributed_catalog(tree, client, block_pixels=2097152)` sends numeric
  blocks to a Dask distributed client. Each worker needs this wheel and
  compatible NumPy versions. Only labels present in each block travel in partial tables. Reductions merge local moments in pairs
  before a final subtree reduction on the client. Block data travel over
  the network. This distributes catalog work on a completed tree.
* `project(tree)` sums labeled voxel intensities along axis zero.
  `project(tree, backend="opencl")` requires a double-precision OpenCL GPU.
  Pass a PyOpenCL queue to select a device. The kernel was checked on a
  CPU OpenCL runtime. GPU throughput and driver compatibility need testing.
  Output is a sum in input units. Multiply by channel width if appropriate.

```python
from astro_tree_rs import as_astrodendro, distributed_catalog, project
from distributed import Client

# Use a cube for this example. In a script put Client startup inside main.
with Client(n_workers=2, threads_per_worker=1) as client:
    table = distributed_catalog(tree, client)
image = project(tree)
upstream = as_astrodendro(tree)
upstream.prune(min_npix=50)
```

## Evidence and reproduction

### Version 0.6 growth and memory

On a synthetic cube with four disconnected regions, four-worker
construction took 223 ms versus 415 ms in v0.5. One worker took
529 ms versus 407 ms. On HI4PI, four-worker in-memory construction
was nearly unchanged at 82 ms. Automatic ordering matched the NumPy
labels and hierarchy for both HI4PI and Herschel. See the
[full comparisons and limitations](../validation/README.md).

### Hubble eXtreme Deep Field

On a 10,500 × 10,500 F435W mosaic, all 3,053 structures and 2,354
leaves matched astrodendro. Labels, serialized trees and centroids
agreed for in-memory construction and both scratch block sizes.
One four-worker construction run took 0.225 s in memory and 0.572–0.629 s
with scratch, compared with 55.414 s for astrodendro. FITS opening,
catalogs and verification are excluded. This sparse field is one
observation. [Raw measurements](../validation/xdf.jsonl) and
[reproduction instructions](../validation/README.md).

### Physical measurements and dense inputs

[Catalog comparisons](../validation/calibration.jsonl) cover 431 HI4PI
structures and 648 Herschel structures. The largest absolute flux
difference from astrodendro was below 1.2 × 10⁻¹⁰ Jy. See the
[method and memory measurements](../validation/README.md) for assumptions.

### HI4PI workflow in version 0.4

**The full HI4PI workflow took 0.426 s with four workers**, 3.5× faster
than v0.3 and 24.7× faster than astrodendro on this field. Times include
FITS reading, tree construction, an in-memory centroid catalog and
compressed HDF5 tree output. Imports and validation are outside the timer.

| Implementation | Total (s) | Catalog (s) | HDF5 (s) |
|---|---:|---:|---:|
| astrodendro 0.3.1 | 10.504 | 0.311 | 1.079 |
| v0.3.0 | 1.484 | 0.310 | 1.055 |
| v0.4.0 single worker | 0.579 | 0.027 | 0.461 |
| v0.4.0 four workers | 0.426 | 0.024 | 0.272 |
| v0.4.0 four workers with scratch | 0.423 | 0.024 | 0.239 |

Independent medians of three fresh processes per mode. All 431 IDs,
labels, input values and serialized hierarchies matched. Three centroid
coordinates per structure agreed to 1e-8 pixels. See [raw runs](../validation/end_to_end.jsonl).
Reproduce on Linux with Python 3.12 using
`python tools/end_to_end.py reduced_TAN_C14.fits /path/to/v0.3.0/bin/python`.
The measurements below cover earlier compatibility builds.

### Construction only

| Observation | Input size | Upstream | Rust | Peak MiB upstream → Rust |
|---|---|---:|---:|---:|
| HI4PI | 450 × 150 × 150 | 9,366 ms | 118 ms | 1,003 → 154 |
| Herschel 350 µm | 1530 × 1719 | 1,932 ms | 32 ms | 271 → 96 |
| L1448 ¹³CO | 53 × 105 × 105 | 1,374 ms | 23 ms | 127 → 65 |

Medians of three fresh processes per backend. RSS includes imports and
input loading. Labels, ordered topology, extrema, peaks and counts matched
on all three inputs. See [validation and raw runs](../validation/README.md)
and [L1448 measurements](../observation.txt). Performance depends on thresholds,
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
algorithm and data layout changes. See [raw runs](../results.txt) and
[control runs](../control.txt). initial.txt is historical prototype data.

From the source checkout with Rust installed, run:

```sh
python -m pip install '.[test]' PyQt6
ASTRO_TREE_CASES=10000 python -m pytest -q test_tree.py test_usage.py test_engine.py test_science.py test_growth.py test_parallel.py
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

[Watch the narrated film](https://yonidavidson.github.io/astro-tree-rs/#film)
or [download the MP4](https://yonidavidson.github.io/astro-tree-rs/structure.mp4).
Follow two peaks in the L1448 molecular cloud, see how AI helped port the
tree algorithm to Rust and compare measured runtimes on HI4PI.
The site includes English captions and a transcript. See the
[film sources and rendering instructions](../tools/film) for the data,
synthetic voice and original score. GitHub Pages serves the docs folder.
See [LICENSE](../LICENSE) for upstream credits.
