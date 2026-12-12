# Observational validation

The [HI4PI](https://doi.org/10.1051/0004-6361/201629178) neutral hydrogen
cube and Herschel 350 µm map are public tutorial products hosted by
[Astropy](https://github.com/astropy/astropy-data/tree/gh-pages/tutorials/FITS-cubes).
These are individual fields. No full-sky survey was processed. No input
observations are redistributed here.

## Version 0.9

### Full-image differential checks

[Recorded comparisons](fields09.jsonl) used the complete science images
from [ALMA DSHARP](https://almascience.nrao.edu/almadata/lp/DSHARP/)
and [PHANGS-JWST](https://archive.stsci.edu/hlsp/phangs-jwst). The script
verifies input SHA-256 values, structure IDs, ordered children, roots,
heights, label arrays and Newick against astrodendro 0.3.1. Each subtree
centroid was compared to an independent NumPy average over upstream pixel
coordinates within 1e-7 pixels. No axis wrapping was used.

| Field | Pixels | Selected | Structures | Leaves |
| --- | ---: | ---: | ---: | ---: |
| ALMA HD 163296 continuum | 3000 × 3000 | 147,334 | 47 | 25 |
| JWST MIRI NGC 628 F1000W | 2600 × 1891 | 56,619 | 592 | 434 |

These settings exercise the software. The resulting peaks need independent
scientific interpretation. Cite the original data releases and follow
their acknowledgement instructions when using either observation.

```sh
curl -fL https://almascience.nrao.edu/almadata/lp/DSHARP/images/HD163296_continuum.fits -o /tmp/alma9.fits
curl -fL https://archive.stsci.edu/hlsps/phangs-jwst/v1p1/ngc0628/hlsp_phangs-jwst_jwst_miri_ngc0628_f1000w_v1p1_img.fits -o /tmp/jwst9.fits
python tools/fields.py /tmp
```

### Concurrent scratch writes

[GOODS-N disk records](scratch09.jsonl) contain one four-worker run
(16.65 s), followed by simultaneous one-worker (19.81 s) and four-worker
(16.40 s) processes using separate scratch directories and NumPy ordering.
All three returned the same 64,301 structures, 54,604 leaves and combined
label and hierarchy hash as the earlier RAM results. These single trials
test completion under concurrent I/O. They do not establish a speed ratio.
Use the GOODS-N file linked below, Linux, Python 3.12 and NumPy 2.3.5.

```sh
export OPENBLAS_NUM_THREADS=1
python tools/goods.py goodsn.fits parallel
python tools/goods.py goodsn.fits numpy & first=$!
python tools/goods.py goodsn.fits parallel & second=$!
wait "$first" && wait "$second"
```

### Browser example

The [interactive map](https://yonidavidson.github.io/astro-tree-rs/#explore)
uses the same Rust growth implementation as the wheels. See the
[build notes](../web/README.md) for data provenance and tie handling.

## Version 0.8

### Does parallel growth work on a survey mosaic?

The [GOODS-N comparison](goods08.jsonl) uses the same 419,430,400-pixel
image and thresholds described below. Each version ran three times in a
fresh process with four workers requested, alternating the order by round.
The source FITS file was memory mapped. Tree construction used RAM and
NumPy ordering. These timings exclude input opening, verification and
output. Peak resident set size includes mapped input pages.

| Version | Regions | Median build | Median peak RSS |
| --- | ---: | ---: | ---: |
| 0.7.0 | 1 | 13.088 s | 4.94 GiB |
| 0.8.0 | 37 | 10.167 s | 4.32 GiB |

Median time fell 22% and peak RSS fell 13%. Every run matched the
previous full-image hash for the labels and Newick tree, including 64,301
structures and 54,604 leaves. This compares two versions of astro-tree-rs.
The independent upstream comparison covers four cutouts as described below.

Two concurrent scratch runs on an earlier development build stalled on
storage and were stopped. There is no full-image scratch timing for 0.8.
For a separate check on the final build, rows and columns 9000 to 12072
(exclusive) yielded identical labels and Newick in serial RAM and four-worker
scratch mode, with 1,360 structures.

### Reproduce

Use Linux with Python 3.12 and NumPy 2.3.5. Install 0.8 in the active
environment and 0.7 in a second environment with the same NumPy version.
Use the linked mosaic below. The comparison verifies both source and result hashes.

```sh
OPENBLAS_NUM_THREADS=1 python tools/goods.py goodsn.fits /path/to/v0.7.0/bin/python compare
python tools/trends.py /path/to/v0.7.0/bin/python performance.json
```

The wheel workflow saves three alternating pairs per synthetic case to
a versioned performance artifact and reports medians in the job summary.
The [local run](trends08.json) showed 2.9% longer single-worker slab time,
4.9% shorter joined time and 28.4% shorter sparse mosaic time. Small changes
can reflect runner variation. The five-pair single-worker check separately
flags regressions over 20%.

The optional GPU validation uses `python tools/gpu_check.py` with the
OpenCL extra installed. It requires a double-precision hardware GPU.
CPU OpenCL tests verify the kernel only. No GPU speedup has been measured.

## Version 0.7

### Full workflow on HI4PI

The [benchmark used in the film](end_to_end07.jsonl) compares astrodendro
0.3.1 with astro-tree-rs 0.7.0 on 10,125,000 voxels. The medians of three
fresh processes each were 10.7438 s and 0.3622 s with four workers requested
for Rust, a 29.66× ratio calculated before rounding. The timer includes
reading FITS, construction, centroid calculation and compressed HDF5 output.
After each run, all 431 structures, labels, input data and Newick matched.
Centroids agreed within absolute tolerance 1e-8. The scratch and single-worker
cases are included in the raw file. To rerun, install 0.7.0 in a separate
environment and run this checkout's comparison driver with that Python.

```sh
OPENBLAS_NUM_THREADS=1 /path/to/v0.7.0/bin/python tools/end_to_end.py /tmp/reduced_TAN_C14.fits
```


[Tree construction times](growth07.jsonl) in milliseconds are medians of
four fresh processes per configuration with rotating run order. Each input
produced identical label and Newick hashes across versions and worker counts.

| Input | 0.6, 1 worker | 0.7, 1 worker | 0.6, 4 workers | 0.7, 4 workers |
| --- | ---: | ---: | ---: | ---: |
| Separate slabs | 500 | 458 | 271 | 250 |
| Slabs joined by faint bridges | 520 | 455 | 464 | 306 |
| HI4PI, memory | 96 | 80 | 84 | 83 |
| HI4PI, scratch | 161 | 145 | 124 | 116 |

In the joined synthetic cube, workers grow four regions independently
until they reach the brightness of the bridges. HI4PI stayed in one
partition. In a [separate single-worker check](single07.json) on the
separated cube, median time fell from 533 ms in 0.5 to 417 ms in 0.7
over five runs each.

On [8,388,608 tied samples](tied07.jsonl), using mapped ordering with
scratch space reduced sampled peak anonymous memory from 80 to 22 MiB.
Total resident memory including file-backed pages was about 249 MiB
in both scratch runs. Structure storage still grows with the tree.

### Hubble Legacy Fields

The [GOODS-N F435W mosaic](https://archive.stsci.edu/hlsps/hlf/v2.5/goodsn/60mas/hlsp_hlf_hst_acs-60mas_goodsn_f435w_v2.5_sci.fits)
from STScI covers 20,480 × 20,480 pixels. At the test threshold,
22,877,417 pixels qualified. [All full-image runs](goods.jsonl) produced
64,301 structures and 54,604 leaves with identical label and Newick hashes.
Four 512 × 512 cutouts containing 148 structures also matched astrodendro.
The full-image reference was version 0.6.

With scratch storage and NumPy ordering, median single-worker construction
took 23.6 s in 0.6 and 22.6 s in 0.7 across three runs each. The shared
machine showed substantial run-to-run variation. A single mapped run took
55.4 s with four workers requested. Growth stayed in one partition.
Prefer NumPy ordering here when the index array fits in memory.

### Reproduce on Linux

Use Python 3.12, NumPy 2.3.5, the HI4PI data below and the linked FITS file.
Install each baseline in its own virtual environment.

```sh
python tools/growth.py /tmp/astro-inputs /path/to/v0.6.0/bin/python
python tools/regression.py /path/to/v0.5.0/bin/python
python tools/dense.py --ties
python tools/goods.py goodsn.fits /path/to/v0.6.0/bin/python
```

## Growth and ordering in version 0.6

From the v0.6.0 checkout, with the survey samples below and a separate v0.5.0 Python environment,
reproduce the measurements on Linux with CPython 3.12 and NumPy 2.3.5.

```sh
python tools/growth.py /tmp/astro-inputs /path/to/v0.5.0/bin/python
python tools/ordering.py /tmp/astro-inputs
python tools/dense.py
python tools/xdf.py xdf.fits
```

[Growth results](growth.jsonl) show four fresh processes per configuration,
rotating order each round. Medians include selection, sorting, growth,
labeling and construction of the Python hierarchy. The disk case includes
label flushing and sort cleanup. FITS opening, validation, output and
catalogs are excluded. File caches can be warm. Hashes of the full label
map and serialized tree agreed across all implementations per input.

| Input | v0.5 one worker | v0.5 four workers | v0.6 one worker | v0.6 four workers |
|---|---:|---:|---:|---:|
| Synthetic separated cube | 407.33 ms | 415.23 ms | 528.87 ms | 223.12 ms |
| HI4PI in memory | 87.47 ms | 82.07 ms | 86.81 ms | 81.89 ms |
| HI4PI with scratch | 143.62 ms | 114.65 ms | 145.52 ms | 105.95 ms |

The synthetic cube has four separated regions in a 128³ volume. It
allows four growth partitions. The new single-worker gather path was
slower on this input. HI4PI allowed one growth partition. Small timing
differences can be noise. [Dense ramp results](dense06.jsonl) show
sampled total RSS of 257 MiB in memory and 249 MiB with NumPy scratch,
compared with 353 and 345 MiB in the earlier run described below.
These are separate runs with a simple one-component ramp.

[External ordering results](ordering.jsonl) compare to the default
NumPy path using 131,071 pixels per block. Flat ordering changed three
HI4PI labels and the hierarchy. Automatic ordering reproduced both
reference trees exactly. Checked ordering refused HI4PI because of ties
and completed Herschel. The [XDF rerun](xdf06.jsonl) uses the same
reference checks and data as the original comparison below.

## Hubble XDF in version 0.5

The [XDF survey](https://archive.stsci.edu/prepds/xdf/) F435W mosaic
has 110,250,000 pixels. Download the 30 mas science file from STScI
and run the comparison with Python 3.12 and sufficient memory for the
reference tree (allow at least 8 GiB RAM and 2 GiB free disk).

```sh
curl -fL https://archive.stsci.edu/hlsps/xdf/hlsp_xdf_hst_acswfc-30mas_hudf_f435w_v1_sci.fits -o xdf.fits
python tools/xdf.py xdf.fits
```

The runner verifies the file digest, then uses a cutoff of 0.002
electrons/s, a delta of 0.001 and 12 pixels. These illustrative values
do not define a calibrated galaxy sample. One reference call runs first,
then the compact API with four workers and NumPy ordering in memory and
at two disk block sizes. Caches may be warm. Times exclude initial FITS
opening, verification and catalog construction. [Results](xdf.jsonl)
include maximum absolute centroid differences in pixels.

## Reproduce earlier fields

Use Python 3.12 on Linux with the project installed. The benchmark checks
the downloaded SHA-256 digests against the constants in tools/survey.py.

```sh
mkdir -p /tmp/astro-inputs
for file in reduced_TAN_C14.fits herschel-350.fits.gz; do
  curl -fL "https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/tutorials/FITS-cubes/$file" -o "/tmp/astro-inputs/$file"
done
python tools/survey.py /tmp/astro-inputs
python tools/pipeline.py /tmp/astro-inputs/reduced_TAN_C14.fits
```

## Version 0.5 physical catalogs

Run `python tools/calibration.py /tmp/astro-inputs` after the downloads above.
[Results](calibration.jsonl) compare compact and reference catalogs by ID.
The HI4PI comparison uses the FITS rest frequency, channel width, beam
and brightness temperature units. The nominal pixel area is the product
of the two absolute spatial increments. Their geometric mean is the
equivalent square width. Because the scales differ, only flux and velocity
dispersion are checked. The Herschel exercise assumes MJy/sr from the
tutorial and uses square six-arcsecond pixels. It compares flux, both
principal dispersions and geometric mean radius. Agreement tests the
implementations with shared assumptions. It does not validate a telescope
calibration or account for variations in projected area across the field.

## Dense synthetic memory check

Run `python tools/dense.py` on Linux. For each mode a fresh process maps
a float32 ramp with 8,388,608 distinct selected voxels, one connected
component and no ties. The parent samples Linux process status about
every 5 ms. [Sampled peaks](dense.jsonl) are in KiB and may miss spikes.

| Mode | Anonymous RSS (MiB) | Total RSS (MiB) |
|---|---:|---:|
| In memory | 312 | 353 |
| Scratch with NumPy ordering | 86 | 345 |
| Scratch with flat ordering | 26 | 218 |

The file-backed pages count toward total RSS. The default order mostly
reduces anonymous memory in this case. Many small structures require more
tree metadata. The flat mode can change results on tied intensities.

## Version 0.4 workflow

From the v0.4.0 checkout with 0.4.0 installed in the active environment, use a separate environment
for the published 0.3.0 wheel.

```sh
python -m venv /tmp/astro-previous
/tmp/astro-previous/bin/python -m pip install astro-tree-rs==0.3.0
python tools/end_to_end.py /tmp/astro-inputs/reduced_TAN_C14.fits /tmp/astro-previous/bin/python
```

[Workflow results](end_to_end.jsonl) include three rounds of five fresh
processes. The middle round runs in reverse order. In upstream mode,
the package field identifies the wrapper, which delegates construction to
astrodendro 0.3.1. Previous mode uses the 0.3.0 Rust constructor. Both
use astrodendro for centroid calculations and compressed HDF5 output.
Serial, parallel and disk use the compact API with one, four and four
workers respectively. Disk mode maps the input and uses scratch space
with NumPy tie ordering. Timings exclude imports, validation, catalog
serialization and disk synchronization. The filesystem cache may be warm.
Peak RSS can include an inherited high-water mark from the validating
parent process on Linux, so avoid using these rows for memory comparisons.

The runner reloads every HDF5 output and checks data, labels and Newick
trees against the reference. It also compares IDs and all three centroid
coordinates with an absolute tolerance of 1e-8 pixels.

## Earlier compatibility measurements

* [Comparison](comparison.jsonl) contains three fresh processes per backend
  per input, alternating order. Timing starts after FITS decoding. Peak RSS
  includes imports and input loading through construction. The checks
  happen after timing. The HI4PI array has shape 450 × 150 × 150 with
  minimum 1 K. Herschel has shape 1530 × 1719 with minimum 3 MJy/sr.
  Both use min_delta 0.5 in input units and min_npix 20. These are test
  parameters, not recommendations for cloud identification.
* All repeats produced identical SHA-256 digests across backends for
  the complete label maps and the ordered lists of structure IDs, child
  IDs, extrema, peaks and subtree counts. HI4PI yielded 431 structures
  (224 leaves) and Herschel yielded 648 (363 leaves).
* [Workflow](pipeline.jsonl) measures three paired calls in one process.
  Each reads the FITS cube, constructs a tree with WCS, generates a
  three-coordinate centroid catalog in pixel units using astrodendro and
  writes a compressed HDF5 tree. It excludes imports, verification, disk
  synchronization and catalog serialization. Filesystem caches may be warm.
  IDs matched and centroid differences were at most 1e-8 pixels.
  Median wall time fell from 10.604 s to 1.589 s. The earlier HDF5 writer
  accounts for most of the elapsed time.
* [0.2.0](v0.2.0.jsonl) and [0.3.0 pilot](v0.3.0.jsonl) are separate early
  runs. They document run-to-run variability. HI4PI construction in the
  0.3.0 pilot took 245 ms at the median versus 118 ms in the paired
  comparison. Peak process memory was consistent at about 154 MiB, down
  from 257 MiB for 0.2.0. Use the paired comparison for relative timings.

The environment used AMD EPYC 9V74, Python 3.12.14, NumPy 2.3.5,
astrodendro 0.3.1, Astropy 8.0.3 and Rust 1.88 release. These measurements
cover selected thresholds and inputs. Crowded images, large plateaus and
deep trees can have different resource requirements.
