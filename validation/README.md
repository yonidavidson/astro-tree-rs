# Observational validation

The [HI4PI](https://doi.org/10.1051/0004-6361/201629178) neutral hydrogen
cube and Herschel 350 µm map are public tutorial products hosted by
[Astropy](https://github.com/astropy/astropy-data/tree/gh-pages/tutorials/FITS-cubes).
These are individual fields. No full-sky survey was processed. No input
observations are redistributed here.

## Reproduce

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

## What the measurements cover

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
  Median wall time fell from 10.604 s to 1.589 s. The HDF5 writer now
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
