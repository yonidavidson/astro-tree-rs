# Will Rust give me the same tree?

[Run the L1448 example in Colab](https://colab.research.google.com/github/yonidavidson/astro-tree-rs/blob/main/examples/cloud-motion.ipynb) to compare a public molecular cloud cube. For your own FITS file, run the following from the repository root. The checker keeps the data local and writes one JSON record to standard output.

```sh
python -m pip install astro-tree-rs==0.9.0
python tools/check_migration.py cube.fits --min-value 1 --min-delta 0.3 --min-npix 20
```

Match your analysis thresholds and data units. Pick an extension with `--hdu SCI` or `--hdu 1`. Use `--squeeze` only when singleton dimensions are intentional. Both trees must fit in RAM together. Try a cutout first on large cubes.

**Read the result.** A pass requires identical pixel labels (including background), ordered roots, structure IDs, child order, extrema, peak coordinates and pixel counts. A mismatch returns a nonzero exit status with the failed trial and number of different labels. Check downstream measurements separately, including any WCS conversions, masks and physical units. This test uses standard thresholds and default neighbours. Custom pruning callbacks, periodic boundaries and verbose output are outside this comparison.

**Try it in Python.** Keep preprocessing unchanged and replace the construction call for a representative input. Explicit Rust mode prevents a silent Python fallback.

```python
from astro_tree_rs import compute

tree = compute(data, min_value=1.0, min_delta=0.3, min_npix=20, backend="rust")
```

## Measurements on two public maps

| Full image | Structures | Different labels | astrodendro | Rust | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| ALMA DSHARP HD 163296 | 47 | 0 | 4.838 s | 0.0389 s | 124.5× |
| PHANGS-JWST NGC 628 | 592 | 0 | 2.475 s | 0.0200 s | 123.9× |

These are ratios of median wall times from three alternating pairs on an AMD EPYC 9V74 Linux host. Only tree construction on an in-memory array was timed. Reading FITS, comparisons, catalogs and serialization are excluded. Only 1.64% and 1.15% of pixels respectively exceeded the cutoffs. Denser maps and different hardware can give very different results.

Use the [download instructions and data credits](../validation/README.md#full-image-differential-checks), then compare with the [raw records](../validation/migration09.jsonl), including checksums and versions.

```sh
python tools/check_migration.py /tmp/alma9.fits --squeeze --min-value .0003 --min-delta .00008 --min-npix 20
python tools/check_migration.py /tmp/jwst9.fits --hdu SCI --min-value 3 --min-delta .5 --min-npix 20
```

If you find a discrepancy, [report it](https://github.com/yonidavidson/astro-tree-rs/issues) with a minimal shareable example and the parameters. Review the report for sensitive metadata before posting.
