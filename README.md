# astro-tree-rs

Find clumps of gas in telescope data and see how they connect. Rust builds the dendrogram. Python lets you measure the size, brightness and motion of each region.

In the L1448 cloud, two clumps share a branch but differ by **649 m/s** along our line of sight. [Reproduce the measurement and change the cutoff](examples/cloud-motion.ipynb).

[Explore the live map](https://yonidavidson.github.io/astro-tree-rs/#explore) · [Watch the 72-second film](https://yonidavidson.github.io/astro-tree-rs/#film) · [User guide](guide/) · [Notebook](examples/first-tree.ipynb) · [PyPI](https://pypi.org/project/astro-tree-rs/)

[Run the L1448 comparison in Colab](https://colab.research.google.com/github/yonidavidson/astro-tree-rs/blob/main/examples/cloud-motion.ipynb) · [Check your own FITS data](guide/migration.md)

## Get started

In a Python 3.12 environment, install the package for Linux, macOS or Windows.

```sh
python -m pip install astro-tree-rs
```

Try the bundled example without downloading an observation.

```python
from importlib.resources import files
from astropy.io import fits
from astro_tree_rs import build, catalog

path = files("astrodendro") / "tests/benchmark_data/2d.fits"
tree = build(fits.getdata(path), min_value=2.5, min_npix=20)
print(len(tree))  # 37 structures
print(catalog(tree)[:5])
```

Use `build` for compact trees or [`compute`](guide/#python-compatibility) for the astrodendro API. For scientific work, check your thresholds on representative data with [`astro-tree --verify`](guide/#run-on-an-observation).

Working with uneven noise or a masked spectral cube? The [observation guide](guide/#noise-and-measurement-errors) covers local detection limits, uncertainty estimates and `SpectralCube` input.

## What got faster?

On one HI4PI cube with 10.1 million voxels, the full workflow took **0.36 s with four workers versus 10.74 s with astrodendro**. All 431 structures matched. The measurement includes reading FITS, building the tree, computing centroids and saving compressed HDF5.

These are v0.7 medians over three runs per implementation. Results depend on data density, thresholds and hardware. [See measurements, including Hubble, ALMA and JWST checks](validation/).

[Large files](guide/#larger-files) · [Physical catalogs](guide/#physical-catalogs) · [Interactive viewer](guide/#interactive-viewer) · [Release files](https://github.com/yonidavidson/astro-tree-rs/releases) · [License](LICENSE)
