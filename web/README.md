# Rebuild the L1448 example

The interactive map uses the [Astropy L1448 ¹³CO tutorial](https://github.com/astropy/astropy-data/tree/gh-pages/l1448).
The science example and coordinate calibration are in the
[notebook](../examples/cloud-motion.ipynb). Run from the project root
with Rust, Python with Astropy and NumPy, and Node installed.

```sh
rustup target add wasm32-unknown-unknown
curl -fL https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/l1448/l1448_13co.fits -o /tmp/l1448.fits
python tools/browser_data.py /tmp/l1448.fits
node tools/check_browser.mjs
python -m http.server -d docs 3000
```

The build verifies the source checksum and pre-sorts only samples brighter
than 1.0. The WebAssembly module includes the sparse position and intensity
pairs. The map file stores a quantized maximum projection for display.
Neither output contains a precomputed tree. Changing either slider runs
the shared `src/tree.rs` in the visitor's browser. Compare with Python
using `build(cube, cutoff, .3, minimum_size, tie_order="flat")`.
Selecting a ring reports the peak brightness and an intensity-weighted
velocity centroid over that leaf. The connected view includes all
descendants of the selected leaf's root. Peak IDs can change with the cutoff.
