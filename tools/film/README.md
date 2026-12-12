# Where does one cloud end?

A 72-second film about the AI-assisted port of astronomical dendrogram
construction to Rust. The particle views use two public radio observations.
Two dimensions represent position on the sky and the third represents
spectral velocity. Neither depth nor color represents an optical view of
the cloud. The stars, lighting and flowing code particles are decorative.

* [L1448 ¹³CO](https://github.com/astropy/astropy-data/tree/gh-pages/l1448)
  supplies the opening, the velocity detail and the tree. The detail uses
  a smoothed maximum projection of a cutout. Peaks 84 and 121 belong to
  branch 55. The largest tree contains 65 leaves. The cutoff experiment
  uses all roots, a minimum delta of 0.3 and a 20-pixel minimum. The three
  intensity thresholds are illustrative. The two profiles sum leaf
  intensity by channel, each normalized to its own maximum. The optical
  velocity axis in the FITS header gives centroids of 4.163 and 4.812
  km/s. See the [interactive calculation](../../examples/cloud-motion.ipynb).
  The benchmark clock compresses 10.74 measured seconds into 10.5 seconds.
* [HI4PI](https://doi.org/10.1051/0004-6361/201629178) supplies the second
  cube and projected structure centers. The clock animates the
  [measured workflow medians](../../validation/end_to_end07.jsonl) from
  v0.7 with four workers and astrodendro 0.3.1. It includes FITS input,
  construction, an in-memory centroid catalog and compressed HDF5 output.
  The speedup applies to this field and workflow. The AI assisted the
  software port. It does not classify the clouds.
* The synthetic narrator uses the stock af_heart voice from
  [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)
  through [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx).
  The score and sound effects are synthesized in sound.py.

## Render locally

Use Linux with Python 3.12, FFmpeg with libx264 and Liberation fonts.
Run from the repository root. The last two commands replace the caption
track, poster and movie in docs. Source observations, model files and
intermediate WAVs stay in a temporary folder.

```sh
export KOKORO_DIR="$(mktemp -d)"
export DATA_DIR="$KOKORO_DIR"
python -m venv "$KOKORO_DIR/env"
. "$KOKORO_DIR/env/bin/activate"
python -m pip install astro-tree-rs==0.7.0 scipy pillow soundfile kokoro-onnx==0.6.1
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  curl -fL "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f" -o "$KOKORO_DIR/$f"
done
curl -fL https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/l1448/l1448_13co.fits -o "$DATA_DIR/l1448.fits"
curl -fL https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/tutorials/FITS-cubes/reduced_TAN_C14.fits -o "$DATA_DIR/reduced_TAN_C14.fits"
python tools/film/narrate.py
python tools/film/sound.py
OPENBLAS_NUM_THREADS=1 python tools/film/render.py
```
