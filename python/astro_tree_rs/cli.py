"""Command-line FITS to dendrogram conversion."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from . import compute, periodic_neighbours


def verify(tree, reference):
    """Check label IDs, ordered topology, extrema and peak coordinates."""
    def signature(t):
        return [(s.idx, [c.idx for c in s.children], s.vmin, s.vmax,
                 s.get_peak(), s.get_npix()) for s in t]

    if (not np.array_equal(tree.index_map, reference.index_map)
            or signature(tree) != signature(reference)):
        raise ValueError("tree differs from astrodendro, no output written")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="2D image or 3D cube in FITS format")
    parser.add_argument("output", type=Path, help="new .fits, .h5 or .hdf5 tree file")
    parser.add_argument("--hdu", type=int, default=0, help="zero-based image HDU")
    parser.add_argument("--min-value", type=float, required=True, help="exclusive cutoff")
    parser.add_argument("--min-delta", type=float, default=0)
    parser.add_argument("--min-npix", type=int, default=0)
    parser.add_argument("--periodic-axis", action="append", type=int,
                        help="repeat for each periodic NumPy axis")
    parser.add_argument("--verify", action="store_true",
                        help="also compute with astrodendro and compare before saving")
    args = parser.parse_args(argv)
    fmt = {".fits": "fits", ".h5": "hdf5", ".hdf5": "hdf5"}.get(args.output.suffix.lower())
    if not fmt:
        parser.error("expected a .fits, .h5 or .hdf5 output")
    if args.output.exists():
        parser.error("output already exists")
    if (not np.isfinite([args.min_value, args.min_delta]).all()
            or args.min_npix < 0 or args.min_delta < 0):
        parser.error("use finite thresholds and nonnegative min-npix and min-delta")
    try:
        with fits.open(args.input, memmap=False) as hdus:
            hdu = hdus[args.hdu]
            data = hdu.data
            if data is None or data.ndim not in (2, 3) or data.dtype.kind not in "iuf":
                parser.error("select a numeric 2D or 3D image with --hdu")
            axes = args.periodic_axis
            if axes and any(i < 0 or i >= data.ndim for i in axes):
                parser.error("periodic axis outside the array")
            opts = dict(min_value=args.min_value, min_delta=args.min_delta,
                        min_npix=args.min_npix, wcs=WCS(hdu.header),
                        neighbours=periodic_neighbours(axes) if axes else None)
            tree = compute(data, **opts)
            if not len(tree):
                parser.error("no structures survived the thresholds")
            if args.verify:
                verify(tree, compute(data, backend="python", **opts))
            # A hard link publishes the complete file without clobbering a
            # concurrently created destination, even though upstream overwrites.
            with TemporaryDirectory(dir=args.output.parent) as directory:
                tmp = Path(directory) / args.output.name
                tree.save_to(str(tmp), format=fmt)
                os.link(tmp, args.output)
            print(f"{tree.compute_backend} | {len(tree)} structures | "
                  f"{len(tree.leaves)} leaves | {args.output}")
    except (OSError, ValueError, IndexError, KeyError) as exc:
        parser.error(str(exc))
