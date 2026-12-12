"""Command-line FITS to dendrogram conversion."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from . import build, catalog, physical_catalog, Tree


def verify(tree, reference):
    """Check label IDs, ordered topology, extrema and peak coordinates."""
    if isinstance(tree, Tree):
        if (tree.children != {s.idx: [c.idx for c in s.children] for s in reference}
                or tree.roots != [s.idx for s in reference.trunk]
                or not np.array_equal(tree.index_map, reference.index_map)
                or any(tree.heights[s.idx] != s.height for s in reference)):
            raise ValueError("compact tree differs from astrodendro, no output written")
        return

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
    parser.add_argument("--workers", type=int, default=1, help="growth, catalog and compression threads (1..64)")
    parser.add_argument("--compression", choices=["gzip", "none"], default="gzip", help="HDF5 only")
    parser.add_argument("--catalog", type=Path, help="new ECSV pixel statistics file")
    parser.add_argument("--data-unit", help="physical catalog unit, e.g. Jy/beam, MJy/sr or K")
    for name, example in [("spatial-scale", "1arcsec"), ("velocity-scale", "0.5km/s"),
                          ("beam-major", "6arcsec"), ("beam-minor", "4arcsec"),
                          ("frequency", "115GHz")]:
        parser.add_argument("--" + name, help="quantity with units, e.g. " + example)
    parser.add_argument("--scratch", type=Path, help="existing directory for disk-backed construction")
    parser.add_argument("--block-pixels", type=int, default=2_097_152)
    parser.add_argument("--tie-order", choices=["numpy", "mapped", "auto", "checked", "flat"], default="numpy",
                        help="mapped uses disk indices, auto retries ties with mapped ordering, checked rejects ties, flat can change tied merges")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 64 or args.block_pixels < 1:
        parser.error("use 1..64 workers and a positive block size")
    physical = {}
    for key in ("spatial_scale", "velocity_scale", "beam_major", "beam_minor", "frequency"):
        if getattr(args, key) is not None:
            from astropy.units import Quantity
            try:
                physical[key] = Quantity(getattr(args, key))
            except (ValueError, TypeError) as exc:
                parser.error(str(exc))
    if physical or args.data_unit is not None:
        if not (args.catalog and args.data_unit and args.spatial_scale):
            parser.error("physical measurements need --catalog, --data-unit and --spatial-scale")
        physical["data_unit"] = args.data_unit

    def measurements(tree):
        measure = physical_catalog if physical else catalog
        return measure(tree, workers=args.workers, block_pixels=args.block_pixels, **physical)

    if args.tie_order == "flat":
        import warnings
        warnings.warn("Flat ordering can differ from astrodendro for tied intensities. "
                      "Use the default numpy ordering for reference equivalence.")
    if args.catalog and (args.catalog.exists() or args.catalog.resolve() == args.output.resolve()
                         or not args.catalog.parent.is_dir()):
        parser.error("choose a distinct, new catalog file in an existing directory")
    if args.scratch and not args.scratch.is_dir():
        parser.error("--scratch needs an existing directory")
    if args.scratch and args.input.suffix.lower() in (".gz", ".bz2", ".zip", ".xz"):
        parser.error("decompress the FITS file before using --scratch")
    fmt = {".fits": "fits", ".h5": "hdf5", ".hdf5": "hdf5"}.get(args.output.suffix.lower())
    if not fmt:
        parser.error("expected a .fits, .h5 or .hdf5 output")
    if args.output.exists():
        parser.error("output already exists")
    if (not np.isfinite([args.min_value, args.min_delta]).all()
            or args.min_npix < 0 or args.min_delta < 0):
        parser.error("use finite thresholds and nonnegative min-npix and min-delta")
    try:
        with fits.open(args.input, memmap=bool(args.scratch)) as hdus:
            hdu = hdus[args.hdu]
            data = hdu.data
            if data is None or data.ndim not in (2, 3) or data.dtype.kind not in "iuf":
                parser.error("select a numeric 2D or 3D image with --hdu")
            axes = args.periodic_axis
            if axes and any(i < 0 or i >= data.ndim for i in axes):
                parser.error("periodic axis outside the array")
            opts = dict(min_value=args.min_value, min_delta=args.min_delta,
                        min_npix=args.min_npix, wcs=WCS(hdu.header))
            fallback = data.dtype.kind in "iu" and data.itemsize > 4
            if fallback or args.verify:
                from .compat import compute, periodic_neighbours
                reference_options = dict(opts, neighbours=periodic_neighbours(axes) if axes else None)
            if fallback:
                if args.scratch or args.tie_order != "numpy" or args.compression != "gzip":
                    parser.error("disk mode, flat ties and compression options require float or up to 32-bit integer data")
                tree = compute(data, **reference_options)
                if not len(tree):
                    parser.error("no structures survived the thresholds")
                if args.catalog:
                    table = measurements(tree)
                with TemporaryDirectory(dir=args.output.parent) as directory:
                    tmp = Path(directory) / args.output.name
                    tree.save_to(str(tmp), format=fmt)
                    os.link(tmp, args.output)
                if args.catalog:
                    table.write(args.catalog, format="ascii.ecsv")
                print(f"python | {len(tree)} structures | {len(tree.leaves)} leaves | {args.output}")
                return
            with TemporaryDirectory(dir=args.scratch) as directory:
                tree = build(data, **opts, periodic_axes=axes or (),
                             scratch=directory if args.scratch else None,
                             workers=args.workers, tie_order=args.tie_order, block_pixels=args.block_pixels)
                try:
                    if not len(tree):
                        parser.error("no structures survived the thresholds")
                    if args.verify:
                        verify(tree, compute(data, backend="python", **reference_options))
                    if args.catalog:
                        table = measurements(tree)
                    tree.save_to(args.output, workers=args.workers, compression=args.compression)
                    if args.catalog:
                        table.write(args.catalog, format="ascii.ecsv")
                    print(f"rust | {len(tree)} structures | {len(tree.leaf_ids)} leaves | {args.output}")
                finally:
                    del tree
    except (OSError, ValueError, IndexError, KeyError) as exc:
        parser.error(str(exc))
