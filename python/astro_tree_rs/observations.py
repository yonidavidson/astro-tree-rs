"""Noise-aware detection and conditional measurement errors for compact trees."""
from dataclasses import replace
import numpy as np
from .engine import build, catalog


def _noise(rms, shape):
    if np.ma.isMaskedArray(rms) or hasattr(rms, "unit"):
        raise TypeError("use numerical RMS in the same units as the data")
    a = np.asarray(rms, dtype=np.float64)
    if np.any(~np.isfinite(a)) or np.any(a <= 0):
        raise ValueError("RMS must be finite and positive")
    return np.broadcast_to(a, shape)


def build_snr(data, rms, min_snr, **options):
    """Build a dimensionless signal-to-noise tree. Contrast is also in sigma.

    Use uncertainty_catalog(..., data=original) for intensity measurements.
    Supply a scalar, a spatial map or a broadcastable array of RMS values.
    """
    if np.ma.isMaskedArray(data) or hasattr(data, "unit"):
        raise TypeError("use numeric intensities with NaN for masked pixels")
    a = np.asarray(data)
    if a.dtype.kind not in "fiu":
        raise TypeError("expected a real numeric array")
    tree = build(a / _noise(rms, a.shape), min_snr, **options)
    tree.is_snr = True
    return tree


def uncertainty_catalog(tree, rms, *, data=None, workers=1, block_pixels=2097152):
    """Propagate independent noise for fixed membership, without axis wrapping.

    The returned intensity_sum_err is a standard deviation. Coordinate
    errors are first-order standard deviations in pixels. Noise correlations,
    calibration, background fitting and segmentation uncertainty are excluded.
    For signed weights, zero-sum centroids and their errors are undefined.
    """
    if tree.is_snr and data is None:
        raise ValueError("pass original intensities as data= for a signal-to-noise tree")
    data = tree.data if data is None else data
    if np.ma.isMaskedArray(data) or hasattr(data, "unit"):
        raise TypeError("provide numeric intensities")
    x = np.asarray(data)
    if x.shape != tree.data.shape or x.dtype.kind not in "iuf":
        raise ValueError("expected intensities matching tree shape")
    sigma = _noise(rms, x.shape)
    opts = dict(wrap=False, workers=workers, block_pixels=block_pixels)
    result = catalog(replace(tree, data=x), **opts)
    if not np.isfinite(result["intensity_sum"]).all():
        raise ValueError("invalid intensity on selected pixels")
    # Compute noise-weighted central moments using the same Rust reduction.
    # Square the original map before broadcasting to avoid a full cube copy.
    variance = np.square(np.asarray(rms, dtype=np.float64))
    if not np.isfinite(variance).all() or (variance == 0).any():
        raise ValueError("RMS squared out of range")
    noise = catalog(replace(tree, data=np.broadcast_to(variance, sigma.shape)), **opts)
    err = np.sqrt(np.asarray(noise["intensity_sum"]))
    result["intensity_sum_err"] = err
    total = np.abs(np.asarray(result["intensity_sum"]))
    for axis in ("x", "y", "v")[:x.ndim]:
        cen = axis + "_cen"
        width = np.hypot(noise[axis + "_sigma"], noise[cen] - result[cen])
        result[cen + "_err"] = np.divide(err*width, total,
            out=np.full(len(total), np.nan), where=total != 0)
    return result


def build_cube(cube, min_value, min_delta=0, min_npix=0, **options):
    """Read a SpectralCube in channel, row, column order and preserve its mask and WCS.

    Quantity thresholds are converted to the cube's brightness unit. This
    adapter materializes the cube. For larger observations use build on FITS.
    """
    from spectral_cube import SpectralCube
    if not isinstance(cube, SpectralCube):
        raise TypeError("expected a spectral_cube.SpectralCube")
    def level(x):
        return float(x.to_value(cube.unit) if hasattr(x, "to_value") else x)
    data = cube.with_fill_value(np.nan).filled_data[:].value
    return build(np.ascontiguousarray(data), level(min_value), level(min_delta),
                 min_npix, wcs=cube.wcs, **options)
