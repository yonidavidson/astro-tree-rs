"""Physical measurements for square spatial pixels and optional spectral channels."""
import numpy as np
from .engine import catalog


def physical_catalog(tree, *, data_unit, spatial_scale, velocity_scale=None,
                     beam_major=None, beam_minor=None, frequency=None,
                     workers=1, block_pixels=2097152, wrap=True, world=True):
    """Keep pixel columns and append angular sizes, WCS coordinates and flux.

    Supply Astropy quantities for all scales, Gaussian beam FWHMs and frequency.
    Flux sums all voxels in Jy. Integrated flux additionally includes channel width.
    """
    import astropy.units as u

    def positive(value, unit, name):
        if not isinstance(value, u.Quantity) or not value.isscalar:
            raise ValueError(f"{name} needs a scalar Astropy quantity")
        number = value.to_value(unit)
        if not np.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be positive and finite")
        return value

    scale = positive(spatial_scale, u.arcsec, "spatial_scale")
    if velocity_scale is not None:
        if tree.data.ndim != 3:
            raise ValueError("velocity_scale requires a cube")
        positive(velocity_scale, u.km/u.s, "velocity_scale")
    unit = u.Unit(data_unit)
    if unit.is_equivalent(u.Jy):
        factor = (1 * unit).to(u.Jy)
    elif unit.is_equivalent(u.Jy/u.sr):
        factor = (unit * scale**2).to(u.Jy)
    elif unit.is_equivalent(u.Jy/u.beam):
        major = positive(beam_major, u.arcsec, "beam_major")
        minor = positive(beam_minor, u.arcsec, "beam_minor")
        # Same rounded Gaussian area convention as astrodendro 0.3.1.
        factor = (unit * u.beam * scale**2 / (1.1331 * major * minor)).to(u.Jy)
    elif unit.is_equivalent(u.K):
        positive(frequency, u.Hz, "frequency")
        brightness = (1 * unit).to(u.Jy/u.sr, equivalencies=u.brightness_temperature(frequency))
        factor = (brightness * scale**2).to(u.Jy)
    else:
        raise ValueError("expected Jy, Jy/sr, Jy/beam, K or equivalent units")

    t = catalog(tree, workers=workers, block_pixels=block_pixels, wrap=wrap)
    t["intensity_sum"].unit = unit
    t["flux"] = t["intensity_sum"].value * factor
    xx, yy = t["x_sigma"].value**2, t["y_sigma"].value**2
    xy = t["xy_cov"].value
    gap = np.hypot(xx-yy, 2*xy)
    upper, lower = (xx+yy+gap)/2, (xx+yy-gap)/2
    lower = np.where(lower < -1e-10*np.maximum(1, upper), np.nan, np.maximum(lower, 0))
    t["major_sigma"] = np.sqrt(upper) * scale
    t["minor_sigma"] = np.sqrt(lower) * scale
    t["radius"] = (upper*lower)**.25 * scale
    t["angle_from_x"] = np.where(gap == 0, np.nan, np.degrees(np.arctan2(2*xy, xx-yy))/2) * u.deg
    if velocity_scale is not None:
        t["v_rms"] = t["v_sigma"].value * velocity_scale
        t["integrated_flux"] = t["flux"].quantity * velocity_scale
    if world and tree.wcs is not None and len(t):
        w = tree.wcs
        if w.pixel_n_dim != tree.data.ndim:
            raise ValueError("WCS dimensions differ from the data")
        names = ["x_cen", "y_cen", "v_cen"][:tree.data.ndim]
        coords = np.column_stack([t[k] for k in names])
        # Wrapped centroids may lie beyond the last pixel.
        centers = w.all_pix2world(coords % tree.data.shape[::-1] if wrap else coords, 0)
        for i, (ctype, label) in enumerate(zip(w.wcs.ctype, w.world_axis_units)):
            name = f"world_{i}"
            t[name] = centers[:, i] * u.Unit(label)
            t[name].description = ctype
            t.meta[f"CTYPE{i+1}"] = ctype
    return t
