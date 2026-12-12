"""Run after downloading the two samples described in validation/README.md."""
import hashlib
import json
from pathlib import Path
import sys

import astrodendro as ad
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

from astro_tree_rs import build, physical_catalog
from astro_tree_rs.cli import verify
from survey import INPUTS


for name, (filename, digest, cutoff, delta) in INPUTS.items():
    path = Path(sys.argv[1])/filename
    with path.open('rb') as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"unexpected {filename}")
    data, h = fits.getdata(path, header=True)
    w = WCS(h)
    opts = dict(min_value=cutoff, min_delta=delta, min_npix=20, wcs=w)
    tree = build(data, **opts, workers=4)
    reference = ad.Dendrogram.compute(data, **opts)
    verify(tree, reference)
    # The HI4PI axes differ slightly. Only compare quantities for which
    # the equivalent square gives the same nominal projected pixel area.
    scale = np.sqrt(abs(h['CDELT1']*h['CDELT2'])) * u.deg
    meta = dict(spatial_scale=scale)
    fields = ['flux']
    if data.ndim == 3:
        meta.update(data_unit=u.Unit(h['BUNIT']), beam_major=h['BMAJ']*u.deg,
                    beam_minor=h['BMIN']*u.deg, velocity_scale=abs(h['CDELT3'])*u.Unit(h['CUNIT3']))
        freq = h['RESTFRQ']*u.Hz
        tab = physical_catalog(tree, **meta, frequency=freq, workers=4)
        fields.append("v_rms")
        ref = ad.ppv_catalog(reference, dict(meta, wavelength=freq, vaxis=0),
                             fields=fields, verbose=False)
    else:
        meta.update(data_unit=u.MJy/u.sr)
        fields.extend(['major_sigma', 'minor_sigma', 'radius'])
        tab = physical_catalog(tree, **meta, workers=4)
        ref = ad.pp_catalog(reference, meta, fields=fields, verbose=False)
    np.testing.assert_array_equal(tab['_idx'], ref['_idx'])
    result = dict(input=name, count=len(tab), max_abs_error={})
    for k in fields:
        expected = ref[k].value
        measured = tab[k].quantity.to_value(ref[k].unit)
        np.testing.assert_allclose(measured, expected, rtol=1e-5, atol=1e-7)
        result["max_abs_error"][k] = [float(np.max(np.abs(measured-expected))), str(ref[k].unit)]
    print(json.dumps(result), flush=True)
