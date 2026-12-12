import astrodendro as ad
import astropy.units as u
from astropy.wcs import WCS
import numpy as np
import pytest

from astro_tree_rs import build, physical_catalog, catalog
from astro_tree_rs.cli import verify


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_plateau(tmp_path, dtype):
    rng = np.random.default_rng(514)
    for i in range(12):
        data = rng.integers(-1, 4, (7, 8, 13) if i % 2 else (19, 21)).astype(dtype)
        data.flat[::19] = np.nan
        data.flat[1::27] = -0.
        opts = dict(min_value=-.5, min_npix=i%6, min_delta=i%3)
        axes = [0] if i%3 else []
        ref = ad.Dendrogram.compute(data, **opts, neighbours=ad.periodic_neighbours(axes) if axes else None)
        for block in [31, 201]:
            folder = tmp_path/f"{i}-{block}"
            folder.mkdir()
            disk = build(data, **opts, periodic_axes=axes, scratch=folder, workers=4, block_pixels=block)
            verify(disk, ref)
            assert disk.to_newick() == ref.to_newick()
            del disk


def test_multiworker_labels():
    data = np.random.default_rng(32).integers(0, 10, (1024, 1024)).astype("f4")
    opts = dict(min_value=6, min_npix=7)
    a, b = (build(data, **opts, workers=w) for w in [1, 4])
    np.testing.assert_array_equal(a.index_map, b.index_map)
    assert a.to_newick() == b.to_newick()


@pytest.mark.parametrize('unit', [u.Jy, u.MJy/u.sr, u.mJy/u.beam, u.K])
def test_flux(unit):
    x = np.random.default_rng(5).uniform(size=(12, 16, 19))
    opts = dict(min_value=.45, min_delta=.1, min_npix=8)
    meta = dict(data_unit=unit, spatial_scale=2*u.arcsec, velocity_scale=.25*u.km/u.s,
                beam_major=7*u.arcsec, beam_minor=4*u.arcsec)
    t = physical_catalog(build(x, **opts), frequency=115*u.GHz, **meta)
    fields = ['flux','major_sigma','minor_sigma','radius','v_rms']
    ref = ad.ppv_catalog(ad.Dendrogram.compute(x, **opts),
                         dict(meta, wavelength=115*u.GHz, vaxis=0), fields=fields, verbose=False)
    assert len(t) > 1
    for k in fields:
        np.testing.assert_allclose(t[k].quantity.to_value(ref[k].unit), ref[k].value, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(t['integrated_flux'].value, t['flux'].value*.25)


def test_world_and_covariance():
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [22, -11]
    w.wcs.cdelt = [-1/3600, 1/3600]
    a = np.eye(6) + 1
    tree = build(a, 0, min_npix=10, wcs=w)
    t = physical_catalog(tree, data_unit=u.Jy, spatial_scale=1*u.arcsec)
    np.testing.assert_allclose(t['angle_from_x'], 45)
    np.testing.assert_allclose([t['world_0'][0],t['world_1'][0]], w.all_pix2world([[2.5,2.5]],0)[0])
    assert t['world_0'].unit == u.deg
    with pytest.raises(ValueError, match="beam_major"):
        physical_catalog(tree, data_unit=u.Jy/u.beam, spatial_scale=1*u.arcsec)
    with pytest.raises(ValueError, match="frequency"):
        physical_catalog(tree, data_unit=u.K, spatial_scale=1*u.arcsec)


def test_wrapped_cross_term():
    x = np.zeros((8, 9))
    x[np.ix_([7,0], [8,0])] = [[1,2],[3,4]]
    tree = build(x, 0, periodic_axes=[0,1])
    tab = catalog(tree, block_pixels=11)
    expected = np.cov([[8,9,8,9], [7,7,8,8]], aweights=[1,2,3,4], ddof=0)
    assert tab['xy_cov'][0] == pytest.approx(expected[0,1])


def test_viewer():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import MouseEvent
    from astro_tree_rs import view
    x = np.array([[[2.,1.,3.], [0.,0.,0.]], [[4.,1.,5.], [0.,0.,0.]]])
    fig = view(build(x, 0), channel=0)
    sky = fig.axes[0]
    fig.canvas.draw()
    px, py = sky.transData.transform((0,0))
    for name, button, step in [('button_press_event',1,0), ('scroll_event','up',1)]:
        event = MouseEvent(name, fig.canvas, px, py, button=button, step=step)
        fig.canvas.callbacks.process(name, event)
    assert "Channel 1" in sky.get_title()
    assert sky.images[1].get_alpha()[0,0] > 0
    plt.close(fig)


def test_physical_cli(tmp_path):
    from astropy.io import fits
    from astropy.table import Table
    from astro_tree_rs.cli import main
    source, dst, path = [tmp_path/name for name in ("sky.fits", "tree.h5", "sky.ecsv")]
    fits.writeto(source, np.ones((5, 6, 7)))
    args = [str(source), str(dst), "--catalog", str(path), "--min-value", "0",
            "--data-unit", "Jy/beam", "--spatial-scale", "1arcsec", "--velocity-scale", "1km/s"]
    with pytest.raises(SystemExit):
        main(args)
    assert not dst.exists() and not path.exists()
    main(args + ["--beam-major", "4arcsec", "--beam-minor", "2arcsec"])
    t = Table.read(path)
    assert t["integrated_flux"].unit == u.Jy*u.km/u.s
    assert t["flux"][0] == pytest.approx(210/(1.1331*8))
