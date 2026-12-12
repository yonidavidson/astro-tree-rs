import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import astrodendro as ad
import astropy.units as u
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
import numpy as np
import pytest

from astro_tree_rs import build, catalog, load, save
from astro_tree_rs.cli import main, verify
from astro_tree_rs.storage import _parse


def test_differential():
    rng = np.random.default_rng(901)
    for case in range(int(os.getenv("ASTRO_TREE_CASES", "1000"))):
        shape = tuple(rng.integers(1, 9, size=2+case%2))
        x = rng.normal(size=shape).astype(["f4", "f8", ">f4", ">f8"][case%4])
        if case % 3 == 0:
            x[:] = x.round(1)
        if case % 5 == 0:
            x = x[::-1]
        if case % 7 == 0:
            x.flat[0] = np.nan
        axes = [i for i in range(x.ndim) if rng.random() < .45]
        params = dict(min_value=-.5, min_delta=(case%4)*.1, min_npix=case%6)
        reference = ad.Dendrogram.compute(x, **params, neighbours=ad.periodic_neighbours(axes) if axes else None)
        actual = build(x, **params, periodic_axes=axes)
        verify(actual, reference)
        assert actual.to_newick() == reference.to_newick()


@pytest.mark.parametrize("dtype", ["f4", ">f8"])
@pytest.mark.parametrize("ties", ["numpy", "flat"])
def test_external(tmp_path, dtype, ties):
    x = np.random.default_rng(7).integers(0, 5, size=(7, 11, 13)).astype(dtype)
    opts = dict(min_value=0., min_npix=3, tie_order=ties, periodic_axes=[-1, 0])
    ram = build(x, **opts)
    disk = build(x, **opts, scratch=tmp_path, block_pixels=73)
    assert isinstance(disk.index_map, np.memmap)
    np.testing.assert_array_equal(ram.index_map, disk.index_map)
    assert disk.to_newick() == ram.to_newick()
    with pytest.raises(FileExistsError):
        build(x, 0, scratch=tmp_path)
    del disk
    assert [f.name for f in tmp_path.iterdir()] == ["labels.i32"]


@pytest.mark.parametrize("shape", [(410, 361), (25, 85, 80)])
def test_moments(shape):
    rng = np.random.default_rng(84)
    data = rng.uniform(1, 2, size=shape).astype('f4')
    data[:, 5:10] = np.nan
    t = build(data, 0., min_npix=300, min_delta=.35)
    serial = catalog(t, workers=1)
    threaded = catalog(t, workers=3)
    tiled = catalog(t, block_pixels=7300)
    for col in serial.colnames:
        for b in (threaded, tiled):
            np.testing.assert_allclose(b[col], serial[col], atol=1e-7)
    for i in t.leaf_ids[:10]:
        coords = np.where(t.index_map == i)
        w = data[coords].astype(float)
        assert serial['npix'][i] == len(w)
        for axis, name in zip(coords[::-1], ('x', 'y', 'v')):
            shifted = np.where(axis < shape[-1-'xyv'.index(name)]/2,
                               axis+shape[-1-'xyv'.index(name)], axis)
            if np.ptp(shifted) < np.ptp(axis):
                axis = shifted
            center = np.average(axis, weights=w)
            assert serial[name+'_cen'][i] == pytest.approx(center)
            assert serial[name+'_sigma'][i] == pytest.approx(
                np.sqrt(np.average((axis-center)**2, weights=w)), abs=1e-7)


def test_catalog_wrapped_branches():
    data = np.random.default_rng(33).uniform(size=(18, 23, 31))
    opts = dict(min_value=.45, min_npix=7)
    ref = ad.Dendrogram.compute(data, **opts, neighbours=ad.periodic_neighbours(2))
    a = catalog(build(data, **opts, periodic_axes=[2]))
    fields = ['x_cen', 'y_cen', 'v_cen']
    b = ad.ppv_catalog(ref, {'data_unit':u.K,'vaxis':0}, fields=fields, verbose=False)
    for field in fields:
        np.testing.assert_allclose(a[field], b[field], atol=1e-8, rtol=0)


@pytest.mark.parametrize("suffix,compression", [(".fits","gzip"),(".h5","gzip"),(".hdf5","none")])
def test_files(tmp_path, suffix, compression):
    rng = np.random.default_rng(23)
    data = rng.normal(size=(27, 83, 105)).astype(">f8")
    data[3, :, :] = np.nan
    data[6:10, 8:14, 7:19] += 9
    wcs = WCS(naxis=3)
    wcs.wcs.crval = [1., 2., 3.]
    tree = build(data, 3., min_npix=4, wcs=wcs)
    output = tmp_path/('tree'+suffix)
    save(tree, output, workers=3, compression=compression)
    with pytest.raises(FileExistsError):
        save(tree, output)
    with fits.conf.set_temp('use_memmap', False):
        for other in (load(output), ad.Dendrogram.load_from(output)):
            np.testing.assert_array_equal(other.index_map, tree.index_map)
            np.testing.assert_array_equal(other.data, tree.data)
            np.testing.assert_allclose(other.wcs.wcs.crval, wcs.wcs.crval)
            assert other.to_newick() == tree.to_newick()


def test_cli(tmp_path):
    data = np.random.default_rng(44).normal(size=(22,35)).astype('f4')
    src, dst, tab = [tmp_path/n for n in ('input.fits', 'out.h5','out.ecsv')]
    fits.writeto(src, data)
    main([str(src), str(dst), '--catalog', str(tab), '--min-value', '0.2',
          '--workers', '2', '--verify', '--scratch', str(tmp_path), '--block-pixels', '113'])
    assert len(Table.read(tab)) == len(load(dst))


def test_independent():
    subprocess.run([sys.executable, '-c', """
import sys
sys.modules['astrodendro'] = None
from astro_tree_rs import build, catalog, load
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
with TemporaryDirectory() as directory:
    path = Path(directory)/'tree.h5'
    t = build(np.array([[0., 2., 1., 4.]]), 0)
    t.save_to(path)
    assert len(catalog(load(path))) == 3
"""], check=True)


def test_empty_and_invalid(tmp_path):
    tree = build(np.zeros((2,3)), 1)
    assert len(tree) == len(catalog(tree)) == 0
    with pytest.raises(ValueError):
        save(tree, tmp_path/"empty.fits")
    for text in ('', '(0:3,0:2);', '(1:3);', '(0:1,);', '(0:inf);', '((0:1);'):
        with pytest.raises(ValueError):
            _parse(text)
    with pytest.raises(ValueError):
        build(np.array([[np.inf]]), 0)
    with pytest.raises(ValueError):
        catalog(tree, workers=0)
