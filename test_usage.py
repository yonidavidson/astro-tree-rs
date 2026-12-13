import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stderr
from io import StringIO

import numpy as np
import astropy.units as u
from astropy.io import fits
from astropy.wcs import WCS
import astrodendro as upstream
from astrodendro.pruning import min_peak
from astro_tree_rs import compute, Dendrogram, periodic_neighbours
from astro_tree_rs.cli import main, verify


class Usage(unittest.TestCase):
    def test_periodic(self):
        rng = np.random.default_rng(10)
        for shape in [(12, 9), (1, 7), (5, 4, 3), (7, 2, 8)]:
            x = rng.normal(size=shape).astype(">f4")
            for axes in ([0], [-1], list(range(len(shape)))):
                a = compute(x, 0, neighbours=periodic_neighbours(axes), backend="rust")
                b = upstream.Dendrogram.compute(x, 0, neighbours=upstream.periodic_neighbours(axes))
                verify(a, b)

    def test_dispatch(self):
        x = np.arange(16.).reshape(4, 4)
        self.assertEqual(Dendrogram.compute(x).compute_backend, "rust")
        for data, opts in [(x, dict(is_independent=min_peak(9))),
                           (x, dict(neighbours=upstream.periodic_neighbours(1))),
                           (x.astype(int), {}), (x.ravel(), {})]:
            tree = compute(data, **opts)
            self.assertEqual(tree.compute_backend, "python")
            verify(tree, upstream.Dendrogram.compute(data, **opts))
            with self.assertRaises(ValueError):
                compute(data, backend="rust", **opts)
        self.assertEqual(len(compute(x, 20)), 0)

    def test_roundtrip(self):
        with TemporaryDirectory() as directory:
            w = WCS(naxis=2)
            w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
            w.wcs.crval = [10, -20]
            data = np.random.default_rng(8).normal(size=(27, 25)).astype("f4")
            source = Path(directory)/"image.fits"
            fits.writeto(source, data, w.to_header())
            expected = upstream.Dendrogram.compute(data, 0, min_npix=5)
            for ext in ("fits", "h5"):
                out = Path(directory)/("tree."+ext)
                args = [str(source), str(out), "--min-value", "0", "--min-npix", "5", "--verify"]
                main(args)
                # Windows cannot remove an open FITS memory map on cleanup.
                with fits.conf.set_temp("use_memmap", False):
                    restored = Dendrogram.load_from(str(out))
                np.testing.assert_array_equal(restored.index_map, expected.index_map)
                np.testing.assert_allclose(restored.wcs.wcs.crval, w.wcs.crval)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    main(args)

    def test_pruning_packed_arrays(self):
        data = np.random.default_rng(14).normal(size=(40, 45))
        tree = compute(data, 0, backend="rust")
        tree.prune(min_npix=6)
        reference = upstream.Dendrogram.compute(data, 0)
        reference.prune(min_npix=6)
        verify(tree, reference)
        for s in tree:
            np.testing.assert_array_equal(np.sort(s.values()), np.sort(reference[s.idx].values()))

    def test_catalog(self):
        rng = np.random.default_rng(5)
        for shape, catalog in [((32, 32), upstream.pp_catalog),
                               ((10, 11, 12), upstream.ppv_catalog)]:
            x = rng.normal(size=shape)
            tables = [catalog(compute(x, 0, min_npix=8, backend=b),
                              {"data_unit": u.Jy}, fields=["x_cen", "y_cen"],
                              verbose=False) for b in ("python", "rust")]
            for name in tables[0].colnames:
                np.testing.assert_allclose(tables[0][name], tables[1][name], atol=1e-10)


def test_migration_checks_all_trials(monkeypatch):
    from tools import check_migration as checker
    import numpy as np
    data = np.arange(25, dtype=float).reshape(5, 5)
    params = dict(min_value=3., min_delta=0., min_npix=1)
    result = checker.compare(data, params, repeats=2)
    assert result["passed"] and result["different_labels"] == 0
    assert all(len(samples) == 2 for samples in result["seconds"].values())
    original = checker.compute

    def incorrect(*args, **kwargs):
        tree = original(*args, **kwargs)
        tree.index_map[0, 0] = 0
        return tree

    monkeypatch.setattr(checker, "compute", incorrect)
    result = checker.compare(data, params)
    assert not result["passed"] and result["different_labels"] == 1
    assert "median_speedup" not in result
