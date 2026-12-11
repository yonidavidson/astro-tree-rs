import unittest
import numpy as np
from benchmark import check, Dendrogram, compute


class TreeTests(unittest.TestCase):
    def test_random(self):
        rng = np.random.default_rng(42)
        for i in range(100):
            shape = (8, 12) if i % 2 else (6, 5, 7)
            x = rng.normal(size=shape).astype('f4' if i % 3 else 'f8')
            if i % 4 < 2:
                x = np.round(x)
            x.flat[0] = np.nan
            params = dict(min_value=-.5, min_delta=i % 3, min_npix=i % 5)
            a = Dendrogram.compute(x, **params)
            b = compute(x, **params)
            check(a, b)
            for s in a:
                for sub in (False, True):
                    np.testing.assert_array_equal(
                        np.sort(s.values(subtree=sub)),
                        np.sort(b[s.idx].values(subtree=sub)))
