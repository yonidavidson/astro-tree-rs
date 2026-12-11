from importlib.resources import files
from statistics import median
from time import perf_counter
import gc
import numpy as np
from astropy.io import fits
from astrodendro import Dendrogram
from astrodendro.tests.build_benchmark import BENCHMARKS
from astro_tree_rs import compute


def signature(tree):
    return ([s.idx for s in tree.trunk],
            [(s.idx, [c.idx for c in s.children], s.vmin, s.vmax,
              s.get_npix(), s.get_peak()) for s in tree])


def check(a, b):
    np.testing.assert_array_equal(a.index_map, b.index_map)
    assert signature(a) == signature(b)


def run():
    for name, params in BENCHMARKS.items():
        path = files('astrodendro')/'tests/benchmark_data'/f'{name[:2]}.fits'
        data = fits.getdata(path)
        methods = [Dendrogram.compute, compute]
        a, b = [method(data, **params) for method in methods]
        check(a, b)
        times = [[], []]
        for i in range(4):
            for j in (i % 2, 1 - i % 2):
                gc.collect()
                start = perf_counter()
                result = methods[j](data, **params)
                times[j].append(perf_counter() - start)
                del result
        old, new = map(median, times)
        print(name, len(a), round(old*1000, 2), round(new*1000, 2),
              round(old/new, 2), times, flush=True)


if __name__ == '__main__':
    run()
