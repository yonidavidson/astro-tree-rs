"""Control for the benefit of skipping the full background sort."""
from unittest.mock import patch
from benchmark import (files, fits, Dendrogram, compute, BENCHMARKS, np,
                       median, check, gc, perf_counter)
from astro_tree_rs import _Index


def sparse_index(tree):
    labels = tree.index_map.ravel()
    pixels = np.flatnonzero(labels >= 0)
    ids = labels[pixels]
    ordered = pixels[np.argsort(ids)]
    groups = dict(enumerate(np.split(ordered, np.cumsum(np.bincount(ids))[:-1])))
    index = _Index(tree, groups)
    for s in tree:
        s._tree_index = index


def run(name, data, params):
    methods = [Dendrogram.compute, compute]
    with patch.object(Dendrogram, '_index', sparse_index):
        a, b = [fn(data, **params) for fn in methods]
        check(a, b)
        times = [[], []]
        for i in range(4):
            for j in (i % 2, 1 - i % 2):
                gc.collect()
                start = perf_counter()
                result = methods[j](data, **params)
                times[j].append(perf_counter()-start)
                del result
        old, new = map(median, times)
        print(name, len(a), round(old*1000, 2), round(new*1000, 2),
              round(old/new, 2), times, flush=True)


if __name__ == '__main__':
    for name, params in BENCHMARKS.items():
        path = files('astrodendro')/'tests/benchmark_data'/f'{name[:2]}.fits'
        run(name, fits.getdata(path), params)
    from scipy.ndimage import gaussian_filter
    x = gaussian_filter(np.random.default_rng(67).normal(size=(80, 96, 96)), 1.5)
    run('synthetic', x/x.std(), dict(min_value=0.5, min_delta=1, min_npix=20))
