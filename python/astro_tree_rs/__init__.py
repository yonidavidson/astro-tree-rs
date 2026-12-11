"""Rust-backed construction of astrodendro 0.3.1 trees."""
from operator import index as integer
import numpy as np
from astrodendro import Dendrogram as _Upstream, periodic_neighbours as _periodic
from astrodendro.structure import Structure
from ._native import grow

_reference = _Upstream.compute


class _Periodic:
    def __init__(self, axes):
        self.axes = tuple(integer(a) for a in np.atleast_1d(axes))
        self.callback = _periodic(self.axes) if self.axes else _Upstream.neighbours

    def __call__(self, tree, idx):
        return self.callback(tree, idx)


def periodic_neighbours(axes):
    """Wrap one or more array axes at the image edges."""
    return _Periodic(axes)


def compute(data, min_value="min", min_delta=0, min_npix=0,
            is_independent=None, verbose=False, neighbours=None, wcs=None,
            *, backend="auto"):
    """Construct a tree. Use backend='rust' to prohibit Python fallback.

    Custom callbacks, verbose progress, unusual dtypes and dimensions use
    astrodendro in auto mode. Inspect tree.compute_backend after construction.
    """
    if backend not in ("auto", "rust", "python"):
        raise ValueError("backend must be auto, rust or python")
    supported = (
        type(data) in (np.ndarray, np.memmap) and data.ndim in (2, 3)
        and data.size and data.dtype.kind == 'f' and data.dtype.itemsize in (4, 8)
        and is_independent is None and not verbose
        and (neighbours is None or isinstance(neighbours, _Periodic))
        and isinstance(min_npix, (int, np.integer)) and 0 <= min_npix <= np.iinfo(np.intp).max
        and type(min_delta) in (int, float) and np.isfinite(float(min_delta))
    )
    if backend == "python" or not supported:
        if backend == "rust":
            raise ValueError("unsupported Rust input or options, use backend='auto'")
        tree = _reference(data, min_value, min_delta, min_npix, is_independent,
                          verbose, neighbours, wcs)
        tree.compute_backend = "python"
        return tree

    periodic = [False] * data.ndim
    if neighbours is not None:
        for axis in neighbours.axes:
            periodic[axis] = True
    if min_value == "min":
        min_value = np.min(data[np.isfinite(data)]) - 1
    tree = Dendrogram()
    tree.compute_backend = "rust"
    tree.data, tree.n_dim, tree.wcs = data, data.ndim, wcs
    tree.params = dict(min_value=min_value, min_delta=min_delta, min_npix=min_npix)
    flat = data.ravel()
    keep = np.flatnonzero(flat > min_value)
    # Match NumPy's tie ordering. Only convert selected samples to float64.
    order = keep[np.argsort(flat[keep])[::-1]].astype(np.int64, copy=False)
    del keep
    groups = grow(np.asarray(flat[order], dtype=np.float64), order, data.shape,
                  min_npix, min_delta, data.dtype.itemsize == 4, periodic)
    del order
    objects = {}
    labels = np.full(data.size, -1, np.int32)
    for key, pixels, children in groups:
        coords = list(zip(*np.unravel_index(pixels, data.shape)))
        objects[key] = Structure(coords, list(flat[pixels]),
                                 children=[objects[i] for i in children],
                                 idx=pixels[0], dendrogram=tree)
    tree.trunk = sorted((s for s in objects.values() if s.parent is None),
                        key=lambda s: s.idx)
    for root in tree.trunk:
        root._level = 0
    tree._structures_dict = {}
    for i, s in enumerate(sorted(objects.values(), key=lambda s: s.smallest_index)):
        s.idx = i
        tree._structures_dict[i] = s
    for key, pixels, _ in groups:
        labels[pixels] = objects[key].idx
    tree.index_map = labels.reshape(data.shape)
    index = _Index(tree, {objects[k].idx: p for k, p, _ in groups})
    for s in objects.values():
        s._tree_index = index
    return tree


class _Index:
    """Keep each subtree contiguous without sorting background pixels."""

    def __init__(self, tree, groups):
        self._data = tree.data
        order = list(tree.all_structures)
        self.offset = {}
        self.count = {}
        self.total = {}
        pixels = []
        for s in order:
            self.offset[s.idx] = len(pixels)
            self.count[s.idx] = len(groups[s.idx])
            pixels.extend(groups[s.idx])
        for s in reversed(order):
            self.total[s.idx] = self.count[s.idx] + sum(
                self.total[c.idx] for c in s.children)
        self.coords = np.unravel_index(np.asarray(pixels, dtype=np.intp),
                                       tree.data.shape)

    def indices(self, sid, subtree=True):
        start = self.offset[sid]
        size = (self.total if subtree else self.count)[sid]
        return tuple(c[start:start+size] for c in self.coords)

    def values(self, sid, subtree=True):
        return self._data[self.indices(sid, subtree)]



class Dendrogram(_Upstream):
    """Use the accelerated constructor with astrodendro's existing API."""

    compute = staticmethod(compute)
