"""Rust-backed construction of astrodendro 0.3.1 trees."""
from collections.abc import Sequence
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
        and data.size and data.dtype.str[1:] in ('f4','f8','i1','u1','i2','u2','i4','u4')
        and is_independent is None and not verbose
        and (neighbours is None or isinstance(neighbours, _Periodic))
        and isinstance(min_npix, (int, np.integer)) and 0 <= min_npix <= np.iinfo(np.intp).max
        and type(min_delta) in (int, float) and np.isfinite(float(min_delta))
    )
    # Upstream subtracts in the original signed dtype. A wide range can
    # overflow its pruning comparison. Keep auto mode compatible there.
    if backend != "python" and supported and data.dtype.kind == "i":
        supported = int(data.max()) - int(data.min()) <= np.iinfo(data.dtype).max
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
                  min_npix, min_delta, data.dtype.kind == "f" and data.dtype.itemsize == 4, periodic)
    del order
    objects = {}
    labels = np.full(data.size, -1, np.int32)
    for key, pixels, children in groups:
        # Native Vec<usize> ownership transfers to NumPy. The sign bit is
        # always clear because array sizes are bounded by Py_ssize_t.
        pixels = pixels.view(np.intp)
        values = flat[pixels]
        node = Structure(np.unravel_index(pixels.min(), data.shape), values[0],
                         children=[objects[i] for i in children],
                         idx=int(pixels[0]), dendrogram=tree)
        node._indices = _Packed(pixels, data.shape)
        node._values = _Packed(values)
        node._vmin, node._vmax = values.min(), values.max()
        objects[key] = node
    tree.trunk = sorted((s for s in objects.values() if s.parent is None),
                        key=lambda s: s.idx)
    for root in tree.trunk:
        root._level = 0
    tree._structures_dict = {}
    for i, s in enumerate(sorted(objects.values(), key=lambda s: s.smallest_index)):
        s.idx = i
        tree._structures_dict[i] = s
    for node in objects.values():
        labels[node._indices.array] = node.idx
    tree.index_map = labels.reshape(data.shape)
    index = _Index(tree, {s.idx: s._indices.array for s in objects.values()})
    for s in objects.values():
        s._tree_index = index
    return tree


class _Packed(Sequence):
    """Array-backed storage for astrodendro's private pixel lists.

    Upstream peak lookup uses values.index followed by coordinate lookup.
    Pruning mutates the lists via extend. Only materialize them on mutation.
    """

    def __init__(self, array, shape=None):
        self.array = array
        self.shape = shape

    def __len__(self):
        return len(self.array)

    def __getitem__(self, i):
        item = self.array[i]
        if self.shape is None:
            return item
        if isinstance(i, slice):
            return list(zip(*np.unravel_index(item, self.shape)))
        return np.unravel_index(item, self.shape)

    def index(self, value, start=0, stop=None):
        if self.shape is not None or isinstance(self.array, list):
            return super().index(value, start, stop)
        lo, hi, _ = slice(start, stop).indices(len(self))
        hits = np.flatnonzero(self.array[lo:hi] == value)
        if not hits.size:
            raise ValueError("value not found")
        return lo + int(hits[0])

    def extend(self, items):
        if not isinstance(self.array, list):
            self.array = list(self)
            self.shape = None
        self.array.extend(items)

    def append(self, item):
        self.extend([item])


class _Index:
    """Keep each subtree contiguous without sorting background pixels."""

    def __init__(self, tree, groups):
        self._data = tree.data
        order = list(tree.all_structures)
        self.offset = {}
        self.count = {}
        self.total = {}
        pixels = []
        pos = 0
        for s in order:
            self.offset[s.idx] = pos
            self.count[s.idx] = len(groups[s.idx])
            pos += self.count[s.idx]
            pixels.append(groups[s.idx])
        for s in reversed(order):
            self.total[s.idx] = self.count[s.idx] + sum(
                self.total[c.idx] for c in s.children)
        flat = np.concatenate(pixels) if pixels else np.empty(0, dtype=np.intp)
        self.coords = np.unravel_index(flat, tree.data.shape)

    def indices(self, sid, subtree=True):
        start = self.offset[sid]
        size = (self.total if subtree else self.count)[sid]
        return tuple(c[start:start+size] for c in self.coords)

    def values(self, sid, subtree=True):
        return self._data[self.indices(sid, subtree)]



class Dendrogram(_Upstream):
    """Use the accelerated constructor with astrodendro's existing API."""

    compute = staticmethod(compute)


def as_astrodendro(compact):
    """Create an independently prunable upstream object without recomputing growth."""
    from copy import deepcopy
    tree = Dendrogram()
    tree.data = compact.data
    tree.n_dim = compact.data.ndim
    tree.params = dict(compact.params)
    tree.wcs = deepcopy(compact.wcs)
    tree.index_map = np.array(compact.index_map, dtype=np.int32, copy=True)
    tree.compute_backend = "compact"
    labels = tree.index_map.ravel()
    active = np.flatnonzero(labels >= 0)
    order = active[np.argsort(labels[active], kind="stable")]
    counts = np.bincount(labels[active], minlength=len(compact))
    if len(counts) != len(compact) or not np.all(counts):
        raise ValueError("inconsistent compact labels")
    offsets = np.cumsum(np.r_[0, counts])
    objects, groups = {}, {}
    data = tree.data.ravel()
    for i, children in compact.children.items():
        pixels = order[offsets[i]:offsets[i+1]]
        groups[i] = pixels
        values = data[pixels]
        node = Structure(np.unravel_index(pixels[0], tree.data.shape), values[0],
                         children=[objects[c] for c in children], idx=i, dendrogram=tree)
        node._indices = _Packed(pixels, tree.data.shape)
        node._values = _Packed(values)
        node._vmin, node._vmax = values.min(), values.max()
        objects[i] = node
    tree.trunk = [objects[i] for i in compact.roots]
    for item in tree.trunk:
        item._level = 0
    tree._structures_dict = {i: objects[i] for i in range(len(objects))}
    index = _Index(tree, groups)
    for node in objects.values():
        node._tree_index = index
    return tree
