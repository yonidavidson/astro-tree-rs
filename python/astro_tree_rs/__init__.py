"""Experimental accelerator for astrodendro 0.3.1."""
import numpy as np
from astrodendro import Dendrogram
from astrodendro.structure import Structure
from ._native import grow


def compute(data, min_value="min", min_delta=0, min_npix=0, *, wcs=None):
    """Build an astrodendro tree with standard face connectivity."""
    if data.ndim not in (2, 3) or not data.size:
        raise ValueError("expected a nonempty image or cube")
    if data.dtype.kind != 'f' or data.dtype.itemsize not in (4, 8):
        raise TypeError("expected float32 or float64")
    if min_value == "min":
        min_value = data[np.isfinite(data)].min() - 1
    tree = Dendrogram()
    tree.data, tree.n_dim, tree.wcs = data, data.ndim, wcs
    tree.params = dict(min_value=min_value, min_delta=min_delta, min_npix=min_npix)
    flat = data.ravel()
    keep = np.flatnonzero(flat > min_value)
    # Use upstream NumPy ordering even on equal-intensity plateaus.
    order = keep[np.argsort(flat[keep])[::-1]].astype(np.int64, copy=False)
    groups = grow(np.ascontiguousarray(flat, dtype=np.float64), order,
                  data.shape, min_npix, min_delta, data.dtype.itemsize == 4)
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
