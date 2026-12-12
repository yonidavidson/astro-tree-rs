"""Compact dendrograms. No astrodendro import is required for this API."""
from dataclasses import dataclass
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import _native


@dataclass
class Tree:
    """Child-first hierarchy with labels in array order. Heights are merge levels."""
    data: np.ndarray
    index_map: np.ndarray
    children: dict
    heights: dict
    roots: list
    params: dict
    wcs: object = None

    def __len__(self):
        return len(self.children)

    @property
    def leaf_ids(self):
        return sorted(i for i, children in self.children.items() if not children)

    def save_to(self, path, **options):
        save(self, path, **options)

    def to_newick(self):
        # Emit tokens iteratively, including for very deep, unbalanced trees.
        tokens = []
        stack = [");"]
        def push(ids):
            for i in reversed(ids):
                stack.extend([i, ","])
            if ids:
                stack.pop()
        push(self.roots)
        tokens.append("(")
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                tokens.append(item)
                continue
            suffix = f"{item}:{self.heights[item]:.3f}"
            if self.children[item]:
                tokens.append("(")
                stack.append(")" + suffix)
                push(self.children[item])
            else:
                tokens.append(suffix)
        return "".join(tokens)


def _numpy_run(flat, threshold, directory, block):
    """Preserve the exact native-dtype NumPy permutation across all slabs."""
    positions = Path(directory) / 'selected'
    samples = Path(directory) / 'samples'
    dtype = flat.dtype.newbyteorder('=')
    with positions.open('wb') as fp, samples.open('wb') as fv:
        for start in range(0, flat.size, block):
            x = flat[start:start+block]
            chosen = np.flatnonzero(x > threshold)
            values = x[chosen]
            if not np.isfinite(values).all():
                raise ValueError("selected intensities must be finite")
            (chosen + start).astype(np.int64, copy=False).tofile(fp)
            values.astype(dtype, copy=False).tofile(fv)
    if not positions.stat().st_size:
        return [], []
    p = np.memmap(positions, mode="r", dtype=np.int64)
    x = np.memmap(samples, mode="r", dtype=dtype)
    permutation = np.argsort(x)[::-1]
    n = len(p)
    vout = np.memmap(Path(directory)/'sorted', mode='w+', dtype=np.float64, shape=n)
    pout = np.memmap(Path(directory)/'order', mode='w+', dtype=np.int64, shape=n)
    for start in range(0, n, block):
        sl = slice(start, start+block)
        vout[sl] = x[permutation[sl]]
        pout[sl] = p[permutation[sl]]
    return [vout], [pout]


def _runs(flat, threshold, directory, block, stable):
    values, orders = [], []
    for start in range(0, flat.size, block):
        data = flat[start:start+block]
        selected = np.flatnonzero(data > threshold)
        if not selected.size:
            continue
        samples = data[selected]
        if not np.isfinite(samples).all():
            raise ValueError("selected intensities must be finite")
        perm = np.argsort(samples, kind="stable" if stable else None)[::-1]
        for arrays, suffix, a in ((values, 'x', samples[perm].astype(np.float64, copy=False)),
                                  (orders, 'p', (selected[perm]+start).astype(np.int64, copy=False))):
            if directory:
                path = Path(directory) / f"{start}{suffix}.npy"
                np.save(path, a)
                a = np.load(path, mmap_mode="r")
            arrays.append(a)
    return values, orders


def build(data, min_value, min_delta=0., min_npix=0, *, periodic_axes=(),
          wcs=None, scratch=None, block_pixels=4_194_304, tie_order=None, workers=1):
    """Construct a standalone Tree. A scratch directory enables external sorting.

    Scratch mode keeps labels in a new labels.i32 file in that directory.
    Input must be C-contiguous in this mode. Use a distinct folder for each tree.
    'flat' processes equal samples in descending flat index order. 'numpy'
    matches upstream and needs one in-memory index per selected pixel.
    """
    data = np.asanyarray(data)
    if (data.ndim not in (2, 3) or not data.size or data.dtype.kind != 'f'
            or data.itemsize not in (4, 8) or np.ma.isMaskedArray(data)):
        raise ValueError("expected a nonempty float32 or float64 image or cube")
    if (not np.isfinite([min_delta, min_value]).all() or min_delta < 0
            or index(min_npix) < 0 or index(block_pixels) < 1):
        raise ValueError("invalid thresholds or block size")
    if not 1 <= index(workers) <= 64:
        raise ValueError("workers must be 1..64")
    disk = scratch is not None
    if disk and not data.flags.c_contiguous:
        raise ValueError("disk mode requires C-contiguous input")
    if tie_order is None:
        tie_order = "numpy"
    if tie_order not in ("flat", "numpy"):
        raise ValueError("tie_order must be 'flat' or 'numpy'")
    periodic = [False]*data.ndim
    for axis in periodic_axes:
        periodic[index(axis)] = True
    flat = data.ravel()
    def process(directory):
        if disk and tie_order == "numpy":
            values, orders = _numpy_run(flat, min_value, directory, block_pixels)
        else:
            values, orders = _runs(flat, min_value, directory,
                                   block_pixels if disk else flat.size, tie_order == "flat")
        return _native.compact(values, orders, labels.view(np.uint32), data.shape,
                               periodic, min_npix, min_delta, data.itemsize == 4, workers)
    if disk:
        path = Path(scratch) / "labels.i32"
        with path.open("xb+") as stream:
            labels = np.memmap(stream, dtype=np.int32, mode="w+", shape=(data.size,))
        try:
            with TemporaryDirectory(dir=scratch) as directory:
                rows = process(directory)
            labels.flush()
        except Exception:
            del labels
            path.unlink(missing_ok=True)
            raise
    else:
        labels = np.empty(data.size, dtype=np.int32)
        rows = process(None)
    children = {}
    heights = {}
    low = {}
    roots = {}
    for i, first, bottom, top, kids in rows:
        children[i] = kids
        low[i] = bottom
        heights[i] = min(low[c] for c in kids) if kids else top
        roots[i] = first
        for c in kids:
            del roots[c]
    return Tree(data, labels.reshape(data.shape), children, heights,
                sorted(roots, key=roots.get),
                dict(min_value=min_value, min_delta=min_delta, min_npix=min_npix), wcs)


def _merge(a, b):
    a[..., 26:] += b[..., 26:]
    a[..., :2] += b[..., :2]
    for k in (2, 3):
        op = np.minimum if k == 2 else np.maximum
        op(a[..., k:26:4], b[..., k:26:4], out=a[..., k:26:4])
    a[..., 4:26:4] += b[..., 4:26:4]
    a[..., 5:26:4] += b[..., 5:26:4]


def catalog(tree, *, workers=1, block_pixels=2_097_152, wrap=True):
    """Return subtree counts, intensity sums, pixel centroids and axis dispersions.

    X is the last array axis and velocity is the first axis of a cube.
    No beam, unit or WCS conversion is applied. Zero total weights give NaNs.
    """
    from astropy.table import Table
    if not 1 <= index(workers) <= 64 or index(block_pixels) < 1:
        raise ValueError("workers must be 1..64 and block_pixels positive")
    if isinstance(tree, Tree):
        children = tree.children
    else:
        children = {s.idx: [c.idx for c in s.children] for s in reversed(list(tree))}
    ids = sorted(children)
    n = len(ids)
    if ids != list(range(n)):
        raise ValueError("catalog requires contiguous node IDs")
    data, labels = tree.data, tree.index_map
    if data.shape != labels.shape:
        raise ValueError("data and label shapes differ")
    result = None
    for start in range(0, data.size, block_pixels):
        sl = slice(start, start+block_pixels)
        x = np.asarray(data.reshape(-1)[sl] if data.flags.c_contiguous else data.flat[sl], dtype=np.float64)
        y = np.asarray(labels.reshape(-1)[sl] if labels.flags.c_contiguous else labels.flat[sl], dtype=np.int32)
        part = _native.moments(x, y, start, data.shape, n, workers)
        if result is None:
            result = part
        else:
            _merge(result, part)
    for i, kids in children.items():
        for c in kids:
            _merge(result[i], result[c])
    out = Table(dict(_idx=np.arange(n), npix=result[:, 0].astype(np.int64),
                     intensity_sum=result[:, 1]))
    variant = np.zeros(n, dtype=int)
    for axis, name in enumerate(("x", "y", "v")[:data.ndim]):
        j = 2+8*axis
        a, b = result[:, j:j+4], result[:, j+4:j+8]
        shift = (b[:, 1]-b[:, 0] < a[:, 1]-a[:, 0]) & wrap
        if axis < 2:
            variant += shift.astype(int) << axis
        chosen = np.where(shift[:, None], b, a)
        weight = np.where(result[:, 1] == 0, np.nan, result[:, 1])
        center = chosen[:, 2]/weight
        variance = chosen[:, 3]/weight-center**2
        out[name+"_cen"] = center
        out[name+"_sigma"] = np.sqrt(np.where(variance < -1e-10, np.nan,
                                             np.maximum(variance, 0)))
    xy = result[np.arange(n), 26+variant] / weight
    out["xy_cov"] = xy - out["x_cen"] * out["y_cen"]
    return out


from .storage import load, save
