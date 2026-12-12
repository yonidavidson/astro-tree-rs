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
    growth_partitions: int | None = None
    is_snr: bool = False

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
    dtype = flat.dtype.newbyteorder('=')
    if directory is None and flat.size > max(block, 16_777_216):
        # Bound the temporary mask on large images. Allocate exact-size
        # outputs once instead of concatenating per-block index arrays.
        spans = range(0, flat.size, block)
        count = sum(np.count_nonzero(flat[i:i+block] > threshold) for i in spans)
        p, x = np.empty(count, np.int64), np.empty(count, dtype)
        offset = 0
        for i in spans:
            part = flat[i:i+block]
            indices = np.flatnonzero(part > threshold)
            end = offset + indices.size
            p[offset:end] = indices+i
            x[offset:end] = part[indices]
            if not np.isfinite(x[offset:end]).all():
                raise ValueError("selected intensities must be finite")
            offset = end
        if offset != count:
            raise ValueError("input changed during selection")
        return x, p
    if directory is None:
        p = np.flatnonzero(flat > threshold).astype(np.int64, copy=False)
        x = flat[p].astype(dtype, copy=False)
        if not np.isfinite(x).all():
            raise ValueError("selected intensities must be finite")
        return x, p
    positions = Path(directory) / 'selected'
    samples = Path(directory) / 'samples'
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
        return np.empty(0, dtype), np.empty(0, np.int64)
    return (np.memmap(samples, mode="r", dtype=dtype),
            np.memmap(positions, mode="r", dtype=np.int64))


def _runs(flat, threshold, directory, block):
    """Store all sorted runs in two files, independent of block count."""
    def select(start):
        data = flat[start:start+block]
        selected = np.flatnonzero(data > threshold)
        samples = data[selected]
        if not np.isfinite(samples).all():
            raise ValueError("selected intensities must be finite")
        perm = np.argsort(samples, kind="stable")[::-1]
        return (samples[perm].astype(np.float64, copy=False),
                (selected[perm]+start).astype(np.int64, copy=False))

    if directory is None:
        x, p = select(0)
        return [x], [p]
    spans = []
    offset = 0
    values, positions = Path(directory)/'levels', Path(directory)/'indices'
    with values.open('wb') as fx, positions.open('wb') as fp:
        for start in range(0, flat.size, block):
            x, p = select(start)
            if x.size:
                x.tofile(fx)
                p.tofile(fp)
                spans.append(slice(offset, offset+x.size))
                offset += x.size
    if not spans:
        return [], []
    x = np.memmap(values, mode='r', dtype=np.float64)
    p = np.memmap(positions, mode='r', dtype=np.int64)
    return [x[sl] for sl in spans], [p[sl] for sl in spans]


def build(data, min_value, min_delta=0., min_npix=0, *, periodic_axes=(),
          wcs=None, scratch=None, block_pixels=4_194_304, tie_order=None, workers=1):
    """Construct a standalone Tree. A scratch directory enables external sorting.

    Scratch mode keeps labels in a new labels.i32 file in that directory.
    Input must be C-contiguous in this mode. Use a distinct folder for each tree.
    'flat' processes equal samples in descending flat index order. 'numpy'
    matches upstream and needs one in-memory index per selected pixel.
    'checked' rejects ties during external merging. 'auto' retries tied
    external runs with 'mapped', which stores the NumPy permutation
    on disk. The default is 'numpy'.
    """
    data = np.asanyarray(data)
    if (data.ndim not in (2, 3) or not data.size or data.dtype.str[1:] not in ('f4','f8','i1','u1','i2','u2','i4','u4') or np.ma.isMaskedArray(data)):
        raise ValueError("expected a nonempty float32/64 or 8/16/32-bit integer image or cube")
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
    if tie_order not in ("flat", "numpy", "mapped", "auto", "checked"):
        raise ValueError("invalid tie_order")
    if tie_order == "mapped" and not disk:
        raise ValueError("mapped ordering requires scratch")
    periodic = [False]*data.ndim
    for axis in periodic_axes:
        periodic[index(axis)] = True
    flat = data.ravel()
    def process(directory):
        if tie_order in ("flat", "checked") or (disk and tie_order == "auto"):
            values, orders = _runs(flat, min_value, directory, block_pixels if disk else flat.size)
            rows = _native.compact(values, orders, labels.view(np.uint32), data.shape,
                                   periodic, min_npix, min_delta, data.dtype.kind == "f" and data.itemsize == 4, workers,
                                   tie_order != "flat")
            del values, orders
            if rows is not None:
                return rows, 1
            if tie_order == "checked":
                raise ValueError("equal selected intensities require numpy ordering")
            for name in ("levels", "indices"):
                (Path(directory)/name).unlink()
        x, p = _numpy_run(flat, min_value, directory, block_pixels)
        if disk and tie_order in ("mapped","auto") and x.size:
            perm = np.memmap(Path(directory)/"permutation", dtype=np.intp, mode="w+", shape=x.shape)
            _native.mapped_sort(x, perm)
        else:
            perm = np.argsort(x)
        return _native.indexed(x, p, perm.astype(np.int64, copy=False),
                               labels.view(np.uint32), data.shape, periodic, min_npix,
                               min_delta, workers, disk)
    if disk:
        path = Path(scratch) / "labels.i32"
        with path.open("xb+") as stream:
            labels = np.memmap(stream, dtype=np.int32, mode="w+", shape=(data.size,))
        try:
            with TemporaryDirectory(dir=scratch) as directory:
                rows, partitions = process(directory)
            labels.flush()
        except Exception:
            del labels
            path.unlink(missing_ok=True)
            raise
    else:
        labels = np.empty(data.size, dtype=np.int32)
        rows, partitions = process(None)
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
                dict(min_value=min_value, min_delta=min_delta, min_npix=min_npix), wcs, partitions)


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
            _native.merge_rows(result, part)
    return _finish(result, children, data.ndim, wrap)


def _finish(result, children, ndim, wrap):
    from astropy.table import Table
    n = len(children)
    _native.subtree_moments(result, [(i,c) for i,kids in children.items() for c in kids])
    centers = []
    out = Table(dict(_idx=np.arange(n), npix=result[:, 0].astype(np.int64),
                     intensity_sum=result[:, 1]))
    variant = np.zeros(n, dtype=int)
    for axis, name in enumerate(("x", "y", "v")[:ndim]):
        j = 2+8*axis
        a, b = result[:, j:j+4], result[:, j+4:j+8]
        shift = (b[:, 1]-b[:, 0] < a[:, 1]-a[:, 0]) & wrap
        if axis < 2:
            variant += shift.astype(int) << axis
        chosen = np.where(shift[:, None], b, a)
        weight = np.where(result[:, 1] == 0, np.nan, result[:, 1])
        center = chosen[:, 2]/weight
        variance = chosen[:, 3]/weight-center**2
        centers.append(center)
        origin = np.where(shift, result[:,31+axis*2], result[:,30+axis*2])
        out[name+"_cen"] = origin + center
        out[name+"_sigma"] = np.sqrt(np.where(variance < -1e-10, np.nan,
                                             np.maximum(variance, 0)))
    xy = result[np.arange(n), 26+variant] / weight
    out["xy_cov"] = xy - centers[0] * centers[1]
    return out


from .storage import load, save
