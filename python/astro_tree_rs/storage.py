"""Interoperable tree files. Only publish a destination after all writes finish."""
from itertools import product
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from . import _native


def _dataset(f, name, a, workers, compression):
    if compression == "none":
        ds = f.create_dataset(name, shape=a.shape, dtype=a.dtype)
        step = max(1, 1048576 // a[0].size)
        for i in range(0, len(a), step):
            ds[i:i+step] = a[i:i+step]
    else:
        # Target 512 KiB chunks. HDF5 requires full padded edge chunks even
        # when only part of the chunk is addressable through the dataspace.
        chunk = list(a.shape)
        while np.prod(chunk)*a.itemsize > 524288:
            k = int(np.argmax(chunk))
            chunk[k] = (chunk[k]+1)//2
        ds = f.create_dataset(name, shape=a.shape, dtype=a.dtype, chunks=tuple(chunk),
                              compression="gzip", compression_opts=1, shuffle=True)
        def flush():
            encoded = _native.encode(list(batch.values()), a.itemsize)
            for offset, compressed in zip(batch, encoded):
                ds.id.write_direct_chunk(offset, compressed)
            batch.clear()
        batch = {}
        for offset in product(*(range(0, d, s) for d, s in zip(a.shape, chunk))):
            region = a[tuple(slice(i, i+n) for i, n in zip(offset, chunk))]
            if region.shape != tuple(chunk):
                padded = np.zeros(chunk, dtype=a.dtype)
                padded[tuple(slice(n) for n in region.shape)] = region
                region = padded
            batch[offset] = region.tobytes()
            if len(batch) == workers:
                flush()
        if batch:
            flush()
    ds.attrs["CLASS"] = "IMAGE"
    ds.attrs["IMAGE_VERSION"] = "1.2"
    ds.attrs["IMAGE_MINMAXRANGE"] = [a.min(), a.max()]


def _fits(tree, path):
    from astropy.io import fits
    primary = fits.PrimaryHDU(header=tree.wcs.to_header() if tree.wcs is not None else None)
    for key, name in zip(("MIN_VAL", "MIN_DELT", "MIN_NPIX"), ("min_value", "min_delta", "min_npix")):
        primary.header[key] = tree.params[name]
    if tree.is_snr:
        primary.header["ATRS_SNR"] = True
    primary.header["EXTEND"] = True
    writer = _native.FitsWriter(path)
    writer.header(primary.header.tostring().encode("ascii"), 0)
    for name, a in [("data", tree.data), ("index_map", tree.index_map),
                    ("newick", np.frombuffer(tree.to_newick().encode("ascii"), dtype="u1"))]:
        h = fits.ImageHDU(a, name=name).header
        header = h.tostring().encode("ascii")
        writer.header(header, a.nbytes)
        swap = a.itemsize if a.dtype.str.startswith("<") else 1
        step = max(1, 1048576//a[0].size)
        for i in range(0, len(a), step):
            part = a[i:i+step]
            if "BZERO" in h:
                # FITS unsigned 16/32 and signed 8 use biased storage.
                biased = np.bitwise_xor(part.view(f"{a.dtype.str[0]}u{a.itemsize}"),
                                        1 << (8*a.itemsize-1))
                writer.write(biased.astype(f">u{a.itemsize}", copy=False).tobytes(), 1)
            else:
                writer.write(part.tobytes(), swap)
    writer.finish()


def save(tree, path, *, workers=1, compression="gzip"):
    """Write an astrodendro-compatible FITS or HDF5 tree without overwriting."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if compression not in ("none", "gzip") or not isinstance(workers, int) or not 1 <= workers <= 64:
        raise ValueError("use gzip or none and 1..64 workers")
    if not len(tree):
        raise ValueError("cannot serialize an empty tree")
    if tree.data.dtype.str[1:] not in ('f4','f8','i1','u1','i2','u2','i4','u4'):
        raise TypeError("unsupported tree dtype")
    with TemporaryDirectory(dir=path.parent) as tmpdir:
        tmp = Path(tmpdir)/"tree"
        if path.suffix.lower() == ".fits":
            _fits(tree, tmp)
        elif path.suffix.lower() in (".h5", ".hdf5"):
            import h5py
            with h5py.File(tmp, "x") as f:
                f.attrs["n_dim"] = tree.data.ndim
                f.attrs.update(tree.params)
                if tree.is_snr:
                    f.attrs["ATRS_SNR"] = True
                f.create_dataset("newick", data=tree.to_newick())
                if tree.wcs is not None:
                    f.create_dataset("wcs_header", data=tree.wcs.to_header_string())
                _dataset(f, "index_map", tree.index_map, workers, compression)
                _dataset(f, "data", tree.data, workers, compression)
        else:
            raise ValueError("output must end in .fits, .h5 or .hdf5")
        os.link(tmp, path)


_NODE = re.compile(r"(\d+):([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")


def _parse(text):
    """Iterative parser for the integer-ID, numeric-height Newick subset."""
    children, heights, stack = {}, {}, []
    pos, need_node, kids = 0, True, None
    while pos < len(text):
        token = text[pos]
        if need_node and kids is None and token == "(":
            stack.append([])
        elif need_node and stack:
            match = _NODE.match(text, pos)
            if match is None:
                break
            i, h = int(match[1]), float(match[2])
            if i in children or not np.isfinite(h):
                break
            children[i], heights[i] = kids or [], h
            stack[-1].append(i)
            kids, need_node = None, False
            pos = match.end()
            continue
        elif not need_node and token == ",":
            need_node = True
        elif not need_node and token == ")" and stack:
            kids = stack.pop()
            if not stack:
                if text[pos+1:] == ";" and sorted(children) == list(range(len(children))):
                    return children, heights, kids
                break
            need_node = True
        else:
            break
        pos += 1
    raise ValueError("malformed or unsupported dendrogram Newick")


def load(path):
    """Load FITS/HDF5 into a compact Tree. This operation reads arrays into RAM."""
    from astropy.wcs import WCS
    from .engine import Tree
    path = Path(path)
    if path.suffix.lower() == ".fits":
        from astropy.io import fits
        with fits.open(path, memmap=False) as f:
            data, labels = f["data"].data, f["index_map"].data
            text = np.asarray(f["newick"].data, np.uint8).tobytes().decode("ascii")
            h = f[0].header
            is_snr = bool(h.get("ATRS_SNR", False))
            params = dict(min_value=h["MIN_VAL"], min_npix=h["MIN_NPIX"], min_delta=h["MIN_DELT"])
            wcs = WCS(h) if "WCSAXES" in h else None
    else:
        import h5py
        with h5py.File(path) as f:
            data, labels = f["data"][:], f["index_map"][:]
            text = f["newick"].asstr()[()]
            params = {k: f.attrs[k] for k in ("min_value", "min_npix", "min_delta")}
            is_snr = bool(f.attrs.get("ATRS_SNR", False))
            wcs = WCS(f["wcs_header"][()]) if "wcs_header" in f else None
    children, heights, roots = _parse(text)
    if (labels.shape != data.shape or data.ndim not in (2, 3) or labels.dtype.kind != "i"
            or not data.size or labels.min() < -1 or labels.max() >= len(children)
            or not np.all(np.bincount(labels[labels >= 0], minlength=len(children)))):
        raise ValueError("inconsistent tree labels")
    return Tree(data, labels.astype(np.int32, copy=False), children, heights, roots, params, wcs, is_snr=is_snr)
