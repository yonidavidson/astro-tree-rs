"""Compare the public astrodendro and Rust compute paths on one FITS array."""
import argparse
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
from astropy.io import fits
from astrodendro import Dendrogram
from astro_tree_rs import compute
from astro_tree_rs.cli import verify


def compare(data, params, repeats=3):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    methods = {"python": Dendrogram.compute,
               "rust": lambda x, **kw: compute(x, backend="rust", **kw)}
    times = {name: [] for name in methods}
    for i in range(repeats):
        trees = {}
        for name in (reversed(methods) if i % 2 else methods):
            gc.collect()
            start = perf_counter()
            trees[name] = methods[name](data, **params)
            times[name].append(perf_counter() - start)
        ref, candidate = trees["python"], trees["rust"]
        mismatch = int(np.count_nonzero(candidate.index_map != ref.index_map))
        report = dict(shape=data.shape, parameters=params, seconds=times,
                      structures={key: len(t) for key, t in trees.items()},
                      different_labels=mismatch, passed=False)
        try:
            verify(candidate, ref)
            if [s.idx for s in candidate.trunk] != [s.idx for s in ref.trunk]:
                raise ValueError("ordered roots differ")
        except ValueError as error:
            report.update(error=str(error), failed_trial=i+1)
            return report
        del trees, ref, candidate
    report.update(passed=True, median_speedup=median(times["python"])/median(times["rust"]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--hdu", default="0")
    parser.add_argument("--squeeze", action="store_true")
    parser.add_argument("--min-value", type=float, required=True)
    parser.add_argument("--min-delta", type=float, default=0.)
    parser.add_argument("--min-npix", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    hdu = int(args.hdu) if args.hdu.isdecimal() else args.hdu
    data = fits.getdata(args.input, hdu)
    if args.squeeze:
        data = data.squeeze()
    params = dict(min_value=args.min_value, min_delta=args.min_delta, min_npix=args.min_npix)
    digest = hashlib.sha256()
    with args.input.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    report = compare(data, params, args.repeats)
    report.update(sha256=digest.hexdigest(), hdu=hdu, squeeze=args.squeeze,
                  python=platform.python_version(), platform=platform.platform(),
                  versions={p: version(p) for p in ("astro-tree-rs","astrodendro","numpy","astropy")})
    print(json.dumps(report, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
