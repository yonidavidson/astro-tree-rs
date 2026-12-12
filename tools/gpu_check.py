"""Require real FP64 GPU hardware and compare several tilings with NumPy."""
import json
from time import perf_counter
import numpy as np
import pyopencl as cl
from astro_tree_rs import build, project

devices = [d for p in cl.get_platforms() for d in p.get_devices()
           if d.type & cl.device_type.GPU and d.double_fp_config]
if not devices:
    raise SystemExit("No FP64 OpenCL GPU detected. No GPU result recorded.")
rng = np.random.default_rng(123)
for device in devices:
    queue = cl.CommandQueue(cl.Context([device]))
    for dtype in ("f4", ">f8", "i2"):
        cube = rng.integers(-8, 90, (65, 127, 129)).astype(dtype)
        if cube.dtype.kind == "f":
            cube /= 7
            cube[:, 3, 4] = np.nan
        tree = build(cube, 4, min_npix=20)
        expected = np.where(tree.index_map >= 0, cube, 0).sum(axis=0, dtype=np.float64)
        for pixels in (65536, 2097152):
            start = perf_counter()
            result = project(tree, backend="opencl", queue=queue, block_pixels=pixels)
            elapsed = perf_counter()-start
            np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
            print(json.dumps(dict(device=device.name, driver=device.driver_version,
                                  dtype=dtype, block_pixels=pixels, seconds=elapsed,
                                  max_error=float(np.max(abs(result-expected))))))
