"""Optional parallel execution. Import Dask or PyOpenCL only on request."""
from operator import index
import numpy as np


def _block(data, labels, offset, shape, count):
    from . import _native
    return _native.moments(np.ascontiguousarray(data, dtype=np.float64),
                           np.ascontiguousarray(labels, dtype=np.int32),
                           offset, shape, count, 1)


def _pair(left, right):
    from . import _native
    result = left.copy()
    _native.merge_rows(result, right)
    return result


def distributed_catalog(tree, client, *, block_pixels=2097152, wrap=True):
    """Distribute native moment blocks and pairwise reductions to a Dask client."""
    from .engine import _finish
    step = index(block_pixels)
    if step < 1 or tree.data.shape != tree.index_map.shape:
        raise ValueError("invalid catalog blocks")
    from distributed import wait
    window = max(2, 2 * len(client.nthreads()))
    pending = []
    shape = tree.data.shape
    level = []
    for start in range(0,tree.data.size,step):
        sl = slice(start,start+step)
        # Send only sliced values, never a full memmap or the entire tree.
        node = client.submit(_block, tree.data.flat[sl], tree.index_map.flat[sl],
                             start, shape, len(tree), pure=False)
        pending.append(node)
        if len(pending) >= window:
            wait(pending)
            pending.clear()
        k = 0
        while k < len(level) and level[k] is not None:
            node = client.submit(_pair, level[k], node, pure=False)
            level[k] = None
            k += 1
        if k == len(level):
            level.append(node)
        else:
            level[k] = node
    nodes = [item for item in reversed(level) if item is not None]
    result = nodes[0]
    for part in nodes[1:]:
        result = client.submit(_pair, result, part, pure=False)
    return _finish(result.result().copy(), tree.children, len(shape), wrap)


_KERNEL = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void project(__global const double *cube, __global const int *labels,
                      const ulong plane, const ulong channels, __global double *result) {
    size_t p = get_global_id(0);
    double sum = 0., err = 0.;
    for (ulong channel=0; channel<channels; ++channel) {
        size_t i = p + channel * plane;
        if (labels[i] >= 0) {
            double y = cube[i] - err;
            double t = sum + y;
            err = (t - sum) - y;
            sum = t;
        }
    }
    result[p] = sum;
}
"""


def project(tree, *, backend="numpy", queue=None, block_pixels=1048576):
    """Sum only labeled intensities over the first (spectral) axis of a cube."""
    if tree.data.ndim != 3 or tree.data.shape != tree.index_map.shape:
        raise ValueError("expected a labeled spectral cube")
    if backend not in ("numpy", "opencl"):
        raise ValueError("choose numpy or opencl")
    channels, height, width = tree.data.shape
    block = index(block_pixels)
    if block < 1:
        raise ValueError("block_pixels must be positive")
    rows = max(1, block // (width * channels))
    out = np.empty((height,width), np.float64)
    if backend == "opencl":
        import pyopencl as cl
        if queue is None:
            devices = [d for p in cl.get_platforms() for d in p.get_devices()
                       if d.type & cl.device_type.GPU and d.double_fp_config]
            if not devices:
                raise RuntimeError("a double-precision OpenCL GPU or explicit queue is required")
            queue = cl.CommandQueue(cl.Context([devices[0]]))
        if not queue.device.double_fp_config:
            raise ValueError("OpenCL device lacks double precision")
        context = queue.context
        kernel = cl.Program(context, _KERNEL).build().project
        flags = cl.mem_flags
    for start in range(0,height,rows):
        sl = slice(start,start+rows)
        values = np.ascontiguousarray(tree.data[:,sl],dtype=np.float64)
        labels = np.ascontiguousarray(tree.index_map[:,sl],dtype=np.int32)
        target = out[sl]
        if backend == "numpy":
            np.sum(values,axis=0,where=labels>=0,out=target)
        else:
            x = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR,hostbuf=values)
            y = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR,hostbuf=labels)
            dest = cl.Buffer(context,flags.WRITE_ONLY,target.nbytes)
            done = kernel(queue,(target.size,),None,x,y,np.uint64(target.size),
                          np.uint64(channels),dest)
            cl.enqueue_copy(queue,target,dest,wait_for=[done]).wait()
    return out
