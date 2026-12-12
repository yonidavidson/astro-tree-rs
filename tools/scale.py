"""Opt-in 1 GiB sparse cube test. Allow 2 GiB of temporary storage."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from astro_tree_rs import build, catalog


def check(folder):
    shape = (256, 1024, 1024)
    data = np.memmap(Path(folder)/'cube.f32', dtype='>f4', mode='w+', shape=shape)
    # Both features cross the boundaries between four-plane sort blocks.
    data[12:20, 100:164, 80:144] = 1.
    data[126:130, 780:812, 522:554] = 2.
    data.flush()
    start = perf_counter()
    tree = build(data, min_value=.5, min_npix=100, scratch=folder,
                 block_pixels=4*1024**2, tie_order='flat')
    assert isinstance(tree.index_map, np.memmap)
    assert len(tree) == len(tree.leaf_ids) == 2
    assert tree.index_map[0, 0, 0] == -1
    table = catalog(tree, workers=4)
    np.testing.assert_array_equal(table['npix'], [32768, 4096])
    np.testing.assert_array_equal(table['intensity_sum'], [32768, 8192])
    for axis, expected in zip('xyv', [[111.5, 537.5], [131.5, 795.5], [15.5, 127.5]]):
        np.testing.assert_array_equal(table[axis+'_cen'], expected)
    print(f'{data.size:,} voxels, two components, {perf_counter()-start:.2f} s')


if __name__ == '__main__':
    with TemporaryDirectory() as directory:
        check(directory)
