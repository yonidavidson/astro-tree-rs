import numpy as np
import pytest
from astro_tree_rs import build, catalog


def same(a,b):
    np.testing.assert_array_equal(a.index_map,b.index_map)
    assert (a.children,a.roots,a.heights) == (b.children,b.roots,b.heights)
    assert a.to_newick() == b.to_newick()


@pytest.mark.parametrize("dtype", ["f4", ">f8"])
@pytest.mark.parametrize("shape", [(512,384), (32,80,80)])
def test_independent_slabs(tmp_path,dtype,shape):
    rng = np.random.default_rng(16)
    data = rng.integers(1, 8, size=shape).astype(dtype)
    data[::shape[0]//4] = np.nan
    opts = dict(min_value=0, min_npix=12, min_delta=1, periodic_axes=[-1])
    expected = build(data, **opts)
    assert expected.growth_partitions == 1
    for folder in [None,tmp_path]:
        result = build(data, workers=4, scratch=folder, block_pixels=4093, **opts)
        assert result.growth_partitions == 4
        same(expected,result)
        np.testing.assert_array_equal(catalog(result)['npix'],catalog(expected)['npix'])
        del result


def test_no_cut_through_bridge():
    data = np.ones((512, 256))
    data[:, 1::2] = 2
    expected = build(data, 0)
    result = build(data, 0, workers=4)
    assert result.growth_partitions == 1
    same(expected,result)
    data[200:300] = 0
    for axis in ([0], [-2]):
        result = build(data, 0, workers=4, periodic_axes=axis)
        assert result.growth_partitions == 1
        same(build(data, 0, periodic_axes=axis),result)


def test_checked_external(tmp_path):
    data = np.arange(8192,dtype='>f4').reshape(64,128)
    data[0,0] = data[-1,-1]
    with pytest.raises(ValueError, match='equal selected'):
        build(data, -1, scratch=tmp_path, block_pixels=7, tie_order='checked')
    assert not list(tmp_path.iterdir())
    same(build(data,-1), build(data,-1,scratch=tmp_path,block_pixels=7,tie_order='auto'))


@pytest.mark.parametrize("ties",["checked","auto"])
def test_unique_external(tmp_path,ties):
    data = np.random.default_rng(75).permutation(4096).astype(float).reshape(64,64)
    same(build(data,0),build(data,0,scratch=tmp_path,block_pixels=3,tie_order=ties))


def test_tie_fallback(tmp_path):
    data = np.random.default_rng(901).integers(-2,6,(29,31,27)).astype(">f4")
    data.flat[::31] = np.nan
    opts = dict(min_value=-1, min_npix=3, periodic_axes=[0,1])
    expected = build(data, **opts)
    assert not np.array_equal(expected.index_map, build(data,tie_order='flat',**opts).index_map)
    same(expected, build(data, scratch=tmp_path, tie_order='auto',block_pixels=241,**opts))


def test_empty_scratch(tmp_path):
    tree = build(np.zeros((13,33)), 1, scratch=tmp_path, workers=4)
    assert len(tree)==0
    assert np.all(tree.index_map==-1)
