import numpy as np
import pytest
from astro_tree_rs import build, as_astrodendro, catalog, distributed_catalog, project
from astro_tree_rs import _native


@pytest.mark.parametrize("dtype", ["f4","f8"])
def test_mapped_permutation(tmp_path,dtype):
    rng=np.random.default_rng(724)
    for n in [1, 17, 96, 4097, 300003]:
        x=rng.integers(-3,9,n).astype(dtype)
        x[::12]=-0.
        p=np.memmap(tmp_path/f"perm{n}",dtype=np.intp,mode="w+",shape=(n,))
        _native.mapped_sort(x,p)
        np.testing.assert_array_equal(p,np.argsort(x))
        del p
    with pytest.raises(ValueError):
        _native.mapped_sort(x,np.empty(1,np.intp))


@pytest.mark.parametrize("shape",[(512,384),(64,48,64)])
@pytest.mark.parametrize("dtype",["f4",">f8"])
def test_join_at_tied_saddles(tmp_path,shape,dtype):
    x=np.random.default_rng(112).integers(2,14,shape).astype(dtype)
    x[::shape[0]//4]=1
    opts=dict(min_value=.5,min_npix=16,min_delta=4,periodic_axes=[-1])
    serial=build(x,**opts)
    test=build(x,**opts,scratch=tmp_path,workers=4,tie_order='mapped',block_pixels=11333)
    assert test.growth_partitions>1 and len(test.roots)==1
    assert test.children==serial.children and test.heights==serial.heights
    np.testing.assert_array_equal(test.index_map,serial.index_map)


def test_centroid_precision():
    data=np.zeros((1,1000002))
    data[0,-2:]=[.3,.7]
    t=build(data,0)
    for step in [1000001,2000000]:
        table=catalog(t,block_pixels=step,workers=4)
        np.testing.assert_allclose(table["x_sigma"],np.sqrt(.21),atol=1e-13,rtol=0)


def example():
    x=np.random.default_rng(7).normal(size=(8,40,50)).astype(">f4")
    x[3,1,1]=np.nan
    return build(x,.25,min_npix=12,min_delta=.5)


def test_bridge():
    tree=example()
    ad=as_astrodendro(tree)
    np.testing.assert_array_equal(ad.index_map, tree.index_map)
    assert ad.to_newick()==tree.to_newick()
    original=tree.index_map.copy()
    ad.prune(min_npix=40)
    assert len(ad)<len(tree)
    np.testing.assert_array_equal(tree.index_map,original)


def test_projection():
    t=example()
    np.testing.assert_allclose(project(t,block_pixels=1024),
                               np.where(t.index_map>=0,t.data,0).sum(axis=0,dtype=float))


def test_opencl():
    cl=pytest.importorskip('pyopencl')
    devices=[d for p in cl.get_platforms() for d in p.get_devices() if d.double_fp_config]
    if not devices:
        pytest.skip("no FP64 device")
    t=example()
    queue=cl.CommandQueue(cl.Context([devices[0]]))
    np.testing.assert_allclose(project(t,backend='opencl',queue=queue,block_pixels=1024),
                               project(t),rtol=1e-12,atol=1e-12)


def test_distributed():
    d=pytest.importorskip('distributed')
    tree=example()
    with d.Client(n_workers=2,threads_per_worker=1,processes=True,dashboard_address=None) as client:
        result=distributed_catalog(tree,client,block_pixels=1234)
    expected=catalog(tree)
    for k in expected.colnames:
        np.testing.assert_allclose(result[k],expected[k],atol=1e-10)


def test_mapped_invalid_and_zero(tmp_path):
    with pytest.raises(ValueError,match="scratch"):
        build(np.ones((1,3)),0,tie_order='mapped')
    t=build(np.zeros((2,3)),1,scratch=tmp_path,tie_order="mapped")
    assert len(t)==0


def test_periodic_fallback_and_signed_weights():
    x = np.array([[1., -.5, 1., -.5, 1., 0.]])
    t = build(x, -1, periodic_axes=[0], workers=4)
    assert t.growth_partitions==1
    a = catalog(t, block_pixels=1, wrap=False)
    b = catalog(t, wrap=False)
    for k in a.colnames:
        np.testing.assert_allclose(a[k], b[k], atol=1e-12, equal_nan=True)
