
import numpy as np
import pytest
import astrodendro as ad
from astro_tree_rs import build, compute, load, catalog
from astro_tree_rs.cli import verify, main
from astro_tree_rs.parallel import _block, _pair


@pytest.mark.parametrize("dtype", ["i1","u1",">i2","u2","i4",">u4"])
def test_integer_roundtrip(dtype, tmp_path):
    data = np.random.default_rng(999).integers(0, 60, (11, 31, 13)).astype(dtype)
    data[0,0,0] = np.iinfo(dtype).max
    opts = dict(min_value=14, min_delta=10, min_npix=4)
    ref = ad.Dendrogram.compute(data, **opts)
    verify(compute(data, backend="rust", **opts), ref)
    tree = build(data, scratch=tmp_path, tie_order="mapped", **opts)
    verify(tree,ref)
    verify(build(data, **opts),ref)
    for ext in ["fits","h5"]:
        path = tmp_path/("tree."+ext)
        tree.save_to(path)
        r = load(path)
        np.testing.assert_array_equal(r.data, data)
        verify(r, ref)


def test_integer_cli(tmp_path,capsys):
    from astropy.io import fits
    raw = np.arange(-50,50,dtype=np.int16).reshape(10,10)
    fits.writeto(tmp_path/"a.fits",raw)
    main([str(tmp_path/"a.fits"),str(tmp_path/"t.h5"),"--min-value","-20",
          "--scratch",str(tmp_path),"--verify"])
    assert "rust |" in capsys.readouterr().out
    np.testing.assert_array_equal(load(tmp_path/"t.h5").data,raw)


@pytest.mark.parametrize('workers',[2,4,7])
def test_stripes_preserve_ties(workers):
    rng = np.random.default_rng(108)
    x = rng.integers(0, 9, (980,1024)).astype('f4')
    x[rng.random(x.shape)>.15]=0
    # Ensure every seam has crossing edges, with no long vertical component.
    x[np.arange(len(x)), (np.arange(len(x))//4)%2*40]=4
    x[np.arange(len(x)), ((np.arange(len(x))+2)//4)%2*40+90]=4
    expected=build(x,0,1,3)
    tree=build(x,0,1,3,workers=workers)
    assert tree.growth_partitions>=2
    np.testing.assert_array_equal(tree.index_map,expected.index_map)
    assert tree.to_newick()==expected.to_newick()
    np.testing.assert_allclose(catalog(tree)['x_cen'],catalog(expected)['x_cen'])


def test_sparse_reduction():
    x=np.arange(8,dtype=float)
    labels=np.array([-1,734,1,-1,1,601,601,-1],dtype='i4')
    # Large logical table, only three rows cross the network.
    blocks=[_block(x[i:i+4],labels[i:i+4],i,(1000,1000),100000) for i in (0,4)]
    bg=_block(x, np.full(8,-1),0,(1000,1000),100000)
    ids,rows=_pair(bg,_pair(*blocks))
    assert ids.tolist()==[1,601,734]
    assert rows[:,1].tolist()==[6,11,1]
    assert rows.nbytes==3*36*8


def test_signed_contrast_overflow():
    x=np.array([[-128,127]],dtype=np.int8)
    with np.errstate(over="ignore"):
        assert compute(x,-129).compute_backend=="python"
    with pytest.raises(ValueError,match="unsupported Rust"):
        compute(x,-129,backend="rust")
    assert len(build(x,-129,min_delta=200))==1


def test_seam_fallback():
    x=np.zeros((900,1200),dtype=np.float32)
    x[:,::10]=2
    t=build(x,0,workers=4)
    assert t.growth_partitions==1
    np.testing.assert_array_equal(t.index_map,build(x,0).index_map)
