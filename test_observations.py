import numpy as np
import pytest
from astro_tree_rs import build, build_cube, build_snr, uncertainty_catalog


def test_local_threshold_and_original_weights():
    image = np.array([[6., 0, 6., 0., 5.], [7., 0, 8., 0., 8.]])
    rms = np.array([1., 1., 3., 1., 1.])
    t = build_snr(image, rms, 4)
    assert len(t) == 2
    np.testing.assert_array_equal(t.index_map, build(image/rms, 4).index_map)
    a = uncertainty_catalog(t, rms, data=image)
    np.testing.assert_allclose(a['intensity_sum'],[13,13])
    np.testing.assert_allclose(a['intensity_sum_err'],np.sqrt(2))


def test_full_subtree_derivative():
    data = np.random.default_rng(81).uniform(0, 9, (8,13,18))
    rms = np.linspace(.3,1.8,18)
    t = build_snr(data,rms,5,min_delta=.6,min_npix=3)
    assert len(t)>5 and len(t)>len(t.leaf_ids)
    result=uncertainty_catalog(t,rms,data=data,block_pixels=87,workers=2)
    groups={}
    for i,kids in t.children.items():
        groups[i] = [i]+[k for child in kids for k in groups[child]]
        where=np.where(np.isin(t.index_map,groups[i]))
        w=data[where]
        sig=rms[where[-1]]
        np.testing.assert_allclose(result["intensity_sum_err"][i],np.linalg.norm(sig))
        for k,v in zip(("v","y","x"),where):
            e=np.linalg.norm((v-np.average(v,weights=w))*sig)/w.sum()
            np.testing.assert_allclose(result[k+"_cen_err"][i],e,atol=1e-10)


def test_zero_and_invalid():
    t=build(np.array([[-1.,1.]]),-2)
    a=uncertainty_catalog(t,.2)
    assert np.isnan(a['x_cen_err'][0])
    for bad in [0,-2,np.inf,np.nan,[1,2,3]]:
        with pytest.raises(ValueError):
            build_snr(t.data,bad,2)
    assert not len(uncertainty_catalog(build(t.data,5),1))


def test_cube_mask_and_unit():
    sc=pytest.importorskip("spectral_cube")
    import astropy.units as u
    from astropy.wcs import WCS
    w=WCS(naxis=3)
    w.wcs.ctype=["RA---TAN","DEC--TAN","VRAD"]
    data=np.arange(60,dtype=float).reshape(3,4,5)
    cube=sc.SpectralCube(data=data*u.K,wcs=w).with_mask(data!=59)
    t=build_cube(cube,40000*u.mK,min_delta=50*u.mK)
    assert t.wcs is not None and np.isnan(t.data[2,3,4])
    np.testing.assert_array_equal(t.index_map,build(np.where(data==59,np.nan,data),40,.05).index_map)
    with pytest.raises(u.UnitConversionError):
        build_cube(cube,1*u.Jy)


def test_disk_stripe_serial(tmp_path):
    rng=np.random.default_rng(17)
    x=np.where(rng.random((2200,400))<.15,rng.integers(1,12,(2200,400)),0).astype('f4')
    t=build(x,0,1,5,scratch=tmp_path,workers=1)
    reference=build(x,0,1,5)
    assert t.growth_partitions>1
    np.testing.assert_array_equal(t.index_map, reference.index_map)
    assert t.to_newick()==reference.to_newick()


@pytest.mark.parametrize("suffix",[".fits",".h5"])
def test_noise_units_survive_roundtrip(tmp_path,suffix):
    from astro_tree_rs import load
    t=build_snr(np.ones((4,5)),.1,3)
    path=tmp_path/("snr"+suffix)
    t.save_to(path)
    restored=load(path)
    assert restored.is_snr
    with pytest.raises(ValueError,match="original"):
        uncertainty_catalog(restored,.1)
    result=uncertainty_catalog(restored,.1,data=np.ones((4,5)))
    assert result["intensity_sum"][0]==20
