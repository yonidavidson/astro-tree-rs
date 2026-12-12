"""Run independent reference comparisons on two full public intensity maps."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from astropy.io import fits
import astrodendro
from astro_tree_rs import build, catalog
from astro_tree_rs.cli import verify

fields = [
    ("ALMA HD 163296","alma9.fits",0,"af494a44106ff27dcf75b1cb2c37f06858d1d94a0627338612fde9daae673fc5",
     0.0003,0.00008,20),
    ("JWST NGC 628","jwst9.fits","SCI","6b04bc04e19dcebfaf06d3a84f1ad965b9c070c7579c832831425d5e6d3eae28",
     3.0,0.5,20),
]
for name,file,hdu,digest,cut,delta,n in fields:
    path=Path(sys.argv[1])/file
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("input checksum mismatch for "+name)
    data,header=fits.getdata(path,hdu,header=True)
    data=data.squeeze()
    opts=dict(min_value=cut,min_delta=delta,min_npix=n)
    tree=build(data,workers=4,**opts)
    ref=astrodendro.Dendrogram.compute(data,**opts)
    verify(tree,ref)
    if tree.to_newick()!=ref.to_newick():
        raise ValueError("Newick differs")
    table=catalog(tree,wrap=False)
    for s in ref:
        pos=s.indices()
        weights=data[pos].astype(float)
        for axis,coord in zip(("y","x"),pos):
            np.testing.assert_allclose(table[axis+"_cen"][s.idx],np.average(coord,weights=weights),rtol=0,atol=1e-7)
    print(json.dumps(dict(field=name,source_sha256=digest,unit=header["BUNIT"],shape=data.shape,
                          selected=int((data>cut).sum()),parameters=opts,structures=len(tree),
                          leaves=len(tree.leaf_ids),matched=True,labels_sha256=hashlib.sha256(tree.index_map).hexdigest())),flush=True)
