"""Same-machine smoke guard against severe construction regressions."""
from statistics import median
from time import perf_counter

import astrodendro as ad
import numpy as np
from astro_tree_rs import build
from astro_tree_rs.cli import verify

data = np.random.default_rng(409).normal(size=(40,64,64)).astype("f4")
options = dict(min_value=1., min_npix=5, min_delta=.3)
times = {"reference": [], "compact": []}
trees = {}
for i in range(4):
    for name in list(times)[::(-1)**i]:
        func = build if name == "compact" else ad.Dendrogram.compute
        start = perf_counter()
        trees[name] = func(data, **options)
        times[name].append(perf_counter()-start)
    verify(trees["compact"], trees["reference"])
ratio = median(times["reference"][1:])/median(times["compact"][1:])
print(times, f"speedup {ratio:.2f}x")
if ratio < 2:
    raise SystemExit("Construction speedup below 2x. Investigate runner load and performance.")
