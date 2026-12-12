# Contributing and support

Use [GitHub Issues](https://github.com/yonidavidson/astro-tree-rs/issues)
for questions, reproducible bugs and proposed changes. Include Python,
NumPy and package versions, operating system, thresholds, array shape,
dtype and a minimal example. Share only data you have permission to publish.

For development, create a Python 3.12 virtual environment, install Rust
stable and run the following from the repository root.

```sh
python -m pip install maturin pytest scipy spectral-cube
maturin develop --release --locked
cargo fmt --check
python -m pytest -q test*.py
python tools/test_upstream.py
node tools/check_browser.mjs
```

Send focused pull requests with a regression test. For algorithm changes
compare labels and ordered hierarchy with astrodendro, including ties and
masked data. For changes to shared growth code, rebuild the browser asset
using [these instructions](web/README.md). Report how performance was measured
and include the reference result. For reproducible tests on real data see
[validation](validation/README.md).
