"""Generate public conda-forge recipes from a published, matching tag."""
import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile
import tomllib
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
dest = Path(sys.argv[1])
version = tomllib.loads((root/"pyproject.toml").read_text())["project"]["version"]
url = f"https://github.com/yonidavidson/astro-tree-rs/archive/refs/tags/v{version}.tar.gz"
with tempfile.TemporaryFile() as stream, urlopen(url,timeout=90) as response:
    digest = hashlib.sha256()
    while chunk := response.read(1048576):
        digest.update(chunk)
        stream.write(chunk)
    stream.seek(0)
    with tarfile.open(fileobj=stream,mode="r:gz") as tar:
        sources = ["Cargo.toml", "Cargo.lock", "pyproject.toml", "README.md", "LICENSE"]
        sources += [str(p.relative_to(root)) for d,ext in (("src","rs"), ("python","py"))
                    for p in (root/d).rglob("*."+ext)]
        for name in sources:
            if tar.extractfile(f"astro-tree-rs-{version}/{name}").read() != (root/name).read_bytes():
                raise ValueError(f"tag differs from local source in {name}")
for pkg in ("astrodendro","astro-tree-rs"):
    source = (root/"packaging"/"conda"/pkg/"recipe.yaml").read_text()
    if pkg=="astro-tree-rs":
        if f'version: "{version}"' not in source:
            raise ValueError("update recipe version before staging")
        source = source.replace("  path: ../../..", "  url: "+url.replace(version,"${{ version }}")+
                                "\n  sha256: "+digest.hexdigest())
    (dest/pkg).mkdir(exist_ok=True,parents=True)
    with (dest/pkg/"recipe.yaml").open("x") as f:
        f.write(source)
