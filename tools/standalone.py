"""Build a local wheel without the astrodendro dependency, using the same sources."""
from pathlib import Path
import re
from shutil import copy2, copytree, ignore_patterns
from subprocess import run
from tempfile import TemporaryDirectory


def main():
    root = Path(__file__).resolve().parents[1]
    config = (root / "pyproject.toml").read_text()
    config, count = re.subn(r', "astrodendro==[0-9.]+"', '', config)
    if count != 1:
        raise ValueError("Check compatibility dependency in pyproject.toml")
    config, count = re.subn(r'^version = "([0-9.]+)"$', r'version = "\1+standalone"',
                            config, flags=re.M)
    if count != 1:
        raise ValueError("Expected one numeric project version")
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for name in ("Cargo.toml", "Cargo.lock", "README.md", "LICENSE"):
            copy2(root / name, stage / name)
        for name in ("src", "python"):
            copytree(root / name, stage / name, ignore=ignore_patterns("__pycache__", "*.so", "*.pyd"))
        (stage / "pyproject.toml").write_text(config)
        run(["maturin", "build", "--locked", "--release", "--out", str(root/"target"/"standalone")],
            cwd=stage, check=True)


if __name__ == "__main__":
    main()
