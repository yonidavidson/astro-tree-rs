"""Run the installed astrodendro tests with the public accelerator entry point."""
import os
from collections import Counter
from unittest.mock import patch

os.environ.setdefault("MPLBACKEND", "Agg")
import pytest
import astrodendro
from astro_tree_rs import compute

calls = Counter()


def tracked(*args, **kwargs):
    tree = compute(*args, **kwargs)
    calls[tree.compute_backend] += 1
    return tree


if __name__ == "__main__":
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
    with patch.object(astrodendro.Dendrogram, "compute", staticmethod(tracked)):
        code = pytest.main(["--pyargs", "astrodendro", "-q", "-rs"])
    print("Completed compute calls:", dict(calls))
    raise SystemExit(code or int(not calls["rust"]))
