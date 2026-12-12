"""Dendrograms for astronomical images and spectral cubes."""
from .engine import build, Tree, catalog, load, save

__all__ = ["build", "Tree", "catalog", "load", "save", "compute", "Dendrogram",
           "periodic_neighbours"]


def __getattr__(name):
    if name in ("compute", "Dendrogram", "periodic_neighbours", "_Index"):
        from . import compat
        return getattr(compat, name)
    raise AttributeError(name)
