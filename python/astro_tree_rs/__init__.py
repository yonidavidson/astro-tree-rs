"""Dendrograms for astronomical images and spectral cubes."""
from .viewer import view
from .physical import physical_catalog
from .engine import build, Tree, catalog, load, save

__all__ = ["view", "physical_catalog", "build", "Tree", "catalog", "load", "save", "compute", "Dendrogram",
           "periodic_neighbours"]


def __getattr__(name):
    if name in ("compute", "Dendrogram", "periodic_neighbours", "_Index"):
        from . import compat
        return getattr(compat, name)
    raise AttributeError(name)
