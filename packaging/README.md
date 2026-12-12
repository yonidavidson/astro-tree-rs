# Archiving and distribution

## Local conda channel

The two recipes build in order because the main package imports
astrodendro 0.3.1. For a Linux x86-64 Python 3.12 build, run these
commands from the repository root using rattler-build 0.81.0.

```sh
out=$(mktemp -d)
rattler-build build -r packaging/conda/astrodendro --output-dir "$out"
rattler-build build -r packaging/conda/astro-tree-rs -m packaging/conda/linux.yaml --output-dir "$out"
conda create -n astro-tree --override-channels -c "file://$out" -c conda-forge python=3.12 astro-tree-rs=0.8.0
```

For the prebuilt local channel, unpack the archive and set `out` to the
absolute path containing `linux-64` and `noarch`. The conda-forge channel
supplies the remaining dependencies.

## Public release

The conda-forge review process requires an immutable source with a digest.
After publishing the tag, run `python packaging/stage.py /tmp/recipes` to
create staged-recipes inputs with a verified release source. Review both
recipes and confirm maintainership before submitting to conda-forge.
The local Linux variant file is only for reproducing the local build.

Zenodo reads the root `.zenodo.json` through its GitHub integration.
Enable the repository in the owner's Zenodo GitHub settings before
creating the release. Confirm the version DOI from the published record
before adding it to CITATION.cff. Cite the version and credit astrodendro
and the original observations separately.
