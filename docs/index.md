# napari-freedlc documentation

napari-freedlc is a napari plugin for labeling the videos of a
[FreeDLC](https://github.com/Gravios/FreeDLC) workspace project with keypoints; see the
[README](../README.md) for installing and using it.

- [freedlc.md](freedlc.md): how napari-freedlc and FreeDLC work together -- opening a
  workspace video, the lock, saving, labeling with FreeDLC's model, point size,
  checking a setup.
- [architecture.md](architecture.md): the module layers, the layer lifecycle,
  per-viewer state, layer metadata, errors and timing, and measuring the code.
- [../ROADMAP.md](../ROADMAP.md): where the work stands and what comes next.
- [release_notes/](release_notes/): upstream napari-deeplabcut's release notes, kept
  for history; napari-freedlc has no releases of its own.

## Testing

```bash
pip install -e ".[dev]"
QT_API=pyside6 python -m pytest src/napari_deeplabcut/_tests
```

On a machine without a display, run it under `xvfb-run -a`. With `pytest-xdist` and
`pytest-timeout` installed, `-n 3 --timeout=90` runs the suite in parallel and keeps a
hung GUI test from stalling it. `_tests/test_architecture.py` checks the rules in
[architecture.md](architecture.md).

## Versions

The package keeps upstream's name, `napari-deeplabcut`, at the fixed version
`0.4.0+freedlc` (`pyproject.toml`), so that `FreeDLC[gui]` accepts it; it is installed
from a clone, not from PyPI. The annotation contract version it keeps is
`CONTRACT_VERSION` in `core/workspace_contract.py`; FreeDLC refuses to start an older one.
