from __future__ import annotations

import logging
import warnings

# ---- Qt 6 only -----------------------------------------------------------------
import qtpy as _qtpy

if not _qtpy.QT6:
    raise ImportError(
        f"napari-freedlc needs Qt 6 (PySide6 or PyQt6), but napari is running on "
        f"{_qtpy.API_NAME} {_qtpy.QT_VERSION}. Start napari with QT_API=pyside6, or "
        f"remove the Qt 5 binding (pip uninstall {_qtpy.API_NAME.lower()})."
    )

# ---- Package exports ---------------------------------------------------------

# Re-export selected symbols so linters recognize them as used.
__all__ = (
    "get_config_reader",
    "get_folder_parser",
    "get_hdf_reader",
    "get_image_reader",
    "get_video_reader",
    "write_hdf_napari_dlc",
    "__version__",
)

# Import internal modules to populate the public API.
from ._reader import (  # noqa: F401 (explicit re-export via __all__)
    get_config_reader,
    get_folder_parser,
    get_hdf_reader,
    get_image_reader,
    get_video_reader,
)
from ._writer import (  # noqa: F401 (explicit re-export via __all__)
    write_hdf_napari_dlc,
)

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _dist_version

    __version__ = _dist_version("napari-deeplabcut")
except PackageNotFoundError:  # pragma: no cover - running from a source tree that is not installed
    __version__ = "unknown"

# ---- Warnings & logging setup ------------------------------------------------

# FIXME: Circumvent the need to access window.qt_viewer
warnings.filterwarnings("ignore", category=FutureWarning)

import re  # noqa: E402

# Suppress RuntimeWarnings caused by NaN values in dataframe
# (encountered during model-predicted labels refinement stage)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=re.escape("invalid value encountered in cast"),
)


class VispyWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        ignore_messages = (
            "delivering touch release to same window QWindow(0x0) not QWidgetWindow",
            "skipping QEventPoint",
        )
        msg = record.getMessage()
        return not any(needle in msg for needle in ignore_messages)


vispy_logger = logging.getLogger("vispy")
vispy_logger.addFilter(VispyWarningFilter())
