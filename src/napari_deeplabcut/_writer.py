"""Writers for DeepLabCut data formats."""

# src/napari_deeplabcut/_writer.py
import logging
from pathlib import Path

from napari_deeplabcut.core.io import write_hdf
from napari_deeplabcut.core.io import write_image as _write_image  # noqa: F401 -- the name frame extraction used

logger = logging.getLogger(__name__)


def write_hdf_napari_dlc(path: str, data, attributes: dict) -> list[str]:
    if not path:
        path = "__dlc__.h5"  # dummy path to trigger napari-deeplabcut-specific handling in write_hdf

    if path != "__dlc__.h5":
        logger.info(
            "This function should not be used with a user-specified path."
            "Layer metadata from the reader (in attributes) is used to decide where to save rather than user input."
            "One path that requires user input is when machine labels"
            "are refined by a human (as we do not want to overwrite machine labels),"
            "but that case is handled separately."
        )

    logger.debug("write_hdf_napari_dlc ENTER path=%r", path)
    try:
        written = write_hdf(path, data, attributes)
    except Exception:
        logger.exception("write_hdf_napari_dlc failed")
        raise

    logger.debug("write_hdf_napari_dlc RETURN written=%r", written)
    logger.debug(
        "write_hdf_napari_dlc EXISTS=%r",
        [(p, Path(p).exists()) for p in written],
    )

    return written
