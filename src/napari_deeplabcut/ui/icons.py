from __future__ import annotations

import logging
from functools import lru_cache
from importlib.resources import files

from napari.settings import get_settings
from qtpy.QtCore import Qt
from qtpy.QtGui import QIcon
from qtpy.QtWidgets import QToolButton

logger = logging.getLogger(__name__)

_PACKAGE = "napari_deeplabcut"


@lru_cache(maxsize=1)
def _pkg_root():
    return files(_PACKAGE)


def _assets_traversable():
    return _pkg_root() / "assets"


def _normalize_theme(theme: str | None = None) -> str:
    """
    Return a normalized launch-time theme choice.

    Rules
    -----
    - explicit `theme` parameter wins
    - otherwise use napari settings
    - unknown values fall back to 'dark'
    """
    if theme is None:
        try:
            theme = str(get_settings().appearance.theme)
        except Exception:
            logger.debug("Could not read napari's theme", exc_info=True)
            theme = "dark"

    theme = str(theme).strip().lower()
    if theme in {"dark", "light", "system"}:
        return theme
    return "dark"


def _help_info_icon_name(theme: str | None = None) -> str:
    """
    Pick the SVG file for the current theme.

    Convention
    ----------
    - light  -> black/dark icon
    - dark   -> light/gray icon
    - system -> default to light/gray icon unless caller passes an override
    """
    resolved = _normalize_theme(theme)
    if resolved == "light":
        return "info_icon_dark.svg"
    return "info_icon_light.svg"


def apply_help_info_icon(
    button: QToolButton,
    *,
    scale: float = 1.2,
    theme: str | None = None,
    tooltip: str = "Hover for more details",
) -> None:
    """
    Apply the local SVG help/info icon to a button.

    This intentionally preserves the same sizing pattern you had before:
    - set icon
    - then scale the existing iconSize directly
    """
    icon_path = _assets_traversable() / _help_info_icon_name(theme)
    button.setIcon(QIcon(str(icon_path)))
    button.setIconSize(button.iconSize() * scale)
    button.setCursor(Qt.CursorShape.WhatsThisCursor)
    button.setAutoRaise(True)
    button.setToolTip(tooltip)


def strip_icon(name: str, color: str, *, accent: str | None = None, size: int = 64) -> QIcon:
    """The side strip's icon ``assets/strip/<name>.svg``, drawn in ``color``.

    The SVGs draw in ``currentColor``; ``accent`` fills what is marked ``ACCENT`` (the
    current keypoint's colour), else it takes ``color`` too.
    """
    from qtpy.QtCore import QByteArray
    from qtpy.QtGui import QPainter, QPixmap
    from qtpy.QtSvg import QSvgRenderer

    xml = (_assets_traversable() / "strip" / f"{name}.svg").read_text(encoding="utf-8")
    xml = xml.replace("ACCENT", accent or color).replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(xml.encode("utf-8")))
    if not renderer.isValid():
        logger.warning("Could not draw the icon %s", name)
        return QIcon()
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    icon = QIcon(pixmap)
    dim = QPixmap(size, size)  # disabled: the same, faint (Qt's grey is hard to tell apart on a dark theme)
    dim.fill(Qt.GlobalColor.transparent)
    painter = QPainter(dim)
    painter.setOpacity(0.3)
    painter.drawPixmap(0, 0, pixmap)
    painter.end()
    icon.addPixmap(dim, QIcon.Mode.Disabled)
    return icon
