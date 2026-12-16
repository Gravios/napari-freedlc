"""A note, once per session, when napari draws over SSH X forwarding (utils/display.py).

The lag there is the forwarding's, not the plugin's: the note says so and names what draws
on the remote machine instead. ``NAPARI_DLC_DISPLAY_HINT=0`` turns it off.
"""

from __future__ import annotations

import logging

from napari.utils.notifications import show_info

from napari_deeplabcut.config.settings import DISPLAY_HINT_ENABLED
from napari_deeplabcut.utils.display import forwarded_display

logger = logging.getLogger(__name__)

_shown = False


def display_hint_text(display: str) -> str:
    return (
        f"napari is drawing over SSH X forwarding (DISPLAY={display}): the viewer can lag, and a click may need "
        "repeating. A remote desktop session on this machine (ThinLinc, VNC, x2go) or VirtualGL (vglconnect, "
        "vglrun) draws it here instead. NAPARI_DLC_DISPLAY_HINT=0 hides this note."
    )


def show_display_hint_once() -> bool:
    """Show the note when the display is forwarded, the first time this is called; True when shown."""
    global _shown
    if _shown or not DISPLAY_HINT_ENABLED:
        return False
    _shown = True
    display = forwarded_display()
    if display is None:
        return False
    text = display_hint_text(display)
    logger.info("%s", text)
    show_info(text)
    return True
