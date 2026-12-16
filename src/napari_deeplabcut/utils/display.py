"""Whether napari draws over SSH X forwarding.

Over ``ssh -X``/``-Y`` every OpenGL frame of napari's canvas goes back over the network
(through a jump host too), so the viewer lags and a click can need repeating. sshd offers
forwarded displays from number 10 up (``X11DisplayOffset``), named by a host
(``localhost:10.0``); a display on the machine itself (``:0``, a remote-desktop session
started there) has none.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

__all__ = ["forwarded_display"]

_FIRST_FORWARDED = 10


def forwarded_display(environ: Mapping[str, str] | None = None, platform: str | None = None) -> str | None:
    """The X display (``localhost:16.0``) when napari draws over SSH X forwarding, else None."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    if not platform.startswith("linux") or environ.get("WAYLAND_DISPLAY"):
        return None
    if not (environ.get("SSH_CONNECTION") or environ.get("SSH_CLIENT")):
        return None
    display = environ.get("DISPLAY", "")
    host, _, number = display.rpartition(":")
    if host in ("", "unix"):  # a local X server, or no display
        return None
    try:
        return display if int(number.split(".")[0]) >= _FIRST_FORWARDED else None
    except ValueError:
        return None
