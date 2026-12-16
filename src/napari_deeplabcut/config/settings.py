import os

from qtpy.QtCore import QSettings

from .utils import _get_int_env

# Colormap settings
DEFAULT_SINGLE_ANIMAL_CMAP = "rainbow"
DEFAULT_MULTI_ANIMAL_INDIVIDUAL_CMAP = "Set3"

# UI settings
_OVERWRITE_CONFIRM_ENABLED_KEY = "napari_deeplabcut/overwrite/confirm_enabled"
AUTO_OPEN_KEYPOINT_CONTROLS_KEY = "napari_deeplabcut/ui/auto_open_keypoint_controls"
## Label frame with fdlc: the likelihood a model's marker needs to be placed (FreeDLC's own default)
FDLC_PCUTOFF_KEY = "napari_deeplabcut/fdlc/pcutoff"
DEFAULT_FDLC_PCUTOFF = 0.6
## Shortcuts: see config/keybinds.py (the keys) and config/input_prefs.py (user changes)
## Trajectory plot
_MIN_TRAJ_PLOT_WINDOW = 1
_DEFAULT_TRAJ_PLOT_WINDOW = 50

# Tracking settings
TRACKING_SHORTCUTS_ENABLED = os.environ.get("NAPARI_DLC_TRACKING_SHORTCUTS_ENABLED", "1") == "1"

# A note when napari draws over SSH X forwarding (ui/display_hint.py)
DISPLAY_HINT_ENABLED = os.environ.get("NAPARI_DLC_DISPLAY_HINT", "1") != "0"

# Reader settings
VIDEO_READER_MIN_CHUNK_SIZE = _get_int_env(
    "NAPARI_DLC_VIDEO_READER_MIN_CHUNK_SIZE", 8, minimum=1
)  # lower if you have very little RAM
VIDEO_READER_CHUNK_TARGET_MB = _get_int_env(
    "NAPARI_DLC_VIDEO_READER_CHUNK_TARGET_MB", 256, minimum=1
)  # lower if you have very little RAM


def get_overwrite_confirmation_enabled() -> bool:
    """Return whether overwrite confirmation dialogs are enabled."""
    settings = QSettings()
    return settings.value(_OVERWRITE_CONFIRM_ENABLED_KEY, True, type=bool)


def set_overwrite_confirmation_enabled(enabled: bool) -> None:
    """Persist whether overwrite confirmation dialogs are enabled."""
    settings = QSettings()
    settings.setValue(_OVERWRITE_CONFIRM_ENABLED_KEY, bool(enabled))


_SIDE_PANELS_COLLAPSED_KEY = "napari_deeplabcut/ui/side_panels_collapsed"


def get_side_panels_collapsed() -> bool:
    """Whether the side panels start collapsed to their strips (ui/side_panels.py); yes until changed."""
    return QSettings().value(_SIDE_PANELS_COLLAPSED_KEY, True, type=bool)


def set_side_panels_collapsed(collapsed: bool) -> None:
    """Keep whether the side panels were last left collapsed, for the next start."""
    QSettings().setValue(_SIDE_PANELS_COLLAPSED_KEY, bool(collapsed))


def get_fdlc_pcutoff() -> float:
    """The likelihood a marker of Label frame with fdlc needs to be placed (0 to 1)."""
    value = QSettings().value(FDLC_PCUTOFF_KEY, DEFAULT_FDLC_PCUTOFF, type=float)
    return min(max(float(value), 0.0), 1.0)


def set_fdlc_pcutoff(value: float) -> None:
    """Persist the likelihood a marker of Label frame with fdlc needs to be placed."""
    QSettings().setValue(FDLC_PCUTOFF_KEY, min(max(float(value), 0.0), 1.0))


def get_auto_open_keypoint_controls() -> bool:
    """Return whether keypoint controls should be auto-opened."""
    settings = QSettings()
    return settings.value(AUTO_OPEN_KEYPOINT_CONTROLS_KEY, True, type=bool)


def set_auto_open_keypoint_controls(enabled: bool) -> None:
    """Persist whether keypoint controls should be auto-opened."""
    settings = QSettings()
    settings.setValue(AUTO_OPEN_KEYPOINT_CONTROLS_KEY, bool(enabled))
