"""Errors of buttons, menu items and shortcuts are shown, not only logged.

A button's, menu item's or shortcut's handler runs inside Qt or napari. An error there
reaches the log (or a notification that soon goes), and on screen the click seems to
do nothing -- a button flashes and that is all. :func:`reports_errors` wraps such a
handler: an error is logged with its traceback and shown in a message box that names
what failed, with the traceback under *Show Details*.

The box is opened without blocking (``QMessageBox.open``), so a handler that fails
inside another event, or a test, is not held up by it; while one box is open, further
errors are only logged.
"""

from __future__ import annotations

import functools
import inspect
import logging
import traceback
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["report_error", "reports_errors"]

_open_boxes: list = []  # the boxes shown and not yet closed (they are not parented, so kept here)


def report_error(what: str, err: BaseException, *, parent=None) -> None:
    """Log ``err`` (raised while doing ``what``) and show it in a message box."""
    logger.error("%s failed", what, exc_info=(type(err), err, err.__traceback__))
    try:
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QApplication, QMessageBox
    except Exception:  # no Qt: the log has it
        return
    if QApplication.instance() is None or any(box.isVisible() for box in _open_boxes):
        return
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(what)
    box.setText(f"{what} failed:\n\n{type(err).__name__}: {err}")
    box.setInformativeText("Nothing else was changed after the error. The details are in the log too.")
    box.setDetailedText("".join(traceback.format_exception(type(err), err, err.__traceback__)))
    box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    _open_boxes.append(box)
    box.finished.connect(lambda *_: _open_boxes.remove(box) if box in _open_boxes else None)
    box.open()


def reports_errors(what: str, *, parent: Callable[[], Any] | Any = None):
    """Decorate a handler so an error in it is reported (:func:`report_error`) instead of raised.

    ``parent`` is the message box's parent, or a function giving it. A generator
    handler (a napari shortcut that acts on press and release) stays a generator.
    """

    def decorate(func):
        def _parent():
            return parent() if callable(parent) and not hasattr(parent, "windowTitle") else parent

        # Qt passes a signal's arguments (a button's ``checked``) when the slot takes them:
        # pass on only as many as ``func`` takes, as Qt would to ``func`` itself
        try:
            params = list(inspect.signature(func).parameters.values())
            takes_all = any(p.kind is p.VAR_POSITIONAL for p in params)
        except (TypeError, ValueError):  # no signature to go by: pass them all
            params, takes_all = [], True
        most = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)

        def _args(args):
            return args if takes_all else args[:most]

        if inspect.isgeneratorfunction(func):

            @functools.wraps(func)
            def generator(*args, **kwargs):
                try:
                    return (yield from func(*_args(args), **kwargs))
                except Exception as err:  # noqa: BLE001 -- reported
                    report_error(what, err, parent=_parent())

            return generator

        @functools.wraps(func)
        def handler(*args, **kwargs):
            try:
                return func(*_args(args), **kwargs)
            except Exception as err:  # noqa: BLE001 -- reported
                report_error(what, err, parent=_parent())
                return None

        return handler

    return decorate
