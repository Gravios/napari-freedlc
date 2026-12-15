"""Errors of buttons, menu items and shortcuts are shown (ui/errors.py)."""

from __future__ import annotations

import logging

import pytest
from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QApplication, QMessageBox, QPushButton

from napari_deeplabcut.ui import errors
from napari_deeplabcut.ui.errors import reports_errors


def _boxes():
    return [w for w in QApplication.topLevelWidgets() if isinstance(w, QMessageBox) and w.isVisible()]


def _close_boxes(qtbot):
    for box in _boxes():
        box.close()
    qtbot.wait(1)


@pytest.fixture(autouse=True)
def _no_boxes_left(qtbot):
    _close_boxes(qtbot)
    yield
    _close_boxes(qtbot)


def test_an_error_in_a_button_handler_is_shown_and_logged(qtbot, caplog):
    calls = []

    def handler():  # takes no ``checked``: Qt's argument is left out
        calls.append(1)
        raise RuntimeError("the model is gone")

    button = QPushButton("Label frame with fdlc")
    qtbot.addWidget(button)
    button.clicked.connect(reports_errors("Label frame with fdlc", parent=button)(handler))
    with caplog.at_level(logging.ERROR, logger=errors.__name__):
        button.click()
    assert calls == [1]
    boxes = _boxes()
    assert len(boxes) == 1 and boxes[0].windowTitle() == "Label frame with fdlc"
    assert "RuntimeError: the model is gone" in boxes[0].text() and "the model is gone" in boxes[0].detailedText()
    assert "Label frame with fdlc failed" in caplog.text

    button.click()  # a second error while the box is open is only logged
    assert len(_boxes()) == 1 and calls == [1, 1]
    _close_boxes(qtbot)


class _Process(QObject):
    finished = Signal(int, int)  # as QProcess.finished: exit code, exit status


def test_the_arguments_a_handler_takes_are_passed_and_the_result_returned(qtbot):
    seen = []
    process = _Process()
    process.finished.connect(reports_errors("x")(lambda exit_code: seen.append(exit_code)))  # takes one of two
    process.finished.emit(3, 0)
    assert seen == [3] and not _boxes()
    assert reports_errors("y")(lambda a, b=2: a + b)(1, 5) == 6


def test_a_generator_shortcut_stays_a_generator_and_its_errors_are_shown(qtbot):
    import inspect

    def held(layer):
        yield
        raise ValueError("on release")

    wrapped = reports_errors("Shortcut: show names")(held)
    assert inspect.isgeneratorfunction(wrapped)
    steps = wrapped("layer")
    next(steps)
    try:
        next(steps)
    except StopIteration:
        pass
    assert any("ValueError: on release" in box.text() for box in _boxes())
    _close_boxes(qtbot)
