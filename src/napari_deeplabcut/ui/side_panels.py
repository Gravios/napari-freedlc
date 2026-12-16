"""Collapsing napari's side panels to thin strips of buttons, so the frames get the window.

The left side holds napari's layer controls and layer list, the right side Keypoint
controls and the other plugins' panels. A collapsed side becomes a strip one button
wide, holding the panels' most used buttons with icons (``assets/strip/``): on the left
the layer to work on (the one above or below, its visibility, deleting it); on the
right the keypoint to place next, labeling with FreeDLC's model, switching videos,
saving, undo and redo, trails and the skeleton. A strip button does what the panel's
button does, and is enabled, shown and checked as that button is. The top button of a
strip brings the side back.

Collapsing: a button in the title bar of each side's top panel (at its outer corner: top
left on the left, top right on the right), **View > Hide left panels** / **Hide right
panels**, and ``Ctrl+B`` (rebindable), which collapses both sides or brings back what it
collapsed. A side comes back as it was: panels closed before stay closed. Floating panels
are left alone.

The panels start collapsed: when Keypoint controls open, both sides collapse, unless
both were left shown last time (``config/settings.py`` keeps that). Panels that appear on
a side in the first seconds after that (napari and the plugins dock some a little later)
are collapsed with it; a panel opened on a collapsed side later on brings the side back.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field

from qtpy.QtCore import QEvent, QObject, QSize, Qt
from qtpy.QtGui import QAction
from qtpy.QtWidgets import QAbstractButton, QDockWidget, QToolBar, QToolButton, QWidget

from napari_deeplabcut.config.input_prefs import input_preferences
from napari_deeplabcut.config.settings import get_side_panels_collapsed, set_side_panels_collapsed
from napari_deeplabcut.core.edit_history import step_history, viewer_history
from napari_deeplabcut.events import ActiveLayerChanged, LayerInserted, LayerRemoved, ThemeChanged, event_bus, unwrap
from napari_deeplabcut.napari_compat.window import dock_title_bar_layout, main_window
from napari_deeplabcut.ui.errors import reports_errors
from napari_deeplabcut.ui.icons import strip_icon
from napari_deeplabcut.utils.qt_timers import later

logger = logging.getLogger(__name__)

__all__ = ["LEFT", "RIGHT", "SidePanels", "side_panels_of"]

LEFT, RIGHT = "left", "right"
TOGGLE_COMMAND_ID = "display.toggle_side_panels"
_AREAS = {LEFT: Qt.DockWidgetArea.LeftDockWidgetArea, RIGHT: Qt.DockWidgetArea.RightDockWidgetArea}
_BAR_AREAS = {LEFT: Qt.ToolBarArea.LeftToolBarArea, RIGHT: Qt.ToolBarArea.RightToolBarArea}
_EXPAND_ICON = {LEFT: "expand_right", RIGHT: "expand_left"}
_COLLAPSE_ICON = {LEFT: "collapse_left", RIGHT: "collapse_right"}
_COLLAPSE_NAME = "napari_freedlc_collapse_{}"  # the title-bar button's object name, per side
_ABSORB_MS = 3000  # after collapsing at start, how long panels that appear are collapsed too
# a dock moved, added, floated or closed: the collapse button may need another title bar
_WINDOW_EVENTS = (QEvent.Type.ChildAdded, QEvent.Type.ChildRemoved, QEvent.Type.LayoutRequest)
_WATCHED = (QEvent.Type.ShowToParent, QEvent.Type.HideToParent, QEvent.Type.EnabledChange, QEvent.Type.ToolTipChange)

_by_viewer: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def side_panels_of(viewer) -> SidePanels | None:
    """The viewer's side panels, once Keypoint controls have made them."""
    return _by_viewer.get(viewer)


def _shown_in_panel(widget: QWidget) -> bool:
    """Whether ``widget`` shows when its panel does (nothing between it and the panel is hidden)."""
    while widget is not None and not isinstance(widget, QDockWidget):
        if widget.isHidden():
            return False
        widget = widget.parentWidget()
    return True


@dataclass
class _Item:
    action: QAction
    icon: str | Callable[[], str]
    source: QAbstractButton | None = None
    update: Callable[[QAction], None] | None = None
    accent: Callable[[], str | None] = field(default=lambda: None)


class SidePanels(QObject):
    """Collapses each side's docked panels to a strip of buttons, and brings them back."""

    def __init__(self, viewer, *, parent=None) -> None:
        super().__init__(parent)
        self._viewer = weakref.ref(viewer)
        self._hidden: dict[str, list[weakref.ref]] = {LEFT: [], RIGHT: []}
        self._items: dict[str, list[_Item]] = {LEFT: [], RIGHT: []}
        self._refresh_due = False
        self._placing_due = False
        self._absorbing = False  # just collapsed at start: panels appearing now are collapsed too
        self.actions: dict[str, QAction] = {}
        self.strips: dict[str, QToolBar] = {}
        window = main_window(viewer)
        if window is not None:
            for side in (LEFT, RIGHT):
                self.strips[side] = self._make_strip(window, side)
            self._window = weakref.ref(window)
            window.installEventFilter(self)
            view_menu = getattr(viewer.window, "view_menu", None)
            if view_menu is not None:
                view_menu.addSeparator()
                for side in (LEFT, RIGHT):
                    action = QAction(f"Hide {side} panels", view_menu)
                    action.setCheckable(True)
                    action.triggered.connect(lambda checked, s=side: self.set_collapsed(s, checked))
                    view_menu.addAction(action)
                    self.actions[side] = action
            self._add_layer_items()
        _by_viewer[viewer] = self
        # on the viewer now, not only once a keypoint layer installs the viewer's keys
        input_preferences().bind(viewer, TOGGLE_COMMAND_ID, lambda _viewer: self.toggle_all())
        bus = event_bus(viewer)
        for event in (ActiveLayerChanged, LayerInserted, LayerRemoved):
            bus.subscribe(event, lambda e: self.refresh_soon(), owner=self)
        bus.subscribe(ThemeChanged, lambda e: self._recolor(), owner=self)
        self._sync()
        self.place_collapse_buttons_soon()
        if window is not None and get_side_panels_collapsed():
            later(0, self._collapse_at_start, owner=self)  # once napari has docked Keypoint controls

    def _collapse_at_start(self, tries: int = 40) -> None:
        """Collapse both sides once Keypoint controls sit in their dock (napari docks them a little later
        when they open by themselves with a workspace video)."""
        owner = self.parent()
        dock = owner.parentWidget() if isinstance(owner, QWidget) else None
        while dock is not None and not isinstance(dock, QDockWidget):
            dock = dock.parentWidget()
        if (dock is None or dock.isHidden()) and tries > 0:
            later(50, lambda: self._collapse_at_start(tries - 1), owner=self)
            return
        for side in (LEFT, RIGHT):
            self.set_collapsed(side, True, remember=False)
        self._absorbing = True
        later(_ABSORB_MS, lambda: setattr(self, "_absorbing", False), owner=self)

    # ------------------------------------------------------------------ the strips
    def _make_strip(self, window, side: str) -> QToolBar:
        strip = QToolBar(f"{side.capitalize()} panels, collapsed", window)
        strip.setObjectName(f"napari_freedlc_{side}_strip")
        strip.setOrientation(Qt.Orientation.Vertical)
        strip.setMovable(False)
        strip.setFloatable(False)
        strip.setIconSize(QSize(22, 22))
        strip.toggleViewAction().setVisible(False)  # shown by collapsing, not from napari's menus
        window.addToolBar(_BAR_AREAS[side], strip)
        strip.hide()
        expand = QAction(f"Show the {side} panels", strip)
        expand.triggered.connect(lambda _checked=False: self.set_collapsed(side, False))
        strip.addAction(expand)
        strip.addSeparator()
        self._items[side].append(_Item(expand, _EXPAND_ICON[side]))
        return strip

    def add_button(self, side: str, icon: str, source: QAbstractButton) -> QAction | None:
        """A strip button doing what ``source`` (a panel's button or checkbox) does, in step with it."""
        strip = self.strips.get(side)
        if strip is None:
            return None
        action = QAction(source.text().replace("&", ""), strip)
        if source.isCheckable():
            action.setCheckable(True)
            source.toggled.connect(action.setChecked)
        action.triggered.connect(lambda _checked=False: source.click())
        widget = source
        while widget is not None and not isinstance(widget, QDockWidget):  # its panel's parts too
            widget.installEventFilter(self)
            widget = widget.parentWidget()
        strip.addAction(action)
        self._items[side].append(_Item(action, icon, source=source))
        self.refresh_soon()
        return action

    def add_action(
        self,
        side: str,
        icon: str | Callable[[], str],
        text: str,
        callback: Callable[[], object],
        *,
        update: Callable[[QAction], None] | None = None,
        accent: Callable[[], str | None] | None = None,
    ) -> QAction | None:
        """A strip button calling ``callback``; ``update`` sets its tooltip, state or icon name."""
        strip = self.strips.get(side)
        if strip is None:
            return None
        action = QAction(text, strip)
        action.setToolTip(text)
        action.triggered.connect(reports_errors(text, parent=self.parent())(lambda _checked=False: callback()))
        strip.addAction(action)
        self._items[side].append(_Item(action, icon, update=update, accent=accent or (lambda: None)))
        self.refresh_soon()
        return action

    def add_separator(self, side: str) -> None:
        if side in self.strips:
            self.strips[side].addSeparator()

    def _add_layer_items(self) -> None:
        """The left strip: the layer to work on."""

        def active():
            viewer = self._viewer()
            return unwrap(viewer.layers.selection.active) if viewer is not None else None

        def named(action: QAction, text: str) -> None:
            layer = active()
            action.setToolTip(f"{text} (active: {layer.name})" if layer is not None else text)

        def select(step: int) -> None:
            viewer = self._viewer()
            if viewer is None or not len(viewer.layers):
                return
            layer = active()
            index = viewer.layers.index(layer) if layer in viewer.layers else 0
            viewer.layers.selection.active = viewer.layers[(index + step) % len(viewer.layers)]

        def toggle_visible() -> None:
            layer = active()
            if layer is not None:
                layer.visible = not layer.visible
                self.refresh_soon()

        def remove_selected() -> None:
            viewer = self._viewer()
            if viewer is not None and viewer.layers.selection:
                viewer.layers.remove_selected()

        self.add_action(
            LEFT, "layer_up", "Select the layer above", lambda: select(1),
            update=lambda a: named(a, "Select the layer above"),
        )  # fmt: skip
        self.add_action(
            LEFT, "layer_down", "Select the layer below", lambda: select(-1),
            update=lambda a: named(a, "Select the layer below"),
        )  # fmt: skip

        def visibility(action: QAction) -> None:
            layer = active()
            action.setEnabled(layer is not None)
            named(action, "Hide the active layer" if layer is None or layer.visible else "Show the active layer")

        self.add_action(
            LEFT,
            lambda: "eye" if active() is None or active().visible else "eye_off",
            "Hide or show the active layer",
            toggle_visible,
            update=visibility,
        )

        def removable(action: QAction) -> None:
            viewer = self._viewer()
            action.setEnabled(viewer is not None and bool(viewer.layers.selection))
            named(action, "Delete the selected layer(s)")

        self.add_action(LEFT, "trash", "Delete the selected layer(s)", remove_selected, update=removable)

    def add_history_items(self, side: str) -> None:
        """Undo and redo the viewer's edits (as Edit > Undo / Redo)."""

        def step(redo: bool) -> None:
            viewer = self._viewer()
            if viewer is not None:
                step_history(viewer_history(viewer), redo=redo, viewer=viewer)
                self.refresh_soon()

        def able(action: QAction, redo: bool, text: str) -> None:
            viewer = self._viewer()
            history = viewer_history(viewer) if viewer is not None else None
            action.setEnabled(history is not None and (history.can_redo if redo else history.can_undo))
            keys = input_preferences().effective_keys("edit.redo" if redo else "edit.undo")
            action.setToolTip(text + (f" ({' or '.join(keys)})" if keys else ""))

        self.add_action(side, "undo", "Undo", lambda: step(False), update=lambda a: able(a, False, "Undo"))
        self.add_action(side, "redo", "Redo", lambda: step(True), update=lambda a: able(a, True, "Redo"))

    # ------------------------------------------------------------------ keeping in step
    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt's name)
        window = getattr(self, "_window", lambda: None)()
        if obj is window:
            if event.type() in _WINDOW_EVENTS:
                self.place_collapse_buttons_soon()
        elif event.type() in _WATCHED:
            self.refresh_soon()
        return False

    # ------------------------------------------------------------------ the collapse buttons
    def place_collapse_buttons_soon(self) -> None:
        if self._placing_due:
            return
        self._placing_due = True
        later(0, self.place_collapse_buttons, owner=self)

    def _follow_new_panels(self) -> None:
        """A panel shown on a collapsed side: collapse it too while starting up, else bring the side back."""
        for side in (LEFT, RIGHT):
            if not self.collapsed(side):
                continue
            known = {ref() for ref in self._hidden[side]}
            new = [dock for dock in self.docks(side) if not dock.isHidden() and dock not in known]
            if not new:
                continue
            if self._absorbing:
                for dock in new:
                    dock.hide()
                    self._hidden[side].append(weakref.ref(dock))
                logger.debug("Collapsed %d panel(s) docked on the %s side while starting", len(new), side)
            else:
                self.set_collapsed(side, False)  # opened there: the side comes back with it

    def collapse_button(self, side: str) -> QToolButton | None:
        """The button collapsing ``side``, in the title bar of its top panel (None while collapsed)."""
        window = getattr(self, "_window", lambda: None)()
        if window is None:
            return None
        return window.findChild(QToolButton, _COLLAPSE_NAME.format(side))

    def place_collapse_buttons(self) -> None:
        """Put each side's collapse button into its top panel's title bar, at the outer corner.

        napari makes a panel's title bar anew when it floats or docks, and panels move, so
        this runs again whenever the window's docks change.
        """
        self._placing_due = False
        self._follow_new_panels()
        color = self._icon_color()
        for side in (LEFT, RIGHT):
            shown = [dock for dock in self.docks(side) if not dock.isHidden()]
            top = min(shown, key=lambda dock: (dock.geometry().top(), dock.geometry().left()), default=None)
            title = dock_title_bar_layout(top) if top is not None else None
            button = self.collapse_button(side)
            if button is not None and (title is None or title.indexOf(button) < 0):
                button.hide()
                button.setParent(None)  # its title bar no longer heads the side
                button.deleteLater()
                button = None
            if title is None or button is not None:
                continue
            button = QToolButton(title.parentWidget())
            button.setObjectName(_COLLAPSE_NAME.format(side))
            button.setAutoRaise(True)
            button.setIconSize(QSize(14, 14))
            button.setCursor(Qt.CursorShape.ArrowCursor)
            button.setIcon(strip_icon(_COLLAPSE_ICON[side], color))
            button.clicked.connect(lambda _checked=False, s=side: self.set_collapsed(s, True))
            if side == LEFT:
                title.insertWidget(0, button)  # top left
            else:
                title.addWidget(button)  # top right, after the panel's name
            self._sync()

    def refresh_soon(self) -> None:
        """Bring the strips in step with their panels on the next event-loop turn (once per turn)."""
        if self._refresh_due:
            return
        self._refresh_due = True
        later(0, self.refresh, owner=self)

    def refresh(self) -> None:
        self._refresh_due = False
        if not any(strip.isVisibleTo(strip.parentWidget()) for strip in self.strips.values()):
            return  # nothing collapsed: collapsing refreshes
        color = self._icon_color()
        for items in self._items.values():
            for item in items:
                if item.source is not None:
                    source = item.source
                    item.action.setVisible(_shown_in_panel(source))
                    item.action.setEnabled(source.isEnabled())
                    item.action.setText(source.text().replace("&", ""))
                    item.action.setToolTip(source.toolTip() or source.text().replace("&", ""))
                    if source.isCheckable():
                        item.action.setChecked(source.isChecked())
                if item.update is not None:
                    item.update(item.action)
                name = item.icon() if callable(item.icon) else item.icon
                item.action.setIcon(strip_icon(name, color, accent=item.accent()))

    def _recolor(self) -> None:
        self.refresh()
        color = self._icon_color()
        for side in (LEFT, RIGHT):
            button = self.collapse_button(side)
            if button is not None:
                button.setIcon(strip_icon(_COLLAPSE_ICON[side], color))

    def _icon_color(self) -> str:
        from napari.utils.theme import get_system_theme, get_theme

        viewer = self._viewer()
        name = getattr(viewer, "theme", "dark") if viewer is not None else "dark"
        if name == "system":
            name = get_system_theme()
        try:
            return get_theme(name).icon.as_hex()
        except (KeyError, ValueError):
            return "#d1d2d4"

    # ------------------------------------------------------------------ queries
    def docks(self, side: str) -> list[QDockWidget]:
        """The panels docked on ``side`` (shown or not), not floating ones."""
        viewer = self._viewer()
        window = main_window(viewer) if viewer is not None else None
        if window is None:
            return []
        return [
            dock
            for dock in window.findChildren(QDockWidget)
            if not dock.isFloating() and window.dockWidgetArea(dock) == _AREAS[side]
        ]

    def collapsed(self, side: str) -> bool:
        return any(ref() is not None for ref in self._hidden[side])

    # ------------------------------------------------------------------ changes
    def set_collapsed(self, side: str, collapse: bool, *, remember: bool = True) -> None:
        if collapse and not self.collapsed(side):
            shown = [dock for dock in self.docks(side) if not dock.isHidden()]
            for dock in shown:
                dock.hide()
            self._hidden[side] = [weakref.ref(dock) for dock in shown]
            logger.debug("Collapsed the %s panels (%d)", side, len(shown))
        elif not collapse and self.collapsed(side):
            for ref in self._hidden[side]:
                dock = ref()
                if dock is not None:
                    dock.show()
            self._hidden[side] = []
        if side in self.strips:
            self.strips[side].setVisible(self.collapsed(side))
            if self.collapsed(side):
                self.refresh()
        if remember:  # the next start collapses unless both sides were left shown
            set_side_panels_collapsed(self.collapsed(LEFT) or self.collapsed(RIGHT))
        self._sync()
        self.place_collapse_buttons_soon()

    def toggle(self, side: str) -> None:
        self.set_collapsed(side, not self.collapsed(side))

    def toggle_all(self) -> None:
        """Collapse both sides; or, with a side collapsed, bring back both."""
        collapse = not (self.collapsed(LEFT) or self.collapsed(RIGHT))
        for side in (LEFT, RIGHT):
            self.set_collapsed(side, collapse)

    def _sync(self) -> None:
        keys = input_preferences().effective_keys(TOGGLE_COMMAND_ID)
        both = f" ({' or '.join(keys)}: both sides)" if keys else ""
        for side in (LEFT, RIGHT):
            button = self.collapse_button(side)
            if button is not None:
                button.setToolTip(f"Collapse the {side} panels to a strip of their buttons{both}")
        for side, action in self.actions.items():
            action.setChecked(self.collapsed(side))
