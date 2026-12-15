"""Asking how to apply a config.yaml or project.toml opened while keypoint layers are open.

The lifecycle manager (core/layer_lifecycle/merge.py) asks its decision provider; this is
the Keypoint controls' one. A schema that adds no keypoints is applied without asking.
"""

from __future__ import annotations

from napari.layers import Points
from qtpy.QtWidgets import QMessageBox, QWidget

from napari_deeplabcut.core.layer_lifecycle import PlaceholderConfigAction


class ConfigMergeDialog:
    """The decision provider that asks the user (PlaceholderConfigDecisionProvider)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        self._parent = parent

    def resolve_placeholder_config_action(
        self,
        *,
        placeholder_layer: Points,
        managed_layers: tuple[Points, ...],
        added_keypoints: tuple[str, ...],
        message: str,
    ) -> PlaceholderConfigAction:
        """Ask the user how to handle insertion of a config placeholder layer."""

        # If there are no actually new keypoints, apply silently to current.
        if not added_keypoints:
            return PlaceholderConfigAction.APPLY_TO_CURRENT

        title = "New keypoints found in config"

        keypoints_text = ", ".join(added_keypoints)
        intro = f"The loaded config adds new keypoint{'s' if len(added_keypoints) > 1 else ''}: {keypoints_text}."

        body = (
            "\n\nChoose how to handle this:\n\n"
            "• Apply to current\n"
            "  Update the current keypoints layer with the config,\n"
            "  keep the current layer visible,\n"
            "  and remove the temporary placeholder layer.\n\n"
            "• Keep both\n"
            "  Keep the current layer unchanged\n"
            "  and keep the new layer as a separate layer.\n\n"
            "• Cancel\n"
            "  Discard the temporary placeholder layer and make no changes.\n"
        )

        msg = QMessageBox(self._parent)
        msg.setIcon(QMessageBox.Icon.Question)
        msg.setWindowTitle(title)
        msg.setText(intro + body)

        apply_btn = msg.addButton("Apply to current", QMessageBox.ButtonRole.AcceptRole)
        keep_both_btn = msg.addButton("Keep both", QMessageBox.ButtonRole.ActionRole)
        msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)

        msg.setDefaultButton(apply_btn)
        msg.exec()

        clicked = msg.clickedButton()
        if clicked is apply_btn:
            return PlaceholderConfigAction.APPLY_TO_CURRENT
        if clicked is keep_both_btn:
            return PlaceholderConfigAction.KEEP_AS_SEPARATE_LAYER

        return PlaceholderConfigAction.CANCEL
