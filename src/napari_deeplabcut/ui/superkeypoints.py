"""Mapping a project's bodyparts to a SuperAnimal's keypoints.

Offered when the project's config.yaml has ``SuperAnimalConversionTables`` (a keypoint
layer's conversion tables, core/layer_record.py): the button first shows the
SuperAnimal's keypoint diagram with the project's bodyparts placed on it; once the user
has moved them onto the matching keypoints, it writes the mapping back to config.yaml.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import numpy as np
from napari.layers import Points
from qtpy.QtWidgets import QPushButton, QWidget

from napari_deeplabcut.core import io, keypoints
from napari_deeplabcut.core.layer_record import conversion_tables, keypoint_schema, record_of
from napari_deeplabcut.core.layers import get_first_points_layer, get_points_layer_with_tables


class SuperkeypointMapping:
    """The "Load superkeypoints diagram" / "Map keypoints" button and what it does."""

    def __init__(self, viewer, *, recolor: Callable[[Points], None], parent: QWidget | None = None) -> None:
        self.viewer = viewer
        self._recolor = recolor
        self._super_animal: str | None = None
        self.button = QPushButton("Load superkeypoints diagram", parent)
        self.button.clicked.connect(self._clicked)
        self.button.hide()

    def offer_for(self, layer: Points) -> None:
        """Show the button when layer's project has conversion tables."""
        if conversion_tables(layer):
            self.button.show()

    def _clicked(self) -> None:
        if self._super_animal is None:
            self.load_diagram()
        else:
            self.map_keypoints(self._super_animal)

    def load_diagram(self) -> None:
        """Show the SuperAnimal's keypoint diagram, with the project's bodyparts placed on it.

        Offered when the project's config.yaml has ``SuperAnimalConversionTables``
        (the reader puts the table in the layer's ``tables`` metadata).
        """
        points_layer = get_first_points_layer(self.viewer)
        if points_layer is None:
            return

        tables = deepcopy(conversion_tables(points_layer))
        if not tables:
            return

        super_animal, table = tables.popitem()
        image = io.load_superkeypoints_diagram(super_animal)
        self.viewer.add_image(image, name=f"{super_animal} keypoint diagram", metadata={"super_animal": super_animal})
        superkpts_dict = io.load_superkeypoints(super_animal)
        xy = []
        labels = []
        for kpt_ref, kpt_super in table.items():
            xy.append([0.0, *superkpts_dict[kpt_super]])
            labels.append(kpt_ref)
        points_layer.data = np.array(xy)
        properties = deepcopy(points_layer.properties)
        properties["label"] = np.array(labels)
        points_layer.properties = properties
        self._recolor(points_layer)
        self._super_animal = super_animal
        self.button.setText("Map keypoints")

    def map_keypoints(self, super_animal: str) -> None:
        """Match the bodyparts, as placed on the diagram, to the nearest SuperAnimal keypoints.

        The mapping is written to config.yaml's ``SuperAnimalConversionTables``.
        """
        points_layer = get_points_layer_with_tables(self.viewer)
        if points_layer is None or not np.any(points_layer.data):
            return

        xy = points_layer.data[:, 1:3]
        superkpts_dict = io.load_superkeypoints(super_animal)
        xy_ref = np.asarray(list(superkpts_dict.values()), dtype=float)
        neighbors = keypoints.find_nearest_neighbors(xy, xy_ref)
        found = neighbors != -1
        if not np.any(found):
            return

        project_path = record_of(points_layer).project
        if project_path is None:
            self.viewer.status = "This keypoint layer has no project: the keypoint mapping cannot be saved"
            return
        config_path = str(Path(project_path) / "config.yaml")
        if not Path(config_path).is_file():
            self.viewer.status = f"No config.yaml in {project_path}: the keypoint mapping cannot be saved"
            return
        cfg = io.load_config(config_path)
        conversion_tables = cfg.get("SuperAnimalConversionTables", {})
        hdr = keypoint_schema(points_layer)
        if hdr is None:
            return
        bdprts_map = map(str, hdr.bodyparts)
        conversion_tables[super_animal] = dict(
            zip(
                bdprts_map,  # Needed to fix an ugly yaml RepresenterError
                map(str, list(np.array(list(superkpts_dict))[neighbors[found]])),
                strict=False,
            )
        )
        cfg["SuperAnimalConversionTables"] = conversion_tables
        io.write_config(config_path, cfg)
        self.viewer.status = "Mapping to superkeypoint set successfully saved"
