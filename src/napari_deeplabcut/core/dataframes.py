# src/napari_deeplabcut/core/dataframes.py

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pydantic import ValidationError

from napari_deeplabcut.core import schemas as dlc_schemas
from napari_deeplabcut.core.models import PointsMetadata
from napari_deeplabcut.core.schemas import DLCHeaderModel, PointsWriteInputModel

logger = logging.getLogger(__name__)


def restore_dlc_on_disk_header_shape(
    df: pd.DataFrame, header: DLCHeaderModel, *, is_ma_project: bool | None = None
) -> pd.DataFrame:
    """
    Args:
        df: DataFrame with arbitrary column structure produced from napari Points + metadata.
        header: Authoritative DLCHeaderModel that defines the expected column structure on disk.
        is_ma_project: Optional boolean indicating if the project is multi-animal based on DLC config.

    Restore the DataFrame column structure to match the authoritative DLC header
    that should be used on disk.

    - If the logical target is single-animal, collapse an empty 'individuals' level.
    - Reindex to the authoritative header order.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    df_out = df.copy()

    # If is_ma_project is not provided, let the header report the format.
    if is_ma_project is None:
        is_ma_project = not header.is_single_animal

    # If the logical target is single-animal, collapse an empty 'individuals' level.
    if not is_ma_project:
        # If the normalized dataframe has an empty individuals level, collapse it.
        if df_out.columns.nlevels == 4 and "individuals" in (df_out.columns.names or []):
            inds = pd.Index(df_out.columns.get_level_values("individuals")).astype(str)
            non_empty_inds = {x for x in inds if x != ""}
            if non_empty_inds:
                raise ValueError(
                    "Refusing to write single-animal format because dataframe contains "
                    f"non-empty individuals: {sorted(non_empty_inds)}"
                )

            df_out = df_out.droplevel("individuals", axis=1)
            df_out.columns = df_out.columns.set_names(["scorer", "bodyparts", "coords"])

        # Reindex to the original authoritative 3-level header order
        try:
            # For an SA header, header.columns is the original 3-level tuples
            target_cols = pd.MultiIndex.from_tuples(
                header.columns,
                names=header.names or ["scorer", "bodyparts", "coords"],
            )
            df_out = df_out.reindex(target_cols, axis=1)
        except Exception:
            logger.debug("Could not reindex collapsed SA dataframe to authoritative header", exc_info=True)

        return df_out

    # Multi-animal: use canonical 4-level ordering
    try:
        target_cols = header.as_multiindex()
        df_out = df_out.reindex(target_cols, axis=1)
    except Exception:
        logger.debug("Could not reindex MA dataframe to authoritative header", exc_info=True)

    return df_out


def merge_multiple_scorers(df: pd.DataFrame) -> pd.DataFrame:
    """
    If df has multiple scorers in its column MultiIndex, merge them.

    - If likelihood exists, keep the scorer with max likelihood per keypoint/frame.
    - Else, pick the first scorer deterministically.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    n_frames = df.shape[0]
    cols = df.columns
    names = list(cols.names or [])

    # Identify scorer level
    scorer_level = "scorer" if "scorer" in names else 0
    scorers = list(dict.fromkeys(cols.get_level_values(scorer_level).astype(str).tolist()))
    n_scorers = len(scorers)
    if n_scorers <= 1:
        return df

    # Identify coords level
    coords_level = "coords" if "coords" in names else (cols.nlevels - 1)
    coords_vals = cols.get_level_values(coords_level).astype(str).tolist()
    has_likelihood = "likelihood" in set(coords_vals)

    # Helper: take columns for a given scorer
    def _cols_for_scorer(scorer: str) -> pd.MultiIndex:
        mask = cols.get_level_values(scorer_level).astype(str) == str(scorer)
        return cols[mask]

    if has_likelihood:
        # Ensure each scorer block has same column ordering/shape
        cols0 = _cols_for_scorer(scorers[0])
        per_scorer = len(cols0)
        if per_scorer == 0:
            return df

        # If other scorers don't match shape, fall back to first scorer
        for s in scorers[1:]:
            if len(_cols_for_scorer(s)) != per_scorer:
                logger.debug("Scorer column blocks differ in size; falling back to first scorer.")
                return df.loc[:, cols0]

        # Stack scorer axis -> (n_frames, n_scorers, per_scorer)
        data = df.to_numpy(copy=True).reshape((n_frames, n_scorers, per_scorer))

        # We need likelihood position within per_scorer block.
        # Find likelihood columns within the first scorer block:
        coords0 = cols0.get_level_values(coords_level).astype(str).to_numpy()
        like_mask = coords0 == "likelihood"
        if not np.any(like_mask):
            # coords said likelihood exists, but not in the first scorer block - fallback
            return df.loc[:, cols0]

        # Reshape per keypoint: assume (x, y, likelihood) triplets per keypoint.
        # We infer n_keypoints from number of likelihood entries.
        n_keypoints = int(np.sum(like_mask))
        # Triplet width is per_scorer / n_keypoints if structured, but be defensive:
        triplet = per_scorer // max(1, n_keypoints)
        if triplet < 3:
            # Not in expected (x,y,likelihood) shape; fallback
            return df.loc[:, cols0]

        data3 = data.reshape((n_frames, n_scorers, n_keypoints, triplet))

        # likelihood is assumed at index 2 in each triplet (legacy DLC layout)
        try:
            idx = np.nanargmax(data3[..., 2], axis=1)
        except ValueError:  # All-NaN slice encountered
            mask = np.isnan(data3[..., 2]).all(axis=1, keepdims=True)
            mask = np.broadcast_to(mask[..., None], data3.shape)
            data3[mask] = -1
            idx = np.nanargmax(data3[..., 2], axis=1)
            data3[mask] = np.nan

        data_best = data3[np.arange(n_frames)[:, None], idx, np.arange(n_keypoints)]
        data_best = data_best.reshape((n_frames, -1))

        # Output columns: use first scorer block columns (structure preserved)
        out_cols = cols0[: data_best.shape[1]]
        return pd.DataFrame(data_best, index=df.index, columns=out_cols)

    # No likelihood: pick first scorer deterministically
    cols0 = _cols_for_scorer(scorers[0])
    return df.loc[:, cols0]


def guarantee_multiindex_rows(df: pd.DataFrame) -> None:
    """Ensure that DataFrame rows are a MultiIndex of path components.
    Legacy DLC data may use an index with pathto/video/file.png strings as Index.
    The new format uses a MultiIndex with each path component as a level.
    """
    if len(df.index) == 0:
        return

    # Make paths platform-agnostic if they are not already
    if not isinstance(df.index, pd.MultiIndex):  # Backwards compatibility
        path = df.index[0]
        try:
            sep = "/" if "/" in path else "\\"
            splits = tuple(df.index.str.split(sep))
            df.index = pd.MultiIndex.from_tuples(splits)
        except TypeError:  # Ignore numerical index of frame indices
            pass


def form_df_from_validated(ctx: PointsWriteInputModel) -> pd.DataFrame:
    """Create a DLC-style DataFrame from validated napari points + metadata."""
    header = ctx.meta.header  # DLCHeaderModel (validated)
    props = ctx.props

    # DLC expects x,y columns; ctx.points.xy_dlc converts napari [y,x] -> [x,y]
    temp_df = pd.DataFrame(ctx.points.xy_dlc, columns=["x", "y"])
    temp_df["bodyparts"] = props.label
    temp_df["individuals"] = props.id
    temp_df["inds"] = ctx.points.frame_inds
    temp_df["likelihood"] = props.likelihood if props.likelihood is not None else 1.0

    temp_df["scorer"] = header.scorer or "unknown"

    # Mark rows that have actual coords
    temp_df["_has_xy"] = temp_df[["x", "y"]].notna().all(axis=1)

    # Sort so that rows WITH coords come last (so keep="last" keeps them)
    temp_df = temp_df.sort_values("_has_xy")

    # Drop duplicates on the key that defines a unique keypoint observation
    temp_df = temp_df.drop_duplicates(
        subset=["scorer", "individuals", "bodyparts", "inds"],
        keep="last",
    )
    temp_df = temp_df.drop(columns="_has_xy")

    df = temp_df.set_index(["scorer", "individuals", "bodyparts", "inds"]).stack()
    df.index.set_names("coords", level=-1, inplace=True)
    df = df.unstack(["scorer", "individuals", "bodyparts", "coords"])
    df.index.name = None

    logger.debug("Before reindex: cols nlevels %s, names %s", df.columns.nlevels, df.columns.names)

    df = harmonize_keypoint_column_index(df)
    hdr_cols = canonical_keypoint_columns_from_header(ctx.meta.header)

    logger.debug("header cols nlevels %s, names %s", hdr_cols.nlevels, hdr_cols.names)

    df = df.reindex(hdr_cols, axis=1)

    logger.debug("After reindex: cols nlevels %s, names %s", df.columns.nlevels, df.columns.names)
    logger.debug(
        "header cols nlevels %s, names %s",
        hdr_cols.nlevels,
        hdr_cols.names,
    )

    # Replace integer frame index with path keys if available
    if ctx.meta.paths:
        df.index = [ctx.meta.paths[i] for i in df.index]

    guarantee_multiindex_rows(df)

    # Writer invariant: if there are finite points in the layer, df must contain finite coords
    layer_xy = np.asarray(ctx.points.xy_dlc)  # (N, 2) in [x,y]
    n_layer = np.isfinite(layer_xy).all(axis=1).sum()

    # Count finite values in df (x/y columns only)
    n_df = np.isfinite(df.to_numpy()).sum()

    if n_layer > 0 and n_df == 0:
        raise RuntimeError(
            "Writer produced no finite coordinates although layer contains finite points. "
            "Likely a header/column MultiIndex mismatch during reindex."
        )

    return df


def harmonize_keypoint_column_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DLC keypoints columns are a 4-level MultiIndex with individuals inserted if missing."""
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    cols = df.columns

    # Already 4 levels: try to ensure correct names
    if cols.nlevels == 4:
        # set_names is safe even if already correct
        df2 = df.copy()
        df2.columns = cols.set_names(["scorer", "individuals", "bodyparts", "coords"])
        return df2

    # Single animal 3-level: (scorer, bodyparts, coords) -> insert individuals=""
    # THIS IS ONLY FOR INTERNAL COMPARISONS; we do NOT want to write an SA header
    # with an empty individuals level to disk.
    if cols.nlevels == 3:
        # We only insert individuals if it looks like the DLC pattern
        # (names might be missing/None depending on earlier ops)
        list(cols.names)
        # accept either correct names or unknown names
        # but we assume order is scorer/bodyparts/coords
        frame = cols.to_frame(index=False)

        # If names are already scorer/bodyparts/coords, this is perfect.
        # If not, we still insert individuals at position 1.
        frame.insert(1, "individuals", "")

        df2 = df.copy()
        df2.columns = pd.MultiIndex.from_frame(frame, names=["scorer", "individuals", "bodyparts", "coords"])
        return df2

    # Other nlevels not expected: leave unchanged
    return df


def canonical_keypoint_columns_from_header(header: DLCHeaderModel) -> pd.MultiIndex:
    """
    Return the canonical internal keypoint column index for save/merge/conflict logic.

    Internally we normalize DLC columns to 4 levels:
        scorer / individuals / bodyparts / coords
    even for single-animal projects, where individuals is represented as "".
    Final on-disk shape is restored later by restore_dlc_on_disk_header_shape().
    """
    cols = header.as_multiindex()

    if not isinstance(cols, pd.MultiIndex):
        raise TypeError("DLC header columns must be a pandas MultiIndex.")

    # Single-animal DLC header: scorer / bodyparts / coords
    if cols.nlevels == 3:
        frame = cols.to_frame(index=False)

        # Be defensive about unnamed levels. We assume DLC order:
        # scorer, bodyparts, coords.
        frame.columns = ["scorer", "bodyparts", "coords"]
        frame.insert(1, "individuals", "")

        return pd.MultiIndex.from_frame(
            frame,
            names=["scorer", "individuals", "bodyparts", "coords"],
        )

    # Multi-animal DLC header: scorer / individuals / bodyparts / coords
    if cols.nlevels == 4:
        return cols.set_names(["scorer", "individuals", "bodyparts", "coords"])

    raise ValueError(f"Unsupported DLC header column depth. Expected 3 or 4 levels, got {cols.nlevels}.")


def form_df(
    points_data,
    layer_metadata: dict,
    layer_properties: dict,
) -> pd.DataFrame:
    """
    Form a DataFrame from points data + layer metadata, structured according to DLC conventions.

    Arguments
    ---------
    points_data:
        array-like of shape (N, 3) in napari-style [frame, y, x]
    layer_metadata:
        dict that must contain at least: 'header' (DLCHeaderModel), optional 'paths'
    layer_properties:
        dict that must contain: 'label', 'id', optional 'likelihood'
    """
    layer_metadata = layer_metadata or {}
    layer_properties = layer_properties or {}

    # -----------------------------
    # 1) Normalize/wrap header
    # -----------------------------
    header_obj = layer_metadata.get("header", None)
    if header_obj is None:
        raise KeyError("layer_metadata['header'] is required to write DLC keypoints.")

    if isinstance(header_obj, dict) and "columns" in header_obj:
        header_model = DLCHeaderModel.model_validate(header_obj)
    elif isinstance(header_obj, DLCHeaderModel):
        header_model = header_obj
    else:
        # Accept a DLCHeaderModel-like object (has .columns)
        cols = getattr(header_obj, "columns", None)
        if cols is None:
            raise TypeError("layer_metadata['header'] must be a DLCHeaderModel or an object with a .columns attribute.")
        header_model = DLCHeaderModel(columns=cols)

    # Build a PointsMetadata model from the layer_metadata dict,
    # but replace raw header with our DLCHeaderModel wrapper.
    meta_payload = dict(layer_metadata)
    meta_payload["header"] = header_model
    pts_meta = PointsMetadata.model_validate(meta_payload)

    # -----------------------------
    # 2) Fill missing likelihood (preserve old behavior)
    # -----------------------------
    # Writing assumes a likelihood column: missing or None means 1.0 for every point.
    n = np.asarray(points_data).shape[0] if points_data is not None else 0
    props_payload = dict(layer_properties)
    if props_payload.get("likelihood", None) is None:
        props_payload["likelihood"] = [1.0] * n

    # -----------------------------
    # 3) Validate with dedicated schemas
    # -----------------------------
    try:
        points = dlc_schemas.PointsDataModel.model_validate({"data": points_data})
        props = dlc_schemas.KeypointPropertiesModel.model_validate(props_payload)
        ctx = dlc_schemas.PointsWriteInputModel.model_validate({"points": points, "meta": pts_meta, "props": props})
    except ValidationError as e:
        raise ValueError(f"Invalid keypoint write inputs: {e}") from e

    # -----------------------------
    # 4) Delegate transformation
    # -----------------------------
    df = form_df_from_validated(ctx)

    guarantee_multiindex_rows(df)
    return df
