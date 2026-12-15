from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from napari_deeplabcut.core.dataframes import (
    form_df_from_validated,
    guarantee_multiindex_rows,
    harmonize_keypoint_column_index,
    merge_multiple_scorers,
)
from napari_deeplabcut.core.models import DLCHeaderModel, PointsMetadata
from napari_deeplabcut.core.schemas import PointsWriteInputModel

# -----------------------------------------------------------------------------
# Helpers: create DLC-like column MultiIndex
# -----------------------------------------------------------------------------


def cols_3level(scorer="S", bodyparts=("bp1",), coords=("x", "y")) -> pd.MultiIndex:
    """Classic single-animal DLC layout often appears as 3-level columns. [1](https://github.com/DeepLabCut/DeepLabCut/issues/3072)"""
    return pd.MultiIndex.from_product(
        [[scorer], list(bodyparts), list(coords)],
        names=["scorer", "bodyparts", "coords"],
    )


def cols_4level(scorer="S", individuals=("",), bodyparts=("bp1",), coords=("x", "y")) -> pd.MultiIndex:
    """Multi-animal DLC layout is 4-level columns (and some pipelines may store empty individuals for single-animal). [1](https://github.com/DeepLabCut/DeepLabCut/issues/3072)"""
    return pd.MultiIndex.from_product(
        [[scorer], list(individuals), list(bodyparts), list(coords)],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )


def make_points_ctx(
    *,
    header_cols: pd.MultiIndex,
    scorer: str = "S",
    # napari points data: [frame, y, x]
    points_data: np.ndarray,
    labels: list[str],
    ids: list[str],
    likelihood: list[float] | None = None,
    paths: list[str] | None = None,
) -> PointsWriteInputModel:
    """Build a real PointsWriteInputModel from schemas.py."""
    meta = PointsMetadata(
        header=DLCHeaderModel(columns=header_cols),
        paths=paths,
    )
    ctx = PointsWriteInputModel(
        points={"data": points_data},
        meta=meta,
        props={"label": labels, "id": ids, "likelihood": likelihood},
    )
    return ctx


# -----------------------------------------------------------------------------
# 1) guarantee_multiindex_rows
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("sep_path", ["labeled-data/test/img000.png", r"labeled-data\test\img000.png"])
def test_guarantee_multiindex_rows_splits_string_index(sep_path):
    df = pd.DataFrame([[1.0]], columns=[("S", "bp1", "x")], index=[sep_path])
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["scorer", "bodyparts", "coords"])

    guarantee_multiindex_rows(df)
    assert isinstance(df.index, pd.MultiIndex)
    assert df.index.to_list()[0][-1] == "img000.png"


def test_guarantee_multiindex_rows_leaves_numeric_index_unchanged():
    df = pd.DataFrame([[1.0]], columns=[("S", "bp1", "x")], index=[0])
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["scorer", "bodyparts", "coords"])

    guarantee_multiindex_rows(df)
    # numeric index should remain (TypeError branch)
    assert not isinstance(df.index, pd.MultiIndex)


def test_guarantee_multiindex_rows_empty_df_is_noop():
    df = pd.DataFrame(columns=["x", "y"])
    guarantee_multiindex_rows(df)
    assert len(df.index) == 0
    assert not isinstance(df.index, pd.MultiIndex)


# -----------------------------------------------------------------------------
# 2) harmonize_keypoint_column_index
# -----------------------------------------------------------------------------


def test_harmonize_keypoint_column_index_upgrades_3_to_4_with_empty_individuals():
    df = pd.DataFrame([[1.0, 2.0]], columns=cols_3level(bodyparts=("bp1",), coords=("x", "y")), index=["img000.png"])
    out = harmonize_keypoint_column_index(df)

    assert out.columns.nlevels == 4
    assert out.columns.names == ["scorer", "individuals", "bodyparts", "coords"]
    assert set(out.columns.get_level_values("individuals")) == {""}


def test_harmonize_keypoint_column_index_keeps_4level_and_sets_names():
    df = pd.DataFrame(
        [[1.0, 2.0]],
        columns=cols_4level(individuals=("animal1",), bodyparts=("bp1",), coords=("x", "y")),
        index=["img000.png"],
    )
    out = harmonize_keypoint_column_index(df)
    assert out.columns.nlevels == 4
    assert out.columns.names == ["scorer", "individuals", "bodyparts", "coords"]


# -----------------------------------------------------------------------------
# 3) align_old_new should be stable for 3-level vs 4-level mixes
# -----------------------------------------------------------------------------


# Overwrite conflict detection uses harmonized index to avoid (Multi)Index mismatches


# -----------------------------------------------------------------------------
# 4) keypoint_conflicts DLC semantics
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 5) harmonize_keypoint_row_index: collapse deep index to basenames when overlap is high
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 6) merge_multiple_scorers
# -----------------------------------------------------------------------------


def test_merge_multiple_scorers_picks_highest_likelihood_when_present():
    """
    DLC output often includes likelihood per keypoint, per frame. [1](https://github.com/DeepLabCut/DeepLabCut/issues/3072)
    If multiple scorers exist, merge should keep the max-likelihood annotation.
    """
    cols = pd.MultiIndex.from_product(
        [["A", "B"], ["bp1"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    df = pd.DataFrame(
        [
            [10, 20, 0.1, 100, 200, 0.9],  # frame0 -> pick B
            [11, 21, 0.8, 101, 201, 0.2],  # frame1 -> pick A
        ],
        columns=cols,
        index=[0, 1],
    )

    out = merge_multiple_scorers(df)
    assert out.shape == (2, 3)
    assert np.allclose(out.to_numpy()[0], [100, 200, 0.9], equal_nan=True)
    assert np.allclose(out.to_numpy()[1], [11, 21, 0.8], equal_nan=True)


def test_merge_multiple_scorers_all_nan_likelihood_does_not_crash():
    cols = pd.MultiIndex.from_product(
        [["A", "B"], ["bp1"], ["x", "y", "likelihood"]],
        names=["scorer", "bodyparts", "coords"],
    )
    df = pd.DataFrame([[np.nan] * 6], columns=cols, index=[0])

    out = merge_multiple_scorers(df)
    assert out.shape == (1, 3)
    assert np.isnan(out.to_numpy()).all()


def test_merge_multiple_scorers_without_likelihood_picks_first_scorer():
    cols = pd.MultiIndex.from_product(
        [["A", "B"], ["bp1"], ["x", "y"]],
        names=["scorer", "bodyparts", "coords"],
    )
    df = pd.DataFrame([[10, 20, 100, 200]], columns=cols, index=[0])
    out = merge_multiple_scorers(df)

    assert set(out.columns.get_level_values("scorer")) == {"A"}
    assert out.to_numpy().tolist() == [[10, 20]]


# -----------------------------------------------------------------------------
# 7) form_df_from_validated (writer-facing) using real schemas
# -----------------------------------------------------------------------------


def test_form_df_from_validated_writes_xy_in_dlc_order_and_maps_paths_index():
    """
    PointsDataModel converts napari [frame,y,x] -> DLC [x,y].
    When meta.paths is present, df index should be replaced with those path keys.
    """
    header = cols_4level(scorer="S", individuals=("",), bodyparts=("bp1",), coords=("x", "y"))
    ctx = make_points_ctx(
        header_cols=header,
        points_data=np.array([[0.0, 44.0, 55.0]]),  # frame=0, y=44, x=55
        labels=["bp1"],
        ids=[""],
        likelihood=None,
        paths=["labeled-data/test/img000.png"],
    )

    df = form_df_from_validated(ctx)

    # Index should become path string (then guarantee_multiindex_rows may split it)
    assert isinstance(df.index, pd.MultiIndex)
    assert df.index.to_list()[0][-1] == "img000.png"

    # Ensure x,y written correctly
    # Column selection: (scorer, individuals, bodyparts, coords)
    assert df.loc[df.index[0], ("S", "", "bp1", "x")] == 55.0
    assert df.loc[df.index[0], ("S", "", "bp1", "y")] == 44.0


def test_form_df_from_validated_accepts_3level_header_and_preserves_values():
    """
    DLC still uses both 3-level (single-animal) and 4-level (multi-animal) headers in the wild. [1](https://github.com/DeepLabCut/DeepLabCut/issues/3072)
    Our writer must accept a 3-level header and must not lose semantic meaning.
    The current implementation upgrades to 4-level with individuals="".
    """
    header3 = cols_3level(scorer="S", bodyparts=("bp1",), coords=("x", "y"))
    ctx = make_points_ctx(
        header_cols=header3,
        points_data=np.array([[0.0, 44.0, 55.0]]),
        labels=["bp1"],
        ids=[""],  # single-animal sentinel
        likelihood=None,
        paths=["labeled-data/test/img000.png"],
    )

    df = form_df_from_validated(ctx)
    assert isinstance(df.columns, pd.MultiIndex)

    if df.columns.nlevels == 3:
        assert df.columns.names == ["scorer", "bodyparts", "coords"]
        assert df.loc[df.index[0], ("S", "bp1", "x")] == 55.0
        assert df.loc[df.index[0], ("S", "bp1", "y")] == 44.0
    else:
        assert df.columns.nlevels == 4
        assert df.columns.names == ["scorer", "individuals", "bodyparts", "coords"]
        assert set(df.columns.get_level_values("individuals")) == {""}
        assert df.loc[df.index[0], ("S", "", "bp1", "x")] == 55.0
        assert df.loc[df.index[0], ("S", "", "bp1", "y")] == 44.0


def test_form_df_from_validated_raises_when_header_reindex_drops_all_finite_points():
    """
    The function has an invariant: if layer has finite points, df must retain finite coords.
    We trigger mismatch by giving a header that does NOT include the labeled bodypart.
    """
    header = cols_4level(scorer="S", individuals=("",), bodyparts=("DIFFERENT_BP",), coords=("x", "y"))
    ctx = make_points_ctx(
        header_cols=header,
        points_data=np.array([[0.0, 44.0, 55.0]]),
        labels=["bp1"],  # not present in header -> reindex wipes coords
        ids=[""],
        likelihood=None,
        paths=["labeled-data/test/img000.png"],
    )

    with pytest.raises(RuntimeError, match="Writer produced no finite coordinates"):
        _ = form_df_from_validated(ctx)


# -----------------------------------------------------------------------------
# 8) complete_df_for_save: expand sparse napari data to full editable save scope
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 9) merge_save_df: NaN merge policy and row harmonization
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 10) keypoint_deletions and keypoint_conflicts(include_deletions=True)
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 11) build_overwrite_conflict_report: separate modified vs deleted entries
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 12) Regression: deleting a point clears it after completing + merging save df
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# 13) drop_likelihood_columns
# -----------------------------------------------------------------------------
