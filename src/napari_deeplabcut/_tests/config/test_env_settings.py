"""Integer settings read from the environment (config/utils.py)."""

from __future__ import annotations

import pytest

from napari_deeplabcut.config.utils import _get_int_env


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, 7), ("12", 12), ("not a number", 7), ("-3", 1), ("0", 1)],
)
def test_an_int_from_the_environment_falls_back_and_respects_the_minimum(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("NDLC_TEST_INT", raising=False)
    else:
        monkeypatch.setenv("NDLC_TEST_INT", raw)
    assert _get_int_env("NDLC_TEST_INT", 7, minimum=1) == expected


def test_without_a_minimum_any_int_is_taken(monkeypatch):
    monkeypatch.setenv("NDLC_TEST_INT", "-3")
    assert _get_int_env("NDLC_TEST_INT", 7) == -3
