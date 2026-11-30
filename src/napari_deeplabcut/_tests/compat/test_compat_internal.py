"""Internal unit tests for compat module logic. Does not check actual napari integration."""

#  src/napari_deeplabcut/_tests/compat/test_compat_internal.py
from __future__ import annotations

from types import SimpleNamespace

from napari_deeplabcut.napari_compat import apply_points_layer_ui_tweaks, install_add_wrapper


def test_apply_points_layer_ui_tweaks_returns_none_when_viewer_shape_is_missing():
    viewer = SimpleNamespace(window=SimpleNamespace(_qt_viewer=SimpleNamespace()))
    layer = SimpleNamespace(metadata={})

    result = apply_points_layer_ui_tweaks(
        viewer,
        layer,
        dropdown_cls=object,
        plt_module=SimpleNamespace(colormaps=[]),
    )

    assert result is None


def test_install_add_wrapper_calls_add_impl_and_schedule_recolor():
    calls = []

    class Layer:
        pass

    layer = Layer()

    def add_impl(*args, **kwargs):
        calls.append(("add_impl", args, kwargs))
        return "added"

    def schedule_recolor(obj):
        calls.append(("schedule_recolor", obj))

    install_add_wrapper(layer, add_impl=add_impl, schedule_recolor=schedule_recolor)

    result = layer.add(1, 2, kind="point")

    assert result == "added"
    assert calls[0] == ("add_impl", (1, 2), {"kind": "point"})
    assert calls[1] == ("schedule_recolor", layer)


def test_install_add_wrapper_swallows_schedule_recolor_errors():
    class Layer:
        pass

    layer = Layer()
    add_called = []

    def add_impl(*args, **kwargs):
        add_called.append((args, kwargs))
        return 123

    def schedule_recolor(_layer):
        raise RuntimeError("boom")

    install_add_wrapper(layer, add_impl=add_impl, schedule_recolor=schedule_recolor)

    assert layer.add("x") == 123
    assert add_called == [(("x",), {})]
