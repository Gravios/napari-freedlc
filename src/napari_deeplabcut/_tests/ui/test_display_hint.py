import napari_deeplabcut.ui.display_hint as hint


def test_the_note_shows_once_when_the_display_is_forwarded(monkeypatch):
    shown = []
    monkeypatch.setattr(hint, "_shown", False)
    monkeypatch.setattr(hint, "DISPLAY_HINT_ENABLED", True)
    monkeypatch.setattr(hint, "forwarded_display", lambda: "localhost:16.0")
    monkeypatch.setattr(hint, "show_info", shown.append)

    assert hint.show_display_hint_once()
    assert not hint.show_display_hint_once()
    assert len(shown) == 1 and "DISPLAY=localhost:16.0" in shown[0]


def test_no_note_on_a_local_display_or_when_turned_off(monkeypatch):
    shown = []
    monkeypatch.setattr(hint, "show_info", shown.append)
    monkeypatch.setattr(hint, "_shown", False)
    monkeypatch.setattr(hint, "forwarded_display", lambda: None)
    assert not hint.show_display_hint_once()

    monkeypatch.setattr(hint, "_shown", False)
    monkeypatch.setattr(hint, "DISPLAY_HINT_ENABLED", False)
    monkeypatch.setattr(hint, "forwarded_display", lambda: "localhost:16.0")
    assert not hint.show_display_hint_once()
    assert shown == []
