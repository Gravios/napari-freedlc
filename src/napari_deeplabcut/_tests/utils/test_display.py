import pytest

from napari_deeplabcut.utils.display import forwarded_display

SSH = {"SSH_CONNECTION": "10.0.0.2 51000 10.0.0.9 22"}


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({**SSH, "DISPLAY": "localhost:16.0"}, "localhost:16.0"),  # ssh -X, X11UseLocalhost yes
        ({**SSH, "DISPLAY": "server:10"}, "server:10"),  # X11UseLocalhost no
        ({**SSH, "DISPLAY": ":0"}, None),  # the machine's own X server
        ({**SSH, "DISPLAY": ":10.0"}, None),  # a remote-desktop session started on the machine
        ({**SSH, "DISPLAY": "localhost:2.0"}, None),  # below sshd's offset: not a forwarded display
        ({"DISPLAY": "localhost:16.0"}, None),  # no SSH session
        ({**SSH, "DISPLAY": "localhost:16.0", "WAYLAND_DISPLAY": "wayland-0"}, None),
        ({**SSH}, None),
    ],
)
def test_forwarded_display(environ, expected):
    assert forwarded_display(environ, "linux") == expected


def test_only_linux_is_checked():
    assert forwarded_display({**SSH, "DISPLAY": "localhost:16.0"}, "darwin") is None
