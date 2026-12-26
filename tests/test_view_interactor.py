"""Tests of the VTK trackball-camera mouse mapping on Newton's real Camera."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("newton")
pytest.importorskip("pyglet")

from newton._src.viewer.camera import Camera
from pyglet.window import key, mouse

from monai_physio.view.interactor import TrackballInteractor, view_ray

_WIDTH, _HEIGHT = 1000.0, 500.0


class _Window:
    def get_size(self) -> tuple[int, int]:
        return int(_WIDTH), int(_HEIGHT)


class _Gui:
    """The gui methods the interactor replaces or calls, with Newton's signatures."""

    def __init__(self) -> None:
        self._camera_drag_buttons = 0
        self.ignore = False
        self.pressed: list[int] = []
        self.is_available = False
        self.handle_mouse_press = self._newton_press

    def _newton_press(
        self,
        x: float,
        y: float,
        button: int,
        to_framebuffer_coords: Any,
        modifiers: int = 0,
    ) -> None:
        self.pressed.append(button)
        if button in (mouse.LEFT, mouse.MIDDLE):
            self._camera_drag_buttons |= button

    def handle_mouse_drag(self, *args: Any) -> None:
        """Newton's drag handling, which the interactor replaces."""

    def handle_mouse_scroll(self, *args: Any) -> None:
        """Newton's wheel handling, which the interactor replaces."""

    def should_ignore_mouse_input(
        self,
        allow_active_pick_drag: bool = False,
        *,
        allow_active_camera_drag: bool = False,
    ) -> bool:
        return self.ignore and not allow_active_camera_drag


class _Viewer:
    def __init__(self) -> None:
        self.camera = Camera(width=1000, height=500, up_axis="Z", pos=(0.0, -3.0, 0.0))
        self.camera.yaw = 90.0
        self.camera.pitch = 0.0
        self.camera.set_pivot((0.0, 0.0, 0.0))
        self.gui = _Gui()
        self.renderer = type("R", (), {"window": _Window()})()
        self._camera_dirty = False


@pytest.fixture
def rig() -> tuple[_Viewer, TrackballInteractor]:
    viewer = _Viewer()
    return viewer, TrackballInteractor(viewer)


def _drag(
    interactor: TrackballInteractor,
    button: int,
    dx: float,
    dy: float,
    modifiers: int = 0,
) -> None:
    # Newton's imgui path passes the modifiers to the press as a fifth argument.
    interactor.gui.handle_mouse_press(0.0, 0.0, button, None, modifiers)
    interactor.gui.handle_mouse_drag(0.0, 0.0, dx, dy, button, None, modifiers)


def _distance(viewer: _Viewer) -> float:
    return float(
        np.linalg.norm(np.array(viewer.camera.pos) - np.array(viewer.camera.pivot))
    )


def test_left_drag_rotates_about_the_pivot(
    rig: tuple[_Viewer, TrackballInteractor],
) -> None:
    """A drag across the window turns the view 200 degrees, keeping the pivot and distance."""
    viewer, interactor = rig
    pivot = np.array(viewer.camera.pivot)
    _drag(interactor, mouse.LEFT, dx=_WIDTH / 20.0, dy=0.0)
    assert viewer.camera.yaw == pytest.approx(90.0 - 10.0)
    assert np.array(viewer.camera.pivot) == pytest.approx(pivot)
    assert _distance(viewer) == pytest.approx(3.0)
    assert viewer._camera_dirty


def test_middle_and_shift_left_drag_pan(
    rig: tuple[_Viewer, TrackballInteractor],
) -> None:
    """Panning moves the camera and the pivot together, without turning."""
    viewer, interactor = rig
    _drag(interactor, mouse.MIDDLE, dx=50.0, dy=0.0)
    after_middle = np.array(viewer.camera.pivot)
    assert after_middle[0] < 0.0 and viewer.camera.yaw == pytest.approx(90.0)
    assert _distance(viewer) == pytest.approx(3.0)
    interactor.gui._camera_drag_buttons = 0  # the middle button was released
    _drag(interactor, mouse.LEFT, dx=50.0, dy=0.0, modifiers=key.MOD_SHIFT)
    assert np.array(viewer.camera.pivot)[0] == pytest.approx(2.0 * after_middle[0])


def test_right_drag_and_wheel_zoom_toward_the_pivot(
    rig: tuple[_Viewer, TrackballInteractor],
) -> None:
    """Dragging up or scrolling forward moves in by VTK's factors; the pivot stays."""
    viewer, interactor = rig
    pivot = np.array(viewer.camera.pivot)
    _drag(interactor, mouse.RIGHT, dx=0.0, dy=_HEIGHT / 2.0)
    assert _distance(viewer) == pytest.approx(3.0 / 1.1**10)
    start = _distance(viewer)
    interactor.scroll(1.0)
    assert _distance(viewer) == pytest.approx(start / 1.1**2)
    assert np.array(viewer.camera.pivot) == pytest.approx(pivot)


def test_panel_input_is_left_alone(rig: tuple[_Viewer, TrackballInteractor]) -> None:
    """A press that began over a panel records no scene button, so a drag does nothing."""
    viewer, interactor = rig
    interactor.gui.ignore = True
    interactor.gui.handle_mouse_press = lambda *args: None
    interactor.gui.handle_mouse_drag(0.0, 0.0, 40.0, 40.0, mouse.LEFT, None, 0)
    interactor.scroll(1.0)
    assert viewer.camera.yaw == pytest.approx(90.0)
    assert _distance(viewer) == pytest.approx(3.0)
    assert not viewer._camera_dirty


def test_unsupported_names_what_newton_changed(
    rig: tuple[_Viewer, TrackballInteractor],
) -> None:
    """A viewer whose internals differ is reported, so the caller keeps Newton's mouse."""
    assert TrackballInteractor.unsupported(_Viewer()) is None
    without_buttons = _Viewer()
    del without_buttons.gui._camera_drag_buttons
    reason = TrackballInteractor.unsupported(without_buttons)
    assert reason is not None and "_camera_drag_buttons" in reason
    other_press = _Viewer()
    other_press.gui.handle_mouse_press = print  # type: ignore[assignment]
    reason = TrackballInteractor.unsupported(other_press)
    assert reason is not None and "handle_mouse_press" in reason
    assert TrackballInteractor.unsupported(object()) is not None


def test_view_ray_passes_through_the_window_position() -> None:
    """The middle of the view looks along the camera; its top edge is half the
    field of view above, and its right edge wider by the aspect ratio."""
    camera = Camera(fov=60.0, pos=(1.0, 2.0, 3.0))
    camera.yaw, camera.pitch = 90.0, 0.0
    viewport = (100.0, 50.0, 400.0, 200.0)
    front = np.array(tuple(camera.get_front()))
    origin, direction = view_ray(camera, viewport, 300.0, 150.0)
    np.testing.assert_allclose(origin, [1.0, 2.0, 3.0])
    np.testing.assert_allclose(direction, front, atol=1e-6)
    _, top = view_ray(camera, viewport, 300.0, 50.0)
    assert np.degrees(np.arccos(top @ front)) == pytest.approx(30.0, abs=1e-4)
    assert top @ np.array(tuple(camera.get_up())) > 0.0
    _, right = view_ray(camera, viewport, 500.0, 150.0)
    assert np.tan(np.arccos(right @ front)) == pytest.approx(
        2.0 * np.tan(np.radians(30.0)), abs=1e-5
    )
    assert right @ np.array(tuple(camera.get_right())) > 0.0
