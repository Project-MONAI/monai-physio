"""Mouse navigation like the VTK trackball-camera style of 3D Slicer's 3D view.

Newton's viewers steer like a first-person game (left drag looks around, the
wheel changes the field of view). :class:`TrackballInteractor` replaces that
with the VTK ``vtkInteractorStyleTrackballCamera`` mapping, so the scene is
rotated about a focal point:

* left drag: rotate about the focal point; with Shift, pan
* middle drag: pan
* right drag: zoom (dolly)
* wheel: zoom (dolly)

Both ``ViewerGL`` and ``ViewerRTX`` route mouse drags and wheel events through
their ``gui`` object, so the same two methods are replaced on either. Camera
roll (VTK's Ctrl+left spin) is not offered: Newton's camera has none.
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Optional

import numpy as np
from numpy.typing import NDArray


def view_ray(
    camera: Any, viewport: tuple[float, float, float, float], x: float, y: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the world ray through a position in the window.

    Args:
        camera: A Newton camera: its position, vertical field of view and axes.
        viewport: Left, top, width and height of the 3D view in the window.
        x: Horizontal window position, in the units of ``viewport``.
        y: Vertical window position, measured down from the top.

    Returns:
        The ray's origin [m] (the camera position) and its unit direction.
    """
    left, top, width, height = viewport
    across = 2.0 * (x - left) / width - 1.0
    upward = 1.0 - 2.0 * (y - top) / height
    half = math.tan(math.radians(camera.fov) / 2.0)
    front, right, up = (
        np.array(tuple(axis), dtype=np.float64)
        for axis in (camera.get_front(), camera.get_right(), camera.get_up())
    )
    direction = front + right * (across * half * width / height) + up * (upward * half)
    origin = np.array(tuple(camera.pos), dtype=np.float64)
    return origin, direction / np.linalg.norm(direction)


class TrackballInteractor:
    """Drive a Newton viewer's camera with VTK trackball-camera mouse controls."""

    #: VTK's MotionFactor: a drag across the window turns the view by 200 degrees.
    _MOTION_FACTOR = 10.0
    #: VTK zooms by 1.1 ** (MotionFactor * drag / half window height) per drag, and
    #: by 1.1 ** (MotionFactor * 0.2) per wheel notch.
    _ZOOM_BASE = 1.1

    #: Newton internals this class relies on. They are not public API, so
    #: :meth:`unsupported` checks them before anything is replaced.
    _GUI_MEMBERS = (
        "handle_mouse_press",
        "handle_mouse_drag",
        "handle_mouse_scroll",
        "should_ignore_mouse_input",
        "is_available",
        "_camera_drag_buttons",
    )
    _CAMERA_MEMBERS = ("orbit", "pan", "dolly", "pivot_distance", "fov")
    _PRESS_PARAMETERS = ("x", "y", "button", "to_framebuffer_coords", "modifiers")

    @classmethod
    def unsupported(cls, viewer: Any) -> Optional[str]:
        """Return why ``viewer`` cannot be driven, or ``None`` if it can.

        The mouse handling replaced here is internal to Newton and may change
        between Newton versions. A caller that gets a reason should keep
        Newton's own navigation.
        """
        gui = getattr(viewer, "gui", None)
        camera = getattr(viewer, "camera", None)
        if gui is None or camera is None:
            return "the viewer has no gui or camera"
        for owner, label, names in (
            (gui, "gui", cls._GUI_MEMBERS),
            (camera, "camera", cls._CAMERA_MEMBERS),
        ):
            missing = [name for name in names if not hasattr(owner, name)]
            if missing:
                return f"{label} lacks {', '.join(missing)}"
        parameters = tuple(inspect.signature(gui.handle_mouse_press).parameters)
        if parameters != cls._PRESS_PARAMETERS:
            return f"handle_mouse_press takes {parameters}"
        return None

    def __init__(self, viewer: Any) -> None:
        """Take over the mouse handling of ``viewer``'s ``gui``.

        Args:
            viewer: A Newton ``ViewerGL`` or ``ViewerRTX`` whose ``gui`` exists.
        """
        self.viewer = viewer
        self.gui = viewer.gui
        self._press = self.gui.handle_mouse_press
        self.gui.handle_mouse_press = self.press
        self.gui.handle_mouse_drag = self.drag
        self.gui.handle_mouse_scroll = self.scroll

    def press(
        self,
        x: float,
        y: float,
        button: int,
        to_framebuffer_coords: Any = None,
        modifiers: int = 0,
    ) -> None:
        """Run Newton's press handling, and also let a right press over the scene steer.

        Newton records which buttons went down over the scene, but only the left
        and middle ones, since its right button picks physics bodies.
        """
        from pyglet.window import mouse

        self._press(x, y, button, to_framebuffer_coords, modifiers)
        if button == mouse.RIGHT and not self.gui.should_ignore_mouse_input():
            self.gui._camera_drag_buttons |= button

    def _window_size(self) -> tuple[float, float]:
        """Return the size [pixels] the mouse deltas are measured in.

        Newton's imgui path reports positions in the imgui display size, the
        plain pyglet path in window coordinates.
        """
        if self.gui.is_available:
            size = self.gui.ui.io.display_size
            return float(max(size.x, 1.0)), float(max(size.y, 1.0))
        window = getattr(self.viewer, "_window", None)
        if window is None:
            window = self.viewer.renderer.window
        width, height = window.get_size()
        return float(max(width, 1)), float(max(height, 1))

    def drag(
        self,
        x: float,
        y: float,
        dx: float,
        dy: float,
        buttons: int,
        to_framebuffer_coords: Any = None,
        modifiers: int = 0,
    ) -> None:
        """Rotate, pan or zoom for a mouse drag (the pyglet event arguments)."""
        from pyglet.window import key, mouse

        camera = self.viewer.camera
        # Newton's press handler records which buttons went down over the scene
        # (not over a panel); only those steer the camera, for the whole drag.
        scene_buttons = buttons & self.gui._camera_drag_buttons
        if self.gui.should_ignore_mouse_input(
            allow_active_camera_drag=bool(scene_buttons)
        ):
            return
        buttons = scene_buttons
        width, height = self._window_size()
        if buttons & mouse.MIDDLE or (
            buttons & mouse.LEFT and modifiers & key.MOD_SHIFT
        ):
            # Move the focal point under the cursor: one window height spans the
            # visible height at the focal distance.
            visible = (
                2.0 * camera.pivot_distance * math.tan(math.radians(camera.fov) / 2.0)
            )
            camera.pan(-dx * visible / height, -dy * visible / height)
        elif buttons & mouse.LEFT:
            camera.orbit(
                delta_yaw=-dx * 20.0 * self._MOTION_FACTOR / width,
                delta_pitch=dy * 20.0 * self._MOTION_FACTOR / height,
            )
        elif buttons & mouse.RIGHT:
            camera.dolly(
                math.log(self._ZOOM_BASE) * self._MOTION_FACTOR * dy / (height / 2.0)
            )
        else:
            return
        self._mark_camera_changed()

    def scroll(self, scroll_y: float, is_ctrl_down: bool = False) -> None:
        """Zoom for a wheel notch, as VTK does (1.1 ** 2 per notch)."""
        if self.gui.should_ignore_mouse_input():
            return
        self.viewer.camera.dolly(
            math.log(self._ZOOM_BASE) * self._MOTION_FACTOR * 0.2 * scroll_y
        )
        self._mark_camera_changed()

    def _mark_camera_changed(self) -> None:
        """Ask ViewerRTX to redraw with the moved camera; ViewerGL redraws anyway."""
        if hasattr(self.viewer, "_camera_dirty"):
            self.viewer._camera_dirty = True
