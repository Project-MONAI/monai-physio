"""Tests of VisualizeArrays and of sending arrays to a viewer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from matplotlib import colormaps
from PIL import Image

from monai_physio.view import VisualizeArrays, launch_command, send_command
from tests.test_view_panels import _Imgui

pytestmark = pytest.mark.requires_gpu

_SQUARE = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], np.float32)
_TRIANGLES = np.array([[0, 1, 2], [0, 2, 3]], np.int32)


class _Recorder:
    """A DrawTarget that keeps the arguments of each call by object name."""

    def __init__(self) -> None:
        self.calls: dict[str, dict[str, Any]] = {}

    def log_mesh(self, name: str, *arrays: Any, **how: Any) -> None:
        points, indices = arrays
        scalars = how.pop("scalars")
        self.calls[name] = {
            "points": points.numpy(),
            "indices": indices.numpy(),
            "scalars": None if scalars is None else scalars.numpy(),
            **how,
        }

    def remove_mesh(self, name: str) -> None:
        self.calls[name] = {"hidden": True}

    def log_points(self, name: str, *arrays: Any, **how: Any) -> None:
        points, radius, colors = arrays
        self.calls[name] = {
            "points": points.numpy(),
            "radius": radius,
            "colors": colors if isinstance(colors, tuple) else colors.numpy(),
            **how,
        }

    log_lines = log_arrows = log_image = log_mesh


class _Overlay(_Imgui):
    """The fake ImGui of the panel tests, with a window and an idle mouse."""

    def get_io(self) -> Any:
        return SimpleNamespace(
            key_ctrl=False, display_size=SimpleNamespace(x=640.0, y=480.0)
        )

    def is_mouse_clicked(self, button: int) -> bool:
        return False


def test_a_surface_moves_over_the_frames_and_is_colored_by_its_scalars() -> None:
    layer = VisualizeArrays([0.0, 0.5, 1.0])
    moving = np.stack([_SQUARE, _SQUARE + [0, 0, 1]])
    layer.set_surface(
        "wall",
        moving,
        _TRIANGLES,
        scalars=[0.0, 5.0, 10.0, 20.0],
        colormap="turbo",
        limits=(0.0, 10.0),
        opacity=0.5,
    )
    layer.set_surface("still", _SQUARE, _TRIANGLES, color=(1.0, 0.0, 0.0))
    recorder = _Recorder()
    layer.draw(recorder)
    wall = recorder.calls["wall"]
    np.testing.assert_array_equal(wall["points"], _SQUARE)
    np.testing.assert_array_equal(wall["indices"], _TRIANGLES.reshape(-1))
    # Values past the range are not clipped before the viewer colors them.
    np.testing.assert_allclose(wall["scalars"], [0.0, 0.5, 1.0, 2.0])
    assert (wall["colormap"], wall["opacity"], wall["hidden"]) == ("turbo", 0.5, False)
    still = recorder.calls["still"]
    assert still["scalars"] is None and still["color"] == (1.0, 0.0, 0.0)

    # The last frame of a surface is shown after it.
    layer.set_time(2)
    layer.draw(recorder)
    np.testing.assert_array_equal(recorder.calls["wall"]["points"], moving[1])
    np.testing.assert_array_equal(recorder.calls["still"]["points"], _SQUARE)
    lower, upper = layer.bounds()
    np.testing.assert_array_equal([lower, upper], [[-1, 0, -1], [1, 0, 1]])
    assert "front" in layer.cameras


def test_points_are_replaced_and_removed() -> None:
    layer = VisualizeArrays()
    layer.set_points("cells", _SQUARE, 0.1, color=(0.0, 1.0, 0.0))
    recorder = _Recorder()
    layer.draw(recorder)
    assert recorder.calls["cells"]["colors"] == (0.0, 1.0, 0.0)
    assert recorder.calls["cells"]["radius"] == 0.1
    colors = np.eye(4, 3, dtype=np.float32)
    layer.set_points("cells", _SQUARE[:, ::-1], 0.2, colors=colors)
    layer.draw(recorder)
    np.testing.assert_array_equal(recorder.calls["cells"]["points"], _SQUARE[:, ::-1])
    np.testing.assert_array_equal(recorder.calls["cells"]["colors"], colors)
    layer.remove("cells")
    assert layer.names() == []
    layer.draw(recorder)
    assert recorder.calls["cells"]["hidden"]
    recorder.calls.clear()
    layer.draw(recorder)
    assert recorder.calls == {}


def test_points_are_colored_by_their_scalars_through_the_colormap() -> None:
    layer = VisualizeArrays([0.0, 1.0])
    speed = np.array([[0.0, 1.0, 2.0, 4.0], [4.0, 2.0, 1.0, 0.0]], np.float32)
    layer.set_points(
        "blood", _SQUARE, 0.1, scalars=speed, colormap="turbo", limits=(0.0, 2.0)
    )
    assert layer.label("blood") == "blood"  # the name, without a label
    assert layer.colored() == ["blood"] and not layer.is_surface("blood")
    recorder = _Recorder()
    layer.draw(recorder)
    turbo = colormaps["turbo"]
    expected = turbo(np.array([0.0, 0.5, 1.0, 1.0]))[:, :3]
    np.testing.assert_allclose(recorder.calls["blood"]["colors"], expected, atol=1e-6)
    layer.set_time(1)
    layer.draw(recorder)
    np.testing.assert_allclose(
        recorder.calls["blood"]["colors"], expected[::-1], atol=1e-6
    )
    # The lowest and highest value are the limits when none are given.
    layer.set_points("blood", _SQUARE, 0.1, scalars=speed[0], label="speed (m/s)")
    assert layer.display_limits("blood") == (0.0, 4.0)
    assert layer.label("blood") == "speed (m/s)"


def test_what_a_setter_changed_is_kept_when_the_name_is_sent_again() -> None:
    layer = VisualizeArrays()
    values = np.array([0.0, 1.0, 2.0, 4.0], np.float32)
    layer.set_surface("wall", _SQUARE, _TRIANGLES, scalars=values, label="pressure")
    layer.set_surface("lid", _SQUARE, _TRIANGLES)
    assert layer.is_surface("wall") and layer.has_scalars("wall")
    assert not layer.has_scalars("lid") and layer.shown_opacity("lid") == 1.0
    layer.set_opacity(0.4, "wall")
    layer.set_colormap("plasma", "wall")
    layer.set_limits(0.0, 2.0, "wall")
    layer.set_visible(False, "lid")
    assert layer.is_visible() and not layer.is_visible("lid")
    assert layer.colored() == ["wall"]
    with pytest.raises(ValueError, match="low < high"):
        layer.set_limits(1.0, 1.0, "wall")
    with pytest.raises(ValueError, match="Unknown colormap"):
        layer.set_colormap("x", "wall")

    layer.set_surface("wall", _SQUARE, _TRIANGLES, scalars=2 * values, opacity=1.0)
    layer.set_surface("lid", _SQUARE, _TRIANGLES)
    recorder = _Recorder()
    layer.draw(recorder)
    wall = recorder.calls["wall"]
    assert (wall["colormap"], wall["opacity"], wall["hidden"]) == ("plasma", 0.4, False)
    np.testing.assert_allclose(wall["scalars"], [0.0, 1.0, 2.0, 4.0])
    assert recorder.calls["lid"]["hidden"]
    # Hiding every item hides the colored one too.
    layer.set_visible(False)
    assert layer.colored() == [] and not layer.is_visible()


def test_a_ray_probes_a_surface_and_a_point_cloud() -> None:
    layer = VisualizeArrays([0.0, 1.0, 2.0])
    pressure = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], np.float32)
    layer.set_surface("wall", _SQUARE, _TRIANGLES, scalars=pressure)
    cells = _SQUARE + np.array([0.0, -1.0, 0.0], np.float32)
    layer.set_points("cells", cells, 0.1, scalars=[9.0, 8.0, 7.0, 6.0])
    layer.set_points("plain", cells + np.array([0.0, -1.0, 0.0], np.float32), 0.1)
    along = np.array([0.0, 1.0, 0.0])
    assert layer.probe_values() is None
    assert not layer.pick(np.array([5.0, -5.0, 5.0]), along)

    # Near corner 1 of the square, between the spheres: the surface is hit.
    assert layer.pick(np.array([0.7, -5.0, -0.8]), along)
    assert layer.probe == ("wall", 1)
    values = layer.probe_values()
    assert values is not None
    # The last frame of the scalars holds for the frames after it.
    np.testing.assert_array_equal(values, [2.0, 6.0, 6.0])
    recorder = _Recorder()
    layer.draw(recorder)
    (marker,) = [call for name, call in recorder.calls.items() if "probe" in name]
    np.testing.assert_array_equal(marker["points"], _SQUARE[1:2])

    # Through sphere 2 of both clouds: the nearer, plain one is hit first.
    origin = np.array([1.0, -5.0, 1.0])
    assert layer.pick(origin, along)
    assert layer.probe == ("plain", 2) and layer.probe_values() is None
    # A ray that starts past it, as one clipped by the cutting plane does.
    assert layer.pick(origin, along, start=3.5)
    assert layer.probe == ("cells", 2)
    values = layer.probe_values()
    assert values is not None
    np.testing.assert_array_equal(values, [7.0, 7.0, 7.0])
    # A hidden item is not hit.
    layer.set_visible(False, "plain")
    layer.set_visible(False, "cells")
    assert layer.pick(origin, along) == pytest.approx(5.0)
    assert layer.probe == ("wall", 2)
    # A cutting plane that keeps nothing of the ray stops surfaces, not points.
    layer.set_visible(True, "cells")
    removed = (float(np.inf), float(np.inf))
    assert layer.pick(origin, along, kept=removed)
    assert layer.probe == ("cells", 2)
    layer.set_visible(False, "cells")
    assert layer.pick(origin, along, kept=removed) is None
    # A fully transparent surface is not hit, has no legend and no marker.
    assert layer.pick(origin, along)
    assert layer.colored() == ["wall"]
    layer.set_opacity(0.0, "wall")
    assert layer.colored() == []
    assert layer.pick(origin, along) is None
    layer.draw(recorder)
    (marker,) = [call for name, call in recorder.calls.items() if "probe" in name]
    assert marker["hidden"]
    layer.set_opacity(1.0, "wall")
    layer.draw(recorder)

    # The probe goes with its item, and the marker is hidden once.
    layer.remove("wall")
    assert getattr(layer, "probe") is None  # noqa: B009
    layer.draw(recorder)
    (marker,) = [call for name, call in recorder.calls.items() if "probe" in name]
    assert marker["hidden"]


def test_arrays_are_validated() -> None:
    layer = VisualizeArrays()
    with pytest.raises(ValueError, match="points must be"):
        layer.set_surface("wall", np.zeros((4, 2)), _TRIANGLES)
    with pytest.raises(ValueError, match="do not exist"):
        layer.set_surface("wall", _SQUARE, _TRIANGLES + 2)
    with pytest.raises(ValueError, match="scalars must be"):
        layer.set_surface("wall", _SQUARE, _TRIANGLES, scalars=[1.0, 2.0])
    with pytest.raises(ValueError, match="scalars must be"):
        layer.set_surface(
            "wall", _SQUARE, _TRIANGLES, scalars=np.ones((0, 4)), limits=(0.0, 1.0)
        )
    with pytest.raises(ValueError, match="red, green, blue"):
        layer.set_surface("wall", _SQUARE, _TRIANGLES, color=(1.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown colormap"):
        layer.set_surface("wall", _SQUARE, _TRIANGLES, scalars=np.ones(4), colormap="x")
    with pytest.raises(ValueError, match="radius"):
        layer.set_points("cells", _SQUARE, 0.0)
    with pytest.raises(ValueError, match="colors must be"):
        layer.set_points("cells", _SQUARE, 0.1, colors=np.ones((3, 3)))
    with pytest.raises(ValueError, match="not both"):
        layer.set_points(
            "cells", _SQUARE, 0.1, scalars=np.ones(4), colors=np.ones((4, 3))
        )
    with pytest.raises(ValueError, match="Unknown"):
        layer.remove("wall")
    with pytest.raises(ValueError, match="increasing"):
        layer.set_times([1.0, 0.0])
    layer.set_surface("wall", _SQUARE, _TRIANGLES)
    with pytest.raises(ValueError, match="already a surface"):
        layer.set_points("wall", _SQUARE, 0.1)


def test_the_viewer_takes_surfaces_and_points_as_commands() -> None:
    pytest.importorskip("newton")
    from monai_physio.view.viewer_newton import ViewerNewton

    viewer = ViewerNewton([VisualizeArrays()], headless=True, width=64, height=64)
    try:
        viewer.run(frames=2)
        viewer.command(
            {"command": "surface", "name": "wall", "color": [1.0, 0.0, 0.0]},
            {"points": np.stack([_SQUARE, _SQUARE]), "triangles": _TRIANGLES},
        )
        viewer.command({"command": "times", "seconds": [0.0, 2.0]})
        viewer.command(
            {"command": "points", "name": "cells", "radius": 0.05},
            {"points": _SQUARE},
        )
        (layer,) = viewer.layers
        assert isinstance(layer, VisualizeArrays)
        assert layer.names() == ["wall", "cells"]
        assert (viewer.end_s, viewer.camera_name) == (2.0, "front")
        viewer.run(frames=2)
        center = viewer.pixels()[32, 32].astype(int)
        assert center[0] > 100 and center[0] > 2 * center[1]
        # Scalars give the points a color bar, labelled as sent.
        viewer.command(
            {
                "command": "points",
                "name": "cells",
                "radius": 0.05,
                "label": "speed (m/s)",
                "colormap": "turbo",
                "range": [0.0, 2.0],
            },
            {"points": _SQUARE, "scalars": np.arange(4, dtype=np.float32)},
        )
        assert viewer._listed() == [layer]
        imgui = _Overlay()
        viewer._overlays(imgui)
        assert imgui.texts[:2] == ["speed (m/s)", "2"]
        viewer.command({"command": "remove", "name": "wall"})
        viewer.command({"command": "remove", "name": "cells"})
        viewer.command({"command": "remove", "name": "wall"})  # skipped: unknown
        imgui = _Overlay()
        viewer._overlays(imgui)
        assert imgui.texts == []
        viewer.run(frames=2)
        center = viewer.pixels()[32, 32].astype(int)
        assert center[0] < center[1]  # the background again
    finally:
        viewer.close()


def test_a_viewer_process_draws_what_is_sent_to_it(tmp_path: Path) -> None:
    pytest.importorskip("newton")
    image = tmp_path / "view.png"
    command = [
        *launch_command(control=True),
        "--screenshot",
        str(image),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None and process.stderr is not None
    with process.stdin as stream:
        send_command(
            stream,
            "surface",
            {"points": _SQUARE, "triangles": _TRIANGLES},
            name="wall",
            color=[0.0, 0.0, 1.0],
        )
    assert process.wait(120) == 0, process.stderr.read().decode()
    pixels = np.asarray(Image.open(image))
    center = pixels[pixels.shape[0] // 2, pixels.shape[1] // 2].astype(int)
    assert center[2] > 100 and center[2] > 2 * center[0]
    assert sys.executable == command[0]


class _Click(_Overlay):
    """A Ctrl+click in the middle of the window."""

    def get_io(self) -> Any:
        return SimpleNamespace(
            key_ctrl=True,
            want_capture_mouse=False,
            mouse_pos=SimpleNamespace(x=320.0, y=240.0),
            display_size=SimpleNamespace(x=640.0, y=480.0),
        )

    def is_mouse_clicked(self, button: int) -> bool:
        return True


def test_a_click_probes_the_nearest_surface_of_all_layers() -> None:
    pytest.importorskip("newton")
    from monai_physio.view.viewer_newton import ViewerNewton

    first, second = VisualizeArrays(), VisualizeArrays()
    first.set_surface("first", _SQUARE, _TRIANGLES, scalars=np.ones(4))
    second.set_surface("second", _SQUARE, _TRIANGLES, scalars=np.ones(4))
    viewer = ViewerNewton([first, second], headless=True, width=640, height=480)
    try:
        # The squares face the camera, one behind the other, in both orders.
        winners = []
        for offset in (-1.0, 1.0):
            first.clear_probe()
            second.clear_probe()
            moved = _SQUARE + np.array([0.0, offset, 0.0], np.float32)
            second.set_surface("second", moved, _TRIANGLES, scalars=np.ones(4))
            viewer._overlays(_Click())
            layer = viewer._listed()[viewer.selection[0]]
            assert isinstance(layer, VisualizeArrays)
            other = first if layer is second else second
            assert layer.probe is not None and other.probe is None
            winners.append(viewer.selection[1])
        assert set(winners) == {"first", "second"}
        # A row past the end, as after layers were taken away, is not used.
        viewer.selection = (1, None)
        viewer.set_layers([first])
        viewer._overlays(_Overlay())
        viewer._panels(_Overlay())
        assert viewer.selection[0] == 0
    finally:
        viewer.close()
