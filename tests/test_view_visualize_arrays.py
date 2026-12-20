"""Tests of VisualizeArrays and of sending arrays to a viewer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from monai_physio.view import VisualizeArrays, launch_command, send_command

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

    def log_points(self, name: str, *arrays: Any, **how: Any) -> None:
        points, radius, colors = arrays
        self.calls[name] = {
            "points": points.numpy(),
            "radius": radius,
            "colors": colors if isinstance(colors, tuple) else colors.numpy(),
            **how,
        }

    log_lines = log_arrows = log_mesh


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
    np.testing.assert_allclose(wall["scalars"], [0.0, 0.5, 1.0, 1.0])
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


def test_arrays_are_validated() -> None:
    layer = VisualizeArrays()
    with pytest.raises(ValueError, match="points must be"):
        layer.set_surface("wall", np.zeros((4, 2)), _TRIANGLES)
    with pytest.raises(ValueError, match="do not exist"):
        layer.set_surface("wall", _SQUARE, _TRIANGLES + 2)
    with pytest.raises(ValueError, match="scalars must be"):
        layer.set_surface("wall", _SQUARE, _TRIANGLES, scalars=[1.0, 2.0])
    with pytest.raises(ValueError, match="Unknown colormap"):
        layer.set_surface("wall", _SQUARE, _TRIANGLES, scalars=np.ones(4), colormap="x")
    with pytest.raises(ValueError, match="radius"):
        layer.set_points("cells", _SQUARE, 0.0)
    with pytest.raises(ValueError, match="colors must be"):
        layer.set_points("cells", _SQUARE, 0.1, colors=np.ones((3, 3)))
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
        viewer.command({"command": "remove", "name": "wall"})
        viewer.command({"command": "remove", "name": "cells"})
        viewer.command({"command": "remove", "name": "wall"})  # skipped: unknown
        viewer.run(frames=2)
        center = viewer.pixels()[32, 32].astype(int)
        assert center[0] < center[1]  # the background again
    finally:
        viewer.close()


def test_a_viewer_process_draws_what_is_sent_to_it(tmp_path: Path) -> None:
    pytest.importorskip("newton")
    image = tmp_path / "view.png"
    command = [
        *launch_command(control=True, opengl=True),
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
