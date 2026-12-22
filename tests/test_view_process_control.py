"""Tests of the commands another program sends to a running viewer."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from monai_physio.view import send_command
from monai_physio.view.process_control import Command, ProcessControl


def _commands(control: ProcessControl, count: int) -> list[Command]:
    """Wait for a number of commands."""
    commands: list[Command] = []
    deadline = time.monotonic() + 10.0
    while len(commands) < count and time.monotonic() < deadline:
        commands += control.poll()
        time.sleep(0.01)
    return commands


def test_commands_and_their_arrays_cross_a_pipe() -> None:
    read_end, write_end = os.pipe()
    control = ProcessControl(os.fdopen(read_end, "rb"))
    points = np.arange(12, dtype=np.float32).reshape(4, 3)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    with os.fdopen(write_end, "wb") as stream:
        send_command(stream, "time", seconds=0.5)
        send_command(
            stream, "surface", {"points": points, "triangles": triangles}, name="wall"
        )
        send_command(stream, "close")
        first, second, third = _commands(control, 3)
    assert first == ({"command": "time", "seconds": 0.5}, {})
    assert second[0] == {"command": "surface", "name": "wall"}
    np.testing.assert_array_equal(second[1]["points"], points)
    np.testing.assert_array_equal(second[1]["triangles"], triangles)
    assert second[1]["points"].dtype == np.float32
    assert third[0]["command"] == "close"
    assert control.wait(10.0) and control.poll() == []


def test_arrays_that_arrive_in_pieces_are_read_whole() -> None:
    class _Pieces(io.BytesIO):
        """A stream that gives at most 5 bytes at a time, as a pipe may."""

        def read(self, size: Optional[int] = -1) -> bytes:
            return super().read(min(size or 5, 5))

    stream = _Pieces()
    values = np.arange(100, dtype=np.float64)
    send_command(stream, "surface", {"points": values}, name="wall")
    stream.write(
        b'{"command": "cut", "arrays": [{"name": "a", "dtype": "f4", "shape": [9]}]}\n'
    )
    stream.seek(0)
    control = ProcessControl(stream)
    ((_, arrays),) = _commands(control, 1)
    np.testing.assert_array_equal(arrays["points"], values)
    # The second command's array is missing: it is skipped, and reading ends.
    assert control.wait(10.0) and control.poll() == []


def test_a_line_that_is_not_a_command_is_skipped() -> None:
    stream = io.BytesIO(b'not json\n\n{"seconds": 1}\n{"command": "play"}\n')
    assert _commands(ProcessControl(stream), 1) == [({"command": "play"}, {})]


@pytest.mark.requires_gpu
def test_the_viewer_obeys_commands(tmp_path: Path) -> None:
    pytest.importorskip("newton")
    from monai_physio.view.process_usd_source import ProcessUSDSource
    from monai_physio.view.viewer_newton import ViewerNewton
    from monai_physio.view.visualize_usd import VisualizeUSD

    def write(path: Path, width: float) -> None:
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetTimeCodesPerSecond(1.0)
        mesh = UsdGeom.Mesh.Define(stage, "/wall")
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
        for frame in range(3):
            mesh.GetPointsAttr().Set(
                [(0, 0, 0), (width, 0, 0), (0, 0, 1.0 + frame)], Usd.TimeCode(frame)
            )
        stage.GetRootLayer().Export(str(path))

    write(tmp_path / "scene.usdc", 1.0)
    write(tmp_path / "other.usdc", 5.0)
    source = ProcessUSDSource(tmp_path / "scene.usdc")
    viewer = ViewerNewton(source.layers(), headless=True, width=64, height=64)
    viewer.source = source
    stream = io.BytesIO()
    send_command(stream, "time", seconds=1.0)
    send_command(stream, "rate", factor=2.0)
    send_command(stream, "cut", axis="y", offset=0.01)
    send_command(stream, "color_by", field="displacement", range=[0.0, 3.0])
    send_command(stream, "no such command")
    send_command(stream, "camera", name="no such camera")
    send_command(stream, "flow", mode="particles")
    stream.seek(0)
    control = ProcessControl(stream)
    commands = _commands(control, 7)
    try:
        for message, arrays in commands:
            viewer.command(message, arrays)
        (shown,) = viewer.layers
        assert isinstance(shown, VisualizeUSD)
        assert (viewer.time_s, viewer.rate, shown.index) == (1.0, 2.0, 1)
        plane = viewer.cutting_plane
        assert plane.enabled and (plane.azimuth, plane.offset) == (90.0, 0.01)
        look = shown.look("/wall")
        assert (look.field, look.manual_limits) == ("displacement", (0.0, 3.0))
        viewer.command({"command": "cut", "axis": None})
        viewer.command({"command": "play"})
        assert (plane.enabled, viewer.playing) == (False, True)
        viewer.command({"command": "pause"})
        del shown
        viewer.command({"command": "open", "path": str(tmp_path / "other.usdc")})
        viewer.run(frames=2)
        # The copy of the replaced file is deleted once nothing has it open.
        assert not Path(source._folder.name).exists()
        (opened,) = viewer.layers
        assert isinstance(opened, VisualizeUSD)
        assert opened.bounds()[1][0] == pytest.approx(5.0)
        assert opened.look("/wall").field == "displacement"
        assert viewer.source is not None and viewer.source.path.name == "other.usdc"

        # Commands of a pipe are obeyed at the next frame; close ends run().
        stream = io.BytesIO()
        send_command(stream, "time", seconds=2.0)
        send_command(stream, "close")
        stream.seek(0)
        viewer.control = ProcessControl(stream)
        assert viewer.control.wait(10.0)
        viewer.run(frames=50)
        assert viewer.time_s == 2.0 and viewer._closed
    finally:
        viewer.close()
