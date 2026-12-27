"""Tests of ProcessUSDSource and of the viewer reloading a rewritten USD file."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from monai_physio.usd_schema import write_attributes
from monai_physio.view.process_usd_source import ProcessUSDSource
from monai_physio.view.visualize_usd import VisualizeUSD

pytestmark = pytest.mark.requires_gpu


def _write(path: Path, width: float, names: tuple[str, ...] = ("wall",)) -> None:
    """Write a binary stage of triangles ``width`` metres wide, moving over 2 frames."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(1.0)
    for name in names:
        mesh = UsdGeom.Mesh.Define(stage, f"/{name}")
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
        for frame in range(2):
            mesh.GetPointsAttr().Set(
                [(0, 0, 0), (width, 0, 0), (0, 0, 1.0 + frame)], Usd.TimeCode(frame)
            )
    stage.GetRootLayer().Export(str(path))


class _Hidden:
    """A DrawTarget that keeps whether each drawn object is hidden."""

    def __init__(self, hidden: dict[str, bool]) -> None:
        self.hidden = hidden

    def remove_mesh(self, name: str) -> None:
        raise AssertionError("nothing is removed here")

    def log_mesh(self, name: str, *arrays: Any, **how: Any) -> None:
        self.hidden[name] = how.get("hidden", False)

    log_points = log_lines = log_arrows = log_image = log_mesh


def _width(layer: VisualizeUSD) -> float:
    lower, upper = layer.bounds()
    return float(upper[0] - lower[0])


def test_the_file_can_be_rewritten_while_it_is_shown(tmp_path: Path) -> None:
    path = tmp_path / "scene.usdc"
    _write(path, 1.0)
    source = ProcessUSDSource(path)
    layers = source.layers()
    shown = layers[0]
    assert isinstance(shown, VisualizeUSD)
    assert shown.path != path and shown.path.name == path.name
    _write(path, 3.0)
    assert _width(shown) == pytest.approx(1.0)
    again = source.layers()[0]
    assert isinstance(again, VisualizeUSD)
    assert _width(again) == pytest.approx(3.0)


def test_a_rewritten_file_is_reported_once_it_stops_changing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ProcessUSDSource, "POLL_S", 0.0)
    path = tmp_path / "scene.usdc"
    _write(path, 1.0)
    source = ProcessUSDSource(path)
    source.layers()
    assert not source.changed()
    _write(path, 30.0, ("wall", "lumen"))
    assert not source.changed()  # first seen: it may still be written
    assert source.changed()
    source.layers()
    assert not source.changed()
    path.unlink()
    assert not source.changed() and not source.changed()


def test_a_file_with_references_is_copied_with_them(tmp_path: Path) -> None:
    _write(tmp_path / "part.usda", 1.0)
    path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.DefinePrim("/part").GetReferences().AddReference("./part.usda", "/wall")
    stage.GetRootLayer().Save()
    del stage
    source = ProcessUSDSource(path)
    shown = source.layers()[0]
    assert isinstance(shown, VisualizeUSD)
    assert shown.path != path and shown.surfaces() == ["/part"]
    # A rewritten part is read again, and the shown stage keeps the old one.
    before = _width(shown)
    _write(tmp_path / "part.usda", 3.0)
    again = source.layers()[0]
    assert isinstance(again, VisualizeUSD)
    assert _width(again) == pytest.approx(3.0 * before)
    assert _width(shown) == before
    # A rewrite that cannot be shown leaves the shown stage as it was.
    _write(tmp_path / "part.usda", 5.0, ("other",))
    with pytest.raises(ValueError):
        source.layers()
    assert _width(again) == pytest.approx(3.0 * before)


def test_closing_deletes_the_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copies = tmp_path / "copies"
    copies.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(copies))
    path = tmp_path / "scene.usdc"
    _write(path, 1.0)
    source = ProcessUSDSource(path)
    layers = source.layers()
    assert list(copies.rglob("scene.usdc"))
    del layers
    source.close()
    assert not list(copies.iterdir())
    with pytest.raises(FileNotFoundError):
        ProcessUSDSource(tmp_path / "missing.usd")


def test_a_replaced_file_keeps_the_looks_and_hides_what_it_drew(
    tmp_path: Path,
) -> None:
    path = tmp_path / "scene.usdc"
    _write(path, 1.0, ("wall", "lumen"))
    source = ProcessUSDSource(path)
    before = source.layers()[0]
    assert isinstance(before, VisualizeUSD)
    before.set_field("displacement", "/wall")
    before.set_opacity(0.3, "/lumen")
    before.set_ghost(True)
    hidden: dict[str, bool] = {}
    recorder = _Hidden(hidden)
    before.draw(recorder)
    assert {"/wall", "/lumen", "ghost/wall"} <= set(hidden)
    assert not any(hidden.values())
    _write(path, 2.0, ("wall",))
    after = source.layers()[0]
    assert isinstance(after, VisualizeUSD)
    after.adopt(before)
    assert after.look("/wall").field == "displacement" and after.ghost_visible
    # The renderer updates the objects it has instead of adding new ones.
    assert after.drawing_name == before.drawing_name
    before.retire()
    before.draw(recorder)
    assert all(hidden.values())


def test_the_viewer_shows_a_rewritten_file_and_keeps_its_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("newton")
    from monai_physio.view.viewer_newton import ViewerNewton

    monkeypatch.setattr(ProcessUSDSource, "POLL_S", 0.0)
    path = tmp_path / "scene.usdc"
    _write(path, 1.0, ("wall", "lumen"))
    source = ProcessUSDSource(path)
    viewer = ViewerNewton(source.layers(), headless=True, width=64, height=64)
    viewer.source = source
    try:
        viewer.set_time(1.0)
        viewer.cutting_plane.set_axis("z")
        viewer.run(frames=2)
        box = viewer.cutting_plane.radius
        _write(path, 4.0, ("wall",))
        viewer.run(frames=3)
        (shown,) = viewer.layers
        assert isinstance(shown, VisualizeUSD)
        assert _width(shown) == pytest.approx(4.0)
        assert shown.surfaces() == ["/wall"]
        assert viewer.time_s == 1.0 and shown.index == 1
        assert viewer.cutting_plane.radius > box
        # A file that cannot be read leaves the shown one.
        path.write_bytes(b"not a stage")
        viewer.run(frames=3)
        assert viewer.layers == [shown]
    finally:
        viewer.close()


def test_the_command_leaves_no_copy_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("newton")
    from monai_physio.cli.view import main

    copies = tmp_path / "copies"
    copies.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(copies))
    path = tmp_path / "scene.usdc"
    _write(path, 1.0)
    image = tmp_path / "view.png"
    monkeypatch.setattr(sys, "argv", ["view", str(path), "--screenshot", str(image)])
    assert main() == 0
    assert image.is_file() and not list(copies.iterdir())
    assert np.isfinite(image.stat().st_size)


def test_a_screenshot_is_of_the_time_that_was_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that starts playing does not move the clock of the picture."""
    pytest.importorskip("newton")
    from monai_physio.cli.view import main
    from monai_physio.view.viewer_newton import ViewerNewton

    path = tmp_path / "scene.usdc"
    _write(path, 1.0)
    stage = Usd.Stage.Open(str(path))
    world = stage.DefinePrim("/World", "Xform")
    write_attributes(world, "PhysioViewAPI", {"play": True})
    stage.Save()
    playing = []
    run = ViewerNewton.run

    def spy(viewer: ViewerNewton, frames: Optional[int] = None) -> None:
        playing.append(viewer.playing)
        run(viewer, frames)

    monkeypatch.setattr(ViewerNewton, "run", spy)
    image = tmp_path / "view.png"
    monkeypatch.setattr(sys, "argv", ["view", str(path), "--screenshot", str(image)])
    assert main() == 0
    assert playing == [False]


def test_a_file_that_could_not_be_read_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ProcessUSDSource, "POLL_S", 0.0)
    path = tmp_path / "scene.usdc"
    _write(path, 1.0)
    source = ProcessUSDSource(path)
    source.layers()
    _write(path, 2.0)
    assert not source.changed()
    assert source.changed()
    snapshot = source._snapshot

    def locked() -> Path:
        raise OSError("locked")

    monkeypatch.setattr(source, "_snapshot", locked)
    with pytest.raises(OSError):
        source.layers()
    assert source.changed()
    monkeypatch.setattr(source, "_snapshot", snapshot)
    (shown,) = source.layers()
    assert isinstance(shown, VisualizeUSD)
    assert _width(shown) == pytest.approx(2.0)
    assert not source.changed()
