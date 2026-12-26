"""Tests of the saved-flow visualizers on a 4 x 4 x 9 point box of tetrahedra."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv
from PIL import Image

from monai_physio.view import Camera, VisualizeFlowFieldsNS

pytestmark = pytest.mark.requires_gpu

FRAMES = 6
SPACING_M = 0.004


class _Recorder:
    """A DrawTarget that keeps the last call and its hidden flag per object."""

    def __init__(self) -> None:
        self.last: dict[str, dict[str, Any]] = {}

    def _record(self, kind: str, name: str, **arguments: Any) -> None:
        self.last[name] = {"kind": kind, **arguments}

    def remove_mesh(self, name: str) -> None:
        raise AssertionError("nothing is removed here")

    def log_mesh(self, name: str, points: Any, indices: Any, **kwargs: Any) -> None:
        self._record("mesh", name, points=points, indices=indices, **kwargs)

    def log_points(self, name: str, points: Any, radii: Any = None, colors: Any = None,
                   hidden: bool = False) -> None:  # fmt: skip
        self._record("points", name, points=points, colors=colors, hidden=hidden)

    def log_lines(self, name: str, starts: Any, ends: Any, colors: Any,
                  width: float = 0.01, hidden: bool = False) -> None:  # fmt: skip
        self._record("lines", name, starts=starts, ends=ends, hidden=hidden)

    def log_arrows(self, name: str, starts: Any, ends: Any, colors: Any,
                   width: float = 0.01, hidden: bool = False) -> None:  # fmt: skip
        self._record("arrows", name, starts=starts, ends=ends, hidden=hidden)

    def hidden(self, name: str) -> bool:
        return bool(self.last[name]["hidden"])


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Write the result folder of a 6 frame run in a 12 x 12 x 32 mm box."""
    box = pv.ImageData(
        dimensions=(4, 4, 9), spacing=(SPACING_M, SPACING_M, SPACING_M)
    ).cast_to_unstructured_grid()
    box = box.triangulate()
    points = np.asarray(box.points)
    tets = np.asarray(box.cells_dict[pv.CellType.TETRA], dtype=np.int64)
    pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]
    edges = np.unique(np.sort(tets[:, pairs].reshape(-1, 2), axis=1), axis=0)
    np.savez(tmp_path / "mesh.npz", points_m=points, tetrahedra=tets, edges=edges)
    nodes = np.concatenate([points, points[edges].mean(axis=1)])
    flux = 1e-6 * np.array([10.0, 60.0, 130.0, 90.0, 40.0, 10.0])
    np.savez(
        tmp_path / "time.npz",
        frame_times_s=0.1 * np.arange(FRAMES),
        frame_inlet_flow_m3_s=flux,
    )
    speed = flux / flux.max()
    profile = 1.0 + nodes[:, 0] / nodes[:, 0].max()
    velocity = np.zeros((FRAMES, len(nodes), 3), np.float32)
    velocity[:, :, 2] = speed[:, None] * profile[None]
    np.save(tmp_path / "velocity_m_s.npy", velocity)
    pressure = 1.6e4 + 500.0 * speed[:, None] * (points[:, 2] / points[:, 2].max())
    np.save(tmp_path / "pressure_pa.npy", pressure.astype(np.float32))
    return tmp_path


@pytest.fixture
def viewer(results: Path) -> VisualizeFlowFieldsNS:
    return VisualizeFlowFieldsNS(results, caption="synthetic")


def test_opens_at_peak_inflow_with_the_fields(viewer: VisualizeFlowFieldsNS) -> None:
    """The frame of peak inflow shows pressure; displacement needs a moving wall."""
    assert viewer.index == 2
    assert viewer.field == "pressure"
    assert set(viewer.fields) == {"velocity", "pressure"}
    assert viewer.limits["velocity"][0] == 0.0
    snapshot = viewer.snapshot()
    assert snapshot["slice_points"] > 0
    assert snapshot["display_limits"][0] < snapshot["display_limits"][1]
    viewer.set_color_mode("global")
    assert viewer.snapshot()["display_limits"] == pytest.approx(
        viewer.limits["pressure"]
    )


def test_camera_looks_at_the_lumen_from_the_front_turned_and_tilted(
    viewer: VisualizeFlowFieldsNS,
) -> None:
    """The default view is turned 30 degrees about the vertical and tilted 25."""
    camera = viewer.cameras["front"]
    assert camera.yaw == pytest.approx(120.0)
    assert camera.pitch == pytest.approx(-25.0)
    center = np.asarray(viewer.grid.center)
    yaw, pitch = np.radians(camera.yaw), np.radians(camera.pitch)
    forward = [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]
    offset = center - np.asarray(camera.position)
    np.testing.assert_allclose(offset / np.linalg.norm(offset), forward, atol=1e-6)
    assert isinstance(camera, Camera)


def test_invalid_settings_are_rejected(viewer: VisualizeFlowFieldsNS) -> None:
    """Unknown names and non-positive counts raise before changing the state."""
    with pytest.raises(ValueError, match="Unknown color mode"):
        viewer.set_color_mode("none")
    with pytest.raises(ValueError, match="Unknown slice axis"):
        viewer.set_slice("w", 0.5)
    with pytest.raises(ValueError, match="Unknown field"):
        viewer.set_field("displacement")
    with pytest.raises(ValueError, match="positive"):
        viewer.set_streamlines(True, count=0)
    with pytest.raises(ValueError, match="positive"):
        viewer.set_particles(True, step_s=0.0)
    assert not viewer.streamlines_visible and not viewer.particles_visible


def test_slice_arrows_are_hidden_again_after_they_were_shown(
    viewer: VisualizeFlowFieldsNS,
) -> None:
    """Objects that persist in the viewer are hidden, not dropped, when toggled."""
    target = _Recorder()
    viewer.draw(target)
    assert "flow/vectors" not in target.last
    assert not target.hidden("flow/slice")
    viewer.set_vectors(True)
    viewer.draw(target)
    assert not target.hidden("flow/vectors")
    stride_points = target.last["flow/vectors"]["starts"].shape[0]
    assert 0 < stride_points <= viewer.slice.n_points
    viewer.set_vectors(False)
    viewer.draw(target)
    assert target.hidden("flow/vectors")


def test_slice_moves_with_its_position(viewer: VisualizeFlowFieldsNS) -> None:
    """The slice lies in the plane at the given fraction of the lumen bounds."""
    viewer.set_slice("z", 0.25)
    target = _Recorder()
    viewer.draw(target)
    z = target.last["flow/slice"]["points"].numpy()[:, 2]
    low, high = viewer.grid.bounds[4:6]
    np.testing.assert_allclose(z, low + 0.25 * (high - low), atol=1e-6)


def test_streamlines_follow_the_flow_and_hide_again(
    viewer: VisualizeFlowFieldsNS,
) -> None:
    """Each streamline has the requested segments, advancing along +z."""
    viewer.set_streamlines(True, count=8, steps=5)
    target = _Recorder()
    viewer.draw(target)
    lines = target.last["flow/streamlines"]
    assert not lines["hidden"]
    starts, ends = lines["starts"].numpy(), lines["ends"].numpy()
    assert starts.shape == (40, 3)
    assert np.all(ends[:, 2] >= starts[:, 2] - 1e-6)
    assert np.any(ends[:, 2] > starts[:, 2] + 1e-4)
    viewer.set_streamlines(False)
    viewer.draw(target)
    assert target.hidden("flow/streamlines")


def test_particles_stay_in_the_lumen_and_move(viewer: VisualizeFlowFieldsNS) -> None:
    """Particles advect through the field by one step per draw."""
    viewer.set_particles(True, count=50, step_s=0.2)
    target = _Recorder()
    viewer.draw(target)
    first = target.last["flow/particles"]["points"].numpy().copy()
    viewer.draw(target)
    second = target.last["flow/particles"]["points"].numpy()
    assert first.shape == (50, 3)
    lower, upper = np.asarray(viewer.grid.bounds).reshape(3, 2).T
    assert np.all(second >= lower - 1e-4) and np.all(second <= upper + 1e-4)
    assert not np.allclose(first, second)
    assert target.last["flow/particles"]["colors"].shape == (50,)
    viewer.set_particles(False)
    viewer.draw(target)
    assert target.hidden("flow/particles")


def test_screenshot_has_a_scalar_bar_and_keeps_the_frame(
    viewer: VisualizeFlowFieldsNS, tmp_path: Path
) -> None:
    """The legend strip runs from the field's high color above to its low below."""
    pytest.importorskip("newton")
    viewer.set_time(4)
    pixels = viewer.screenshot(tmp_path / "view.png")
    assert viewer.index == 4
    assert pixels.shape == (800, 1100, 3)
    assert np.array_equal(np.asarray(Image.open(tmp_path / "view.png")), pixels)
    x = int(0.84 * 1100) + 5
    top, bottom = pixels[int(0.28 * 800) + 5, x], pixels[int(0.78 * 800) - 5, x]
    assert top.astype(int).sum() > bottom.astype(int).sum()


def test_movie_has_one_frame_per_saved_frame_from_the_start_time(
    viewer: VisualizeFlowFieldsNS, tmp_path: Path
) -> None:
    """Frames from ``start_s`` on are recorded with limits fixed over them."""
    pytest.importorskip("newton")
    pytest.importorskip("imageio_ffmpeg")
    viewer.set_field("velocity")
    report = viewer.record_movie(tmp_path / "movie.mp4", start_s=0.2)
    assert (tmp_path / "movie.mp4").stat().st_size > 0
    assert report["frames"] == 4
    assert report["times_s"] == pytest.approx([0.2, 0.5])
    assert viewer.color_mode == "global"
    assert report["color_limits"] == pytest.approx(
        viewer.field_limits("velocity", np.arange(2, 6))
    )


def test_values_outside_the_color_range_reach_the_cutting_plane(
    viewer: VisualizeFlowFieldsNS,
) -> None:
    """The plane interpolates the values; the viewer clips them afterwards."""
    viewer.set_field("velocity")
    viewer.limits["velocity"] = (0.5, 1.0)
    viewer.set_color_mode("global")
    target = _Recorder()
    viewer.draw(target)
    low, high = viewer.display_limits
    values = np.asarray(viewer.surface["display"])
    assert (low, high) == (0.5, 1.0) and values.max() > high
    np.testing.assert_allclose(
        target.last["flow/lumen"]["scalars"].numpy(),
        (values - low) / (high - low),
        rtol=1e-5,
    )
