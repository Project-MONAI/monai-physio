"""Tests of the 1D flow-field viewer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv

from monai_physio.view import VisualizeFlowFields1DNS

pytestmark = pytest.mark.requires_gpu


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Write a results folder of a 5 s run with a 1 s beat over 20 sections."""
    times = (np.arange(500) + 0.5) * 0.01
    sections = np.linspace(0.0, 1.0, 20)
    inflow = np.clip(np.sin(2 * np.pi * times), 0.0, None) * 1e-4
    np.savez(
        tmp_path / "fields.npz",
        times_s=times,
        inlet_flow_m3_s=inflow,
        velocity_m_s=inflow[:, None] * (1.0 + sections) * 1e3,
        pressure_pa=1.6e4 + inflow[:, None] * 1e7 * (1.0 - sections),
    )
    line = np.c_[np.zeros(20), np.zeros(20), -100.0 * sections]
    pv.lines_from_points(line).save(tmp_path / "centerline.vtp")
    pv.Cylinder(center=(0, 0, -50), direction=(0, 0, 1), height=100).save(
        tmp_path / "lumen_surface.vtp"
    )
    return tmp_path


class _Recorder:
    """A DrawTarget that keeps the arguments of each call by object name."""

    def __init__(self) -> None:
        self.calls: dict[str, dict[str, Any]] = {}

    def remove_mesh(self, name: str) -> None:
        raise AssertionError("nothing is removed here")

    def log_mesh(self, name: str, points: Any, indices: Any, **kwargs: Any) -> None:
        self.calls[name] = {"points": points, **kwargs}

    def log_lines(
        self, name: str, starts: Any, ends: Any, colors: Any, **_: Any
    ) -> None:
        self.calls[name] = {"starts": starts, "ends": ends, "colors": colors}


def test_draw_sends_the_lumen_and_a_colored_centerline_in_metres(
    results: Path,
) -> None:
    """The saved millimetres are drawn as metres; each segment has a color."""
    viewer = VisualizeFlowFields1DNS(results)
    target = _Recorder()
    viewer.draw(target)  # type: ignore[arg-type]
    assert np.abs(target.calls["flow1d/lumen"]["points"].numpy()).max() < 0.2
    lines = target.calls["flow1d/centerline"]
    assert lines["starts"].shape == (19,)
    np.testing.assert_allclose(lines["ends"].numpy()[-1], [0.0, 0.0, -0.1], atol=1e-6)
    assert lines["colors"].shape == (19,)
    assert viewer.times[viewer.index] == pytest.approx(0.245)


def test_movie_covers_the_requested_beat_with_fixed_color_limits(
    results: Path,
) -> None:
    """Frames are one per interval from ``start_s``; limits span those frames."""
    pytest.importorskip("newton")
    pytest.importorskip("imageio_ffmpeg")
    viewer = VisualizeFlowFields1DNS(results)
    report = viewer.record_movie(
        results / "movie.mp4", start_s=4.0, frame_interval_s=0.05
    )
    assert (results / "movie.mp4").stat().st_size > 0
    assert report["frames"] == 20
    assert report["times_s"][0] >= 4.0 - 1e-9
    assert report["color_limits"][0] == pytest.approx(0.0)
    assert report["color_limits"][1] == pytest.approx(
        viewer.values["velocity"][viewer.times >= 4.0].max()
    )


def test_screenshot_charts_the_inflow_and_keeps_the_frame(
    results: Path,
) -> None:
    """The screenshot has the inflow panel, and the shown time is unchanged."""
    pytest.importorskip("newton")
    viewer = VisualizeFlowFields1DNS(results)
    viewer.set_time(100)
    pixels = viewer.screenshot(results / "view.png")
    assert viewer.index == 100
    assert pixels.shape == (800, 1100, 3)
    panel = pixels[int(0.2 * 800) + 5, int(0.02 * 1100) + 5]
    assert panel.tolist() != pixels[5, 1095].tolist()


def test_unknown_field_is_rejected(results: Path) -> None:
    """Only velocity and pressure are shown."""
    viewer = VisualizeFlowFields1DNS(results)
    with pytest.raises(ValueError, match="Unknown field"):
        viewer.set_field("displacement")
