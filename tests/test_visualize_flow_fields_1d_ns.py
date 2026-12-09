"""Tests of the 1D flow-field viewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from monai_physio import VisualizeFlowFields1DNS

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


def test_movie_covers_the_requested_beat_with_fixed_color_limits(
    results: Path,
) -> None:
    """Frames are one per interval from ``start_s``; limits span those frames."""
    viewer = VisualizeFlowFields1DNS(results)
    try:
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
    finally:
        viewer.plotter.close()


def test_unknown_field_is_rejected(results: Path) -> None:
    """Only velocity and pressure are shown."""
    viewer = VisualizeFlowFields1DNS(results)
    try:
        with pytest.raises(ValueError, match="Unknown field"):
            viewer.set_field("displacement")
    finally:
        viewer.plotter.close()
