"""Tests for AortaVisualizeFlow plots of a synthetic flow result."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from monai_physio.aorta import AortaVisualizeFlow
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries
from monai_physio.process_tests import ProcessTests

# Agg renders with matplotlib's own fonts; the tolerance covers antialiasing
# differences between platforms, far below a missing curve or panel.
PX_TOL = 10.0
MAX_PX = 2000


def synthetic_result(wall: bool) -> dict[str, Any]:
    """Three beats at 60 bpm sampled every 10 ms, with a wall if *wall*."""
    times = (np.arange(300) + 0.5) * 0.01
    phase = times % 1.0
    inflow = np.where(phase < 0.3, 4e-4 * np.sin(np.pi * phase / 0.3), 0.0)
    root = (80 + 40 * np.exp(-(((phase - 0.25) / 0.1) ** 2))) * (
        ProcessFlowBoundaries.MMHG_PA
    )
    series: dict[str, Any] = {
        "times_s": times,
        "inlet_flow_m3_s": inflow,
        "root_pressure_pa": root,
        "outlet_pressure_pa": {"distal": 0.95 * root, "bct": 0.97 * root},
        "outlet_flow_m3_s": {"distal": 0.7 * inflow, "bct": 0.3 * inflow},
    }
    if wall:
        series["volume_m3"] = 1e-4 + 2e-6 * np.sin(2 * np.pi * phase)
        series["max_displacement_m"] = 5e-4 * (1 + np.sin(2 * np.pi * phase))
    return {"series": series, "summary": {"heart_rate_bpm": 60.0}}


@pytest.mark.parametrize("wall", [False, True], ids=["rigid", "wall"])
def test_save_plots_matches_the_baseline(wall: bool, tmp_path: Path) -> None:
    """The pressure and flow plot, with a wall panel for a moving wall."""
    plot = Path(AortaVisualizeFlow().save_plots(synthetic_result(wall), str(tmp_path)))
    name = f"pressure_flow_{'wall' if wall else 'rigid'}.png"
    plot.rename(tmp_path / name)
    checks = ProcessTests(class_name="aorta_visualize_flow", results_dir=tmp_path)
    assert checks.compare_result_to_baseline_image(
        name,
        per_pixel_absolute_error_tol=PX_TOL,
        max_number_of_pixels_above_tol=MAX_PX,
        total_absolute_error_tol=float("inf"),
    )
