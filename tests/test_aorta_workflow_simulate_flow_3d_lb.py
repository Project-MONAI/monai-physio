"""Tests for AortaWorkflowSimulateFlow3DLB on a synthetic aortic arch.

Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("skimage")

from monai_physio.aorta import (
    AortaFlowParameters,
    AortaProcessFlow,
    AortaVisualizeFlowLB,
    AortaWorkflowSimulateFlow3DLB,
)
from monai_physio.view import VisualizeFlowUSD
from monai_physio.view.process_usd_source import ProcessUSDSource
from monai_physio.view.visualize_usd import VisualizeUSD

from .test_aorta_process_flow import STROKE_ML, lv_volume_curve
from .test_aorta_process_geometry import AORTA, BRANCH, arch_labelmap
from .test_aorta_workflow_simulate_flow_3d_ns import (
    check_picture,
    check_rerun,
    check_saved_files,
)

DT_S = 0.01
FRAME_INTERVAL_S = 0.05
SPACING_MM = 0.5


def arch_inflow() -> tuple[np.ndarray, float]:
    """Return the synthetic 36 mL LV inflow at the default heart rate."""
    return AortaProcessFlow.lv_inflow(
        lv_volume_curve(), AortaFlowParameters().heart_rate_bpm
    )


def inflow_arguments() -> dict[str, Any]:
    """Return the ``process`` inflow arguments of :func:`arch_inflow`."""
    inflow, interval_s = arch_inflow()
    return {"inflow_m3_s": inflow, "inflow_interval_s": interval_s}


def check_flow_usd(result: dict[str, Any], path: Path) -> None:
    """Write a lattice result as USD and check what the viewer makes of it."""
    AortaVisualizeFlowLB().save_flow_usd(result, str(path))
    surfaces, flow = ProcessUSDSource(path).layers()
    assert isinstance(surfaces, VisualizeUSD) and isinstance(flow, VisualizeFlowUSD)
    frames = result["frames"]
    assert surfaces.surfaces("pressure_pa") == ["/World/aorta_flow/Lumen"]
    np.testing.assert_allclose(
        flow.times, frames["times_s"] - frames["times_s"][0], atol=1e-6
    )
    np.testing.assert_allclose(surfaces.times, flow.times)
    speed = np.linalg.norm(frames["velocity_m_s"], axis=2)
    assert 0.5 * speed.max() < flow.speed_limits()[1] <= speed.max()
    # Drawing needs the renderer of the view extra.
    if find_spec("newton") is None:
        return
    from monai_physio.view.viewer_newton import ViewerNewton

    viewer = ViewerNewton([surfaces, flow], headless=True, width=320, height=240)
    viewer.set_time(float(flow.times[int(np.argmax(frames["inlet_flow_m3_s"]))]))
    images = []
    for visible, mode in ((False, "none"), (True, "none"), (True, "streamlines")):
        surfaces.set_visible(visible)
        surfaces.set_opacity(0.3)
        flow.set_mode(mode)
        viewer.frame()
        images.append(viewer.pixels().astype(int))
    viewer.close()
    # The lumen, then the streamlines in it, change the picture.
    changed = [np.abs(b - a).max(axis=2) > 8 for a, b in pairwise(images)]
    assert changed[0].sum() > 500
    assert changed[1].sum() > 100


@pytest.fixture(scope="module")
def arch_result() -> dict[str, Any]:
    """Two beats through the synthetic arch with one branch, at 0.5 mm.

    The arch is the 56 x 24 x 64 labelmap of 1 mm voxels of
    ``test_aorta_process_geometry``; the inflow is the synthetic 36 mL LV
    curve.
    """
    workflow = AortaWorkflowSimulateFlow3DLB(AortaFlowParameters())
    workflow.set_aorta_label_ids((AORTA,))
    workflow.set_branch_label_ids({"BCT": BRANCH})
    workflow.set_beats(2)
    workflow.set_dt_s(DT_S)
    workflow.set_frame_interval_s(FRAME_INTERVAL_S)
    workflow.set_spacing_mm(SPACING_MM)
    return workflow.process(arch_labelmap(), **inflow_arguments())


@pytest.mark.requires_gpu
def test_flow_is_conserved(arch_result: dict[str, Any]) -> None:
    """The root carries the inflow and the outlets all the lattice does not store.

    Port flows are step means, and the N lattice steps of a step take the
    inflow at 1/N, ..., N/N of its linear ramp from the sample before. The
    net port flow is
    the lattice compliance times the rate of change of the root pressure,
    within 2 % of the peak inflow.
    """
    series = arch_result["series"]
    inflow = series["inlet_flow_m3_s"]
    peak = inflow.max()
    previous = np.r_[0.0, inflow[:-1]]
    lattice_steps = arch_result["run"]["lattice_steps_per_step"]
    ramp_mean = previous + (inflow - previous) * (lattice_steps + 1) / (
        2 * lattice_steps
    )
    np.testing.assert_allclose(
        series["root_flow_m3_s"], ramp_mean, rtol=0, atol=1e-5 * peak
    )
    net = series["root_flow_m3_s"] - sum(series["outlet_flow_m3_s"].values())
    stored = arch_result["run"]["lattice_compliance_m3_pa"] * np.gradient(
        series["root_pressure_pa"], DT_S
    )
    assert np.abs(net - stored).max() < 0.02 * peak
    assert arch_result["summary"]["max_net_port_flow_relative"] < 0.02
    assert set(series["outlet_flow_m3_s"]) == {"distal", "bct"}


@pytest.mark.requires_gpu
def test_calibration_counts_the_lattice_compliance(arch_result: dict[str, Any]) -> None:
    """The lattice blood's compliance is V / (rho c^2) and the outlets the rest.

    The compliance of the 0.5 mm lattice is that of the lumen volume at the
    lattice sound speed; the outlets calibrated behind it are less compliant
    than those of a rigid model stepped the same way, every lattice step, by
    a few lattice compliances (the fit moves the resistance too).
    """
    run = arch_result["run"]
    lattice = arch_result["lattice"]
    corners = (lattice["surface_points_mm"] * 1e-3)[lattice["surface_faces"]]
    volume = abs(np.sum(corners[:, 0] * np.cross(corners[:, 1], corners[:, 2]))) / 6
    flow_parameters = arch_result["flow_parameters"]
    assert run["lattice_compliance_m3_pa"] == pytest.approx(
        volume / (flow_parameters.density_kg_m3 * run["sound_speed_m_s"] ** 2)
    )
    rigid = AortaProcessFlow().calibrated(
        AortaFlowParameters(),
        *arch_inflow(),
        DT_S,
        substeps=run["lattice_steps_per_step"],
    )
    assert (
        flow_parameters.total_compliance_m3_pa
        < rigid.total_compliance_m3_pa
        < flow_parameters.total_compliance_m3_pa + 5 * run["lattice_compliance_m3_pa"]
    )


@pytest.mark.requires_gpu
def test_summary_reports_the_last_beat(arch_result: dict[str, Any]) -> None:
    """The summary has the NS workflow's flow keys plus the lattice's."""
    summary = arch_result["summary"]
    assert {
        "root_systolic_mmhg",
        "root_diastolic_mmhg",
        "root_mean_mmhg",
        "outlet_flow_shares",
        "outlet_stroke_volume_ml",
        "peak_speed_m_s",
        "peak_speed_away_from_outlets_m_s",
        "max_net_port_flow_relative",
        "max_mach",
        "max_mass_residual",
    } <= set(summary)
    assert summary["stroke_volume_ml"] == pytest.approx(STROKE_ML, rel=1e-3)
    assert sum(summary["outlet_flow_shares"].values()) == pytest.approx(1, abs=1e-2)
    assert (
        summary["root_diastolic_mmhg"]
        < summary["root_mean_mmhg"]
        < summary["root_systolic_mmhg"]
    )
    assert abs(summary["mean_pressure_change_mmhg"]) < 1.0
    assert summary["max_mach"] < 0.3
    assert summary["max_mass_residual"] < 1e-3
    frame_times = arch_result["frames"]["times_s"]
    assert len(frame_times) == round(1.0 / FRAME_INTERVAL_S)
    assert frame_times[0] > arch_result["series"]["times_s"][-1] - 1.0
    assert arch_result["frames"]["velocity_m_s"].shape[1] == len(
        arch_result["lattice"]["nodes"]
    )


@pytest.mark.requires_gpu
def test_flow_usd_opens_in_the_viewer(
    arch_result: dict[str, Any], tmp_path: Path
) -> None:
    """monai-physio-view shows the lumen of the USD file and its flow."""
    check_flow_usd(arch_result, tmp_path / "aorta_flow.usd")


@pytest.mark.requires_gpu
def test_saved_files_hold_the_result(
    arch_result: dict[str, Any], tmp_path: Path
) -> None:
    """The series, run record, summary and flow are saved; the view matches."""
    assert set(arch_result) == {
        "geometry",
        "flow_parameters",
        "beat_start_s",
        "inflow",
        "outlets",
        "workflow",
        "settings",
        "lattice",
        "series",
        "frames",
        "run",
        "summary",
    }
    check_saved_files(AortaVisualizeFlowLB(), arch_result, tmp_path)
    check_picture(
        tmp_path, "aorta_workflow_simulate_flow_3d_lb", "view_velocity.png", None
    )


@pytest.mark.requires_gpu
def test_the_usd_file_runs_again(arch_result: dict[str, Any], tmp_path: Path) -> None:
    """The USD file alone holds all that the simulation started from."""
    again = check_rerun(AortaVisualizeFlowLB(), arch_result, tmp_path / "flow.usd")
    np.testing.assert_array_equal(
        again["lattice"]["nodes"], arch_result["lattice"]["nodes"]
    )


def test_settings_are_checked() -> None:
    """Lattice settings must be positive (the eddy viscosity non-negative)."""
    workflow = AortaWorkflowSimulateFlow3DLB()
    with pytest.raises(ValueError, match="spacing_mm"):
        workflow.set_spacing_mm(0.0)
    with pytest.raises(ValueError, match="sound_speed_m_s"):
        workflow.set_sound_speed_m_s(-1.0)
    with pytest.raises(ValueError, match="smagorinsky"):
        workflow.set_smagorinsky(-0.1)
    with pytest.raises(ValueError, match="memory_limit_gb"):
        workflow.set_memory_limit_gb(0.0)


@pytest.mark.requires_gpu
def test_memory_limit_is_enforced(arch_result: dict[str, Any]) -> None:
    """A lattice larger than the memory limit is refused before it is built."""
    workflow = AortaWorkflowSimulateFlow3DLB()
    workflow.set_memory_limit_gb(1e-4)
    with pytest.raises(ValueError, match="GB limit"):
        workflow.process(geometry=arch_result["geometry"], **inflow_arguments())
