"""Tests for AortaWorkflowSimulateFlow1DNS on synthetic tubes and a synthetic arch.

Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import pyvista as pv
from pxr import Usd

pytest.importorskip("skimage")

from monai_physio.aorta import (
    AortaFlowParameters,
    AortaProcessFlow,
    AortaVisualizeFlowNS,
    AortaWorkflowSimulateFlow1DNS,
)
from monai_physio.monai_physio_base import MONAIPhysioBase
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries, Windkessel
from monai_physio.view.visualize_usd import VisualizeUSD

from .test_aorta_process_flow import BEATS, STROKE_ML, lv_volume_curve
from .test_aorta_process_geometry import AORTA, BRANCH, arch_labelmap

LENGTH_MM = 100.0
RADIUS_MM = 10.0
# Halfway between two 1 mm sections, where the trapezoidal rule integrates
# the step in the flow fraction exactly.
BRANCH_ARC_MM = 40.5


def tube_geometry(branch: bool) -> dict[str, Any]:
    """Return a straight 100 mm tube of 10 mm radius as a prepared geometry.

    The centerline has 1 mm sections; with *branch*, a ``bct`` outlet leaves
    at :data:`BRANCH_ARC_MM`.
    """
    arc = np.arange(0.0, LENGTH_MM + 0.5)
    centerline = pv.PolyData(
        np.column_stack([np.zeros_like(arc), np.zeros_like(arc), -arc]),
        lines=np.r_[len(arc), np.arange(len(arc))],
    )
    centerline.point_data["arc_length_mm"] = arc
    centerline.point_data["area_mm2"] = np.full(len(arc), math.pi * RADIUS_MM**2)
    centerline.point_data["radius_mm"] = np.full(len(arc), RADIUS_MM)
    surface = pv.Cylinder(
        center=(0.0, 0.0, -LENGTH_MM / 2),
        direction=(0.0, 0.0, 1.0),
        radius=RADIUS_MM,
        height=LENGTH_MM,
    ).triangulate()
    surface.cell_data["Region"] = np.zeros(surface.n_cells, dtype=np.int64)
    ports: dict[str, dict[str, Any]] = {
        "root": {"label_id": 10, "role": "inlet", "arc_length_mm": 0.0},
        "distal": {"label_id": 11, "role": "outlet", "arc_length_mm": LENGTH_MM},
    }
    if branch:
        ports["bct"] = {
            "label_id": 12,
            "role": "outlet",
            "arc_length_mm": BRANCH_ARC_MM,
        }
    return {"centerline": centerline, "surface": surface, "ports": ports}


def simulate(
    geometry: dict[str, Any], flow_parameters: Optional[AortaFlowParameters] = None
) -> dict[str, Any]:
    """Run three beats of the synthetic 36 mL LV curve through *geometry*."""
    flow_parameters = flow_parameters or AortaFlowParameters()
    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    workflow = AortaWorkflowSimulateFlow1DNS(flow_parameters)
    workflow.set_beats(BEATS)
    return workflow.process(
        geometry=geometry,
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )


@pytest.fixture(scope="module")
def branched_result() -> dict[str, Any]:
    """The tube with a branch, simulated with the default flow parameters."""
    return simulate(tube_geometry(branch=True))


def expected_drop(result: dict[str, Any], fraction_integral_m: np.ndarray) -> Any:
    """Return the Poiseuille and inertance drop of a uniform tube.

    *fraction_integral_m* is the integral of the flow fraction from each
    section to the distal end.
    """
    flow_parameters = AortaFlowParameters()
    area = math.pi * (RADIUS_MM * 1e-3) ** 2
    inertance = flow_parameters.density_kg_m3 / area * fraction_integral_m
    resistance = (
        8 * math.pi * flow_parameters.viscosity_pa_s / area**2 * fraction_integral_m
    )
    return (
        np.asarray(result["series"]["inlet_flow_derivative_m3_s2"])[:, None] * inertance
        + np.asarray(result["series"]["inlet_flow_m3_s"])[:, None] * resistance
    )


@pytest.mark.requires_gpu
def test_straight_tube_matches_poiseuille_and_inertance() -> None:
    """A uniform tube's pressure drop is (L - s)(rho/A dQ/dt + 8 pi mu/A^2 Q)."""
    result = simulate(tube_geometry(branch=False))
    remaining_m = (LENGTH_MM - np.arange(0.0, LENGTH_MM + 0.5)) * 1e-3
    drop = (
        result["series"]["pressure_pa"]
        - result["series"]["outlet_pressure_pa"]["distal"][:, None]
    )
    expected = expected_drop(result, remaining_m)
    np.testing.assert_allclose(drop, expected, rtol=1e-9, atol=1e-9)
    # The distal section carries the distal outlet's pressure exactly.
    series = result["series"]
    np.testing.assert_array_equal(
        series["pressure_pa"][:, -1], series["outlet_pressure_pa"]["distal"]
    )
    np.testing.assert_array_equal(
        series["root_pressure_pa"], series["pressure_pa"][:, 0]
    )
    area = math.pi * (RADIUS_MM * 1e-3) ** 2
    velocity = result["series"]["inlet_flow_m3_s"][:, None] / area
    np.testing.assert_allclose(
        result["series"]["velocity_m_s"],
        np.broadcast_to(velocity, drop.shape),
        rtol=1e-12,
    )


@pytest.mark.requires_gpu
def test_branch_takes_its_share(branched_result: dict[str, Any]) -> None:
    """Flow drops by the branch share at its port; every outlet shares P_out."""
    share = 0.17 / (0.70 + 0.17)
    arc = np.arange(0.0, LENGTH_MM + 0.5)
    expected_fraction = np.where(arc > BRANCH_ARC_MM, 1.0 - share, 1.0)
    np.testing.assert_allclose(
        branched_result["sections"]["flow_fraction"], expected_fraction
    )
    inflow = branched_result["series"]["inlet_flow_m3_s"]
    np.testing.assert_allclose(
        branched_result["series"]["flow_m3_s"],
        inflow[:, None] * expected_fraction[None, :],
    )
    outlet_flow = branched_result["series"]["outlet_flow_m3_s"]
    np.testing.assert_allclose(outlet_flow["bct"], share * inflow)
    np.testing.assert_allclose(outlet_flow["bct"] + outlet_flow["distal"], inflow)

    # Windkessels split in proportion to flow give the whole-body Windkessel.
    flow_parameters = branched_result["flow_parameters"]
    whole_body = Windkessel.from_total(
        1.0,
        flow_parameters.total_resistance_pa_s_m3,
        flow_parameters.total_compliance_m3_pa,
        flow_parameters.proximal_fraction,
        flow_parameters.initial_pressure_pa,
    )
    dt_s = float(np.diff(branched_result["series"]["times_s"])[0])
    expected_pressure = np.asarray([whole_body.advance(q, dt_s) for q in inflow])
    for pressure in branched_result["series"]["outlet_pressure_pa"].values():
        np.testing.assert_allclose(pressure, expected_pressure, rtol=1e-12)

    integral_mm = np.where(
        arc < BRANCH_ARC_MM,
        (BRANCH_ARC_MM - arc) + (LENGTH_MM - BRANCH_ARC_MM) * (1.0 - share),
        (LENGTH_MM - arc) * (1.0 - share),
    )
    drop = branched_result["series"]["pressure_pa"] - expected_pressure[:, None]
    np.testing.assert_allclose(
        drop, expected_drop(branched_result, integral_mm * 1e-3), rtol=1e-9, atol=1e-9
    )


@pytest.mark.requires_gpu
def test_summary_reports_the_last_beat(branched_result: dict[str, Any]) -> None:
    """The last beat carries the whole 36 mL ejection at 60 bpm."""
    summary = branched_result["summary"]
    assert set(summary) == {
        "heart_rate_bpm",
        "input_systolic_mmhg",
        "input_diastolic_mmhg",
        "input_mean_mmhg",
        "outlet_total_resistance_pa_s_m3",
        "outlet_total_compliance_m3_pa",
        "root_systolic_mmhg",
        "root_diastolic_mmhg",
        "root_mean_mmhg",
        "root_pulse_pressure_mmhg",
        "root_to_distal_max_mmhg",
        "root_to_distal_min_mmhg",
        "mean_pressure_change_mmhg",
        "peak_inflow_ml_s",
        "stroke_volume_ml",
        "cardiac_output_l_min",
        "outlet_flow_shares",
        "outlet_stroke_volume_ml",
        "peak_velocity_m_s",
        "peak_reynolds",
    }
    assert summary["stroke_volume_ml"] == pytest.approx(STROKE_ML, rel=1e-4)
    assert summary["cardiac_output_l_min"] == pytest.approx(2.16, rel=1e-4)
    simulated = branched_result["flow_parameters"]
    assert summary["input_systolic_mmhg"] == 112.0
    assert summary["input_diastolic_mmhg"] == 78.0
    assert summary["input_mean_mmhg"] == pytest.approx(78.0 + 34.0 / 3.0)
    assert (
        summary["outlet_total_resistance_pa_s_m3"] == simulated.total_resistance_pa_s_m3
    )
    assert summary["outlet_total_compliance_m3_pa"] == simulated.total_compliance_m3_pa
    assert sum(summary["outlet_stroke_volume_ml"].values()) == pytest.approx(
        summary["stroke_volume_ml"]
    )
    assert summary["root_diastolic_mmhg"] < summary["root_mean_mmhg"]
    assert summary["root_mean_mmhg"] < summary["root_systolic_mmhg"]
    assert summary["root_pulse_pressure_mmhg"] == pytest.approx(
        summary["root_systolic_mmhg"] - summary["root_diastolic_mmhg"]
    )
    area = math.pi * (RADIUS_MM * 1e-3) ** 2
    peak_velocity = summary["peak_inflow_ml_s"] * 1e-6 / area
    assert summary["peak_velocity_m_s"] == pytest.approx(peak_velocity, rel=1e-6)
    flow_parameters = AortaFlowParameters()
    assert summary["peak_reynolds"] == pytest.approx(
        flow_parameters.density_kg_m3
        * peak_velocity
        * 2e-3
        * RADIUS_MM
        / flow_parameters.viscosity_pa_s,
        rel=1e-6,
    )


@pytest.mark.requires_gpu
def test_outlets_are_calibrated_to_the_input_pressures() -> None:
    """The outlet pressure has the input extremes from the first beat."""
    flow_parameters = AortaFlowParameters(
        systolic_pressure_mmhg=124.0, diastolic_pressure_mmhg=82.0
    )
    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    workflow = AortaWorkflowSimulateFlow1DNS(flow_parameters)
    result = workflow.process(
        geometry=tube_geometry(branch=False),
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )
    assert workflow.flow_parameters is flow_parameters
    assert flow_parameters.total_resistance_pa_s_m3 == 3.33e8
    times = result["series"]["times_s"]
    outlet = (
        result["series"]["outlet_pressure_pa"]["distal"] / ProcessFlowBoundaries.MMHG_PA
    )
    for beat in range(BEATS):
        window = (times >= beat) & (times < beat + 1)
        assert outlet[window].max() == pytest.approx(124.0, abs=0.5)
        assert outlet[window].min() == pytest.approx(82.0, abs=0.5)
    assert abs(result["summary"]["mean_pressure_change_mmhg"]) < 0.05

    workflow = AortaWorkflowSimulateFlow1DNS(flow_parameters)
    workflow.set_calibrate_outlets(False)
    given = workflow.process(
        geometry=tube_geometry(branch=False),
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )
    assert given["flow_parameters"] is flow_parameters
    assert given["summary"]["outlet_total_resistance_pa_s_m3"] == 3.33e8


@pytest.mark.requires_gpu
def test_saved_series_and_plot(branched_result: dict[str, Any], tmp_path: Path) -> None:
    """The series and summary read back; there is no run record."""
    assert set(branched_result) == {
        "geometry",
        "flow_parameters",
        "beat_start_s",
        "inflow",
        "outlets",
        "workflow",
        "settings",
        "sections",
        "series",
        "summary",
    }
    visualize = AortaVisualizeFlowNS()
    paths = visualize.save_series(branched_result, str(tmp_path))
    assert set(paths) == {"steps", "summary"}
    series = visualize.load_series(paths["steps"])
    np.testing.assert_array_equal(
        series["pressure_pa"], branched_result["series"]["pressure_pa"]
    )
    assert "bct" in series["outlet_pressure_pa"]
    with open(paths["summary"], encoding="utf-8") as file:
        assert json.load(file) == branched_result["summary"]
    plot = Path(visualize.save_plots(branched_result, str(tmp_path)))
    assert plot.is_file() and plot.stat().st_size > 0


def test_flow_usd_draws_the_centerline_as_a_tube(
    branched_result: dict[str, Any], tmp_path: Path
) -> None:
    """The viewer draws the sections as a tube of their diameter, by value."""
    path = tmp_path / "aorta_flow.usd"
    AortaVisualizeFlowNS().save_flow_usd_1d(branched_result, str(path))
    visualize = VisualizeUSD(path)
    tube, lumen = (
        next(mesh for mesh in visualize.meshes if mesh.name.endswith(name))
        for name in ("Centerline", "Mesh")
    )
    sections = branched_result["geometry"]["centerline"].n_points
    points = visualize._mesh_points(tube, 0).reshape(sections, -1, 3)
    # The straight tube runs down the z axis of the viewer.
    np.testing.assert_allclose(
        np.linalg.norm(points[..., :2], axis=2), RADIUS_MM * 1e-3, rtol=1e-5
    )
    np.testing.assert_allclose(
        points[..., 2],
        np.broadcast_to(-1e-3 * np.arange(sections)[:, None], points.shape[:2]),
        atol=1e-7,
    )
    # Every triangle faces outward.
    corners = points.reshape(-1, 3)[tube.triangles.reshape(-1, 3)]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    centers = corners.mean(axis=1)
    assert np.all(np.sum(normals[:, :2] * centers[:, :2], axis=1) > 0)
    assert len(corners) == 2 * points.shape[1] * (sections - 1)

    values = tube.fields["mean_velocity_m_s"].values(Usd.TimeCode(3))
    series = branched_result["series"]
    dt_s = series["times_s"][1] - series["times_s"][0]
    beat = round(60.0 / branched_result["summary"]["heart_rate_bpm"] / dt_s)
    row = len(series["times_s"]) - beat + 3 * round(0.03 / dt_s)
    np.testing.assert_allclose(
        values.reshape(sections, -1),
        np.broadcast_to(series["velocity_m_s"][row][:, None], points.shape[:2]),
        rtol=1e-6,
    )
    assert lumen.opacity == pytest.approx(0.2)


@pytest.mark.requires_gpu
def test_process_prepares_a_labelmap() -> None:
    """A labelmap is prepared into root, distal and branch ports."""
    flow_parameters = AortaFlowParameters()
    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    workflow = AortaWorkflowSimulateFlow1DNS(flow_parameters)
    workflow.set_aorta_label_ids((AORTA,))
    workflow.set_branch_label_ids({"BCT": BRANCH})
    result = workflow.process(
        arch_labelmap(),
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )
    assert set(result["series"]["outlet_pressure_pa"]) == {"distal", "bct"}
    fraction = result["sections"]["flow_fraction"]
    assert fraction[0] == 1.0
    assert fraction[-1] == pytest.approx(0.70 / 0.87)
    assert result["summary"]["stroke_volume_ml"] == pytest.approx(STROKE_ML, rel=1e-4)


@pytest.mark.requires_gpu
def test_process_gives_an_absent_branch_share_to_the_other_outlets() -> None:
    """A branch label with no voxels gets no port, and its share is spread.

    The remaining outlets' shares are renormalized to sum to one, so every
    outlet together still carries the whole inflow.
    """
    flow_parameters = AortaFlowParameters()
    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    workflow = AortaWorkflowSimulateFlow1DNS(flow_parameters)
    workflow.set_aorta_label_ids((AORTA,))
    workflow.set_branch_label_ids({"BCT": BRANCH, "LCCA": BRANCH + 1})
    result = workflow.process(
        arch_labelmap(),
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )
    assert set(result["series"]["outlet_pressure_pa"]) == {"distal", "bct"}
    shares = result["summary"]["outlet_flow_shares"]
    assert shares == pytest.approx({"distal": 0.70 / 0.87, "bct": 0.17 / 0.87})
    outlet_ml = sum(result["summary"]["outlet_stroke_volume_ml"].values())
    assert outlet_ml == pytest.approx(result["summary"]["stroke_volume_ml"])


@pytest.mark.requires_gpu
def test_process_reports_progress() -> None:
    """Progress rises from 0 to 1 and never falls."""
    reports: list[tuple[float, str]] = []
    MONAIPhysioBase.set_progress_callback(
        lambda fraction, message: reports.append((fraction, message))
    )
    try:
        simulate(tube_geometry(branch=False))
    finally:
        MONAIPhysioBase.set_progress_callback(None)
    fractions = [fraction for fraction, _ in reports]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0
    assert np.all(np.diff(fractions) >= 0)


def test_process_requires_one_geometry_source() -> None:
    """Bad geometry sources, beats, time step or inflow period are errors."""
    workflow = AortaWorkflowSimulateFlow1DNS()
    # One 1 s beat at the default 60 bpm.
    inflow = np.ones(4)
    with pytest.raises(ValueError, match="exactly one"):
        workflow.process(inflow_m3_s=inflow, inflow_interval_s=0.25)
    with pytest.raises(ValueError, match="exactly one"):
        workflow.process(
            arch_labelmap(),
            geometry=tube_geometry(branch=False),
            inflow_m3_s=inflow,
            inflow_interval_s=0.25,
        )
    with pytest.raises(ValueError, match="beats"):
        workflow.set_beats(1)
        workflow.process(
            geometry=tube_geometry(branch=False),
            inflow_m3_s=inflow,
            inflow_interval_s=0.25,
        )
    with pytest.raises(ValueError, match="dt_s"):
        workflow.set_dt_s(1.5)
        workflow.process(
            geometry=tube_geometry(branch=False),
            inflow_m3_s=inflow,
            inflow_interval_s=0.25,
        )
    # Settings persist on the workflow; restore the default for what follows.
    workflow.set_dt_s(0.003)
    # A measured 0.5 s waveform repeats twice in each 1 s beat.
    with pytest.raises(ValueError, match="whole number"):
        workflow.process(
            geometry=tube_geometry(branch=False),
            inflow_m3_s=inflow,
            inflow_interval_s=0.125,
        )
