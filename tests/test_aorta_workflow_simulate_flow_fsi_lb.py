"""Tests for AortaWorkflowSimulateFlowFSILB on a synthetic aortic arch.

Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("skimage")

from monai_physio.aorta import (
    AortaFlowParameters,
    AortaVisualizeFlowLB,
    AortaWorkflowSimulateFlowFSILB,
)

from .test_aorta_process_flow import STROKE_ML
from .test_aorta_process_geometry import AORTA, BRANCH, NETGEN, arch_labelmap
from .test_aorta_workflow_simulate_flow_3d_lb import check_flow_usd, inflow_arguments
from .test_aorta_workflow_simulate_flow_3d_ns import (
    check_picture,
    check_rerun,
    check_saved_files,
)
from .test_aorta_workflow_simulate_flow_fsi_ns import check_wall_rerun
from .test_warp_flow_ns import require_cudss

DT_S = 0.01
FRAME_INTERVAL_S = 0.05
# The wall is meshed on a 1 mm grid, three spacings thick; the lattice is finer.
GEOMETRY_SPACING_MM = 1.0
SPACING_MM = 0.5
# Not the defaults, so that a run repeated from its file shows a lost setting. The
# collar is near its default, so that the wall moves as in the baseline picture.
COLLAR_MM = 2.01
MARGIN_MM = 2.5


@pytest.fixture(scope="module")
def fsi_result() -> dict[str, Any]:
    """Two beats through the synthetic arch with one branch and the default wall.

    The arch is the 56 x 24 x 64 labelmap of 1 mm voxels of
    ``test_aorta_process_geometry``; the inflow is the synthetic 36 mL LV
    curve.
    """
    require_cudss()
    workflow = AortaWorkflowSimulateFlowFSILB(AortaFlowParameters())
    workflow.set_aorta_label_ids((AORTA,))
    workflow.set_branch_label_ids({"BCT": BRANCH})
    workflow.set_beats(2)
    workflow.set_dt_s(DT_S)
    workflow.set_frame_interval_s(FRAME_INTERVAL_S)
    workflow.set_geometry_spacing_mm(GEOMETRY_SPACING_MM)
    workflow.set_spacing_mm(SPACING_MM)
    workflow.set_collar_mm(COLLAR_MM)
    workflow.set_margin_mm(MARGIN_MM)
    return workflow.process(arch_labelmap(), **inflow_arguments())


@NETGEN
@pytest.mark.requires_gpu
def test_coupling_converges_and_conserves_volume(fsi_result: dict[str, Any]) -> None:
    """Every step converges; root - outflow - dV/dt is small in the last beat.

    In a development run the largest last-beat imbalance was 0.52% of the
    peak inflow, with 2.9 coupling iterations per step on average and 5 at
    most.  The lattice keeps its mass to the solver's own tolerance.
    """
    summary = fsi_result["summary"]
    series = fsi_result["series"]
    assert summary["unconverged_coupling_steps"] == 0
    assert np.all(series["converged"])
    assert summary["max_wall_residual"] <= 1e-6
    assert summary["max_coupling_iterations"] <= 10
    assert summary["max_net_port_flow_relative"] < 2e-2
    assert summary["max_mass_residual"] < 1e-3
    assert np.ptp(series["volume_m3"]) > 0
    # The ports and their rims do not move.
    lattice = fsi_result["lattice"]
    ports = np.unique(lattice["surface_faces"][lattice["surface_regions"] != 0])
    displacement = fsi_result["frames"]["wall_displacement_m"]
    np.testing.assert_array_equal(displacement[:, ports], 0)
    assert np.abs(displacement).max() > 0


@NETGEN
@pytest.mark.requires_gpu
def test_summary_reports_compliance_and_wall(fsi_result: dict[str, Any]) -> None:
    """The summary has the lattice keys plus the wall's; the compliances add up.

    The lumen's dynamic dV/dP is close to the static wall solve's; the
    relaxation is set from the wall over the lattice compliance.
    """
    summary = fsi_result["summary"]
    run = fsi_result["run"]
    wall_keys = {
        "total_compliance_m3_pa",
        "wall_compliance_m3_pa",
        "peak_wall_displacement_mm",
        "peak_outward_wall_displacement_mm",
        "lumen_volume_ml",
        "volume_strain_percent",
        "diameter_strain_percent",
        "lumen_compliance_m3_pa",
        "distensibility_per_mmhg",
        "bramwell_hill_wave_speed_m_s",
        "mean_coupling_iterations",
        "max_coupling_iterations",
        "capped_coupling_steps",
        "unconverged_coupling_steps",
        "max_coupling_residual",
        "max_coupling_residual_m",
        "max_wall_residual",
    }
    lattice_keys = {"max_mach", "max_mass_residual"}
    assert wall_keys | lattice_keys <= set(summary)
    assert summary["stroke_volume_ml"] == pytest.approx(STROKE_ML, rel=1e-3)
    assert summary["outlet_total_compliance_m3_pa"] == pytest.approx(
        summary["total_compliance_m3_pa"]
        - summary["wall_compliance_m3_pa"]
        - run["lattice_compliance_m3_pa"]
    )
    assert run["coupling"]["relaxation"] == pytest.approx(
        1 / (1 + summary["wall_compliance_m3_pa"] / run["lattice_compliance_m3_pa"])
    )
    assert summary["lumen_compliance_m3_pa"] == pytest.approx(
        summary["wall_compliance_m3_pa"], rel=0.3
    )
    assert summary["peak_outward_wall_displacement_mm"] > 0
    assert summary["volume_strain_percent"] > summary["diameter_strain_percent"] > 0
    assert summary["max_mach"] < 0.3
    fluid = fsi_result["frames"]["fluid_nodes"]
    assert fluid.shape == fsi_result["frames"]["pressure_pa"].shape
    assert np.all(np.isfinite(fsi_result["frames"]["pressure_pa"][fluid]))
    assert np.all(np.isnan(fsi_result["frames"]["pressure_pa"][~fluid]))
    assert np.all(fsi_result["series"]["root_pressure_pa"] > 0)


@NETGEN
@pytest.mark.requires_gpu
def test_flow_usd_opens_in_the_viewer(
    fsi_result: dict[str, Any], tmp_path: Path
) -> None:
    """monai-physio-view shows the moving lumen of the USD file and its flow."""
    check_flow_usd(fsi_result, tmp_path / "aorta_flow.usd")


@NETGEN
@pytest.mark.requires_gpu
def test_saved_files_hold_the_result(
    fsi_result: dict[str, Any], tmp_path: Path
) -> None:
    """The series, run record, summary and flow are saved; the view matches."""
    check_saved_files(AortaVisualizeFlowLB(), fsi_result, tmp_path)
    check_picture(
        tmp_path,
        "aorta_workflow_simulate_flow_fsi_lb",
        "view_pressure.png",
        "pressure_pa",
    )


@NETGEN
@pytest.mark.requires_gpu
def test_a_run_is_repeated_from_its_file(
    fsi_result: dict[str, Any], tmp_path: Path
) -> None:
    """The USD file alone gives the flow, the pressure and the wall motion again."""
    path = tmp_path / "aorta_flow.usd"
    again = check_rerun(AortaVisualizeFlowLB(), fsi_result, path)
    assert again["settings"]["collar_mm"] == COLLAR_MM
    assert again["settings"]["margin_mm"] == MARGIN_MM
    check_wall_rerun(fsi_result, again, "lattice", "wall_displacement_m")


def test_settings_are_checked() -> None:
    """The geometry spacing and the margin must be positive."""
    workflow = AortaWorkflowSimulateFlowFSILB()
    with pytest.raises(ValueError, match="geometry_spacing_mm"):
        workflow.set_geometry_spacing_mm(0.0)
    with pytest.raises(ValueError, match="margin_mm"):
        workflow.set_margin_mm(0.0)


def test_process_rejects_a_mesh_without_a_wall() -> None:
    """A rigid lumen mesh lacks the wall keys the FSI model needs."""
    ports = {
        "root": {"label_id": 10, "role": "inlet"},
        "distal": {"label_id": 11, "role": "outlet"},
    }
    mesh = {
        "points_mm": np.zeros((4, 3)),
        "tetrahedra": np.array([[0, 1, 2, 3]]),
        "boundary_faces": np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]),
        "boundary_regions": np.array([0, 10, 11, 0]),
    }
    with pytest.raises(ValueError, match="wall_points_mm"):
        AortaWorkflowSimulateFlowFSILB().process(
            geometry={"ports": ports, "wall_thickness_mm": 3.0},
            mesh=mesh,
            inflow_m3_s=np.array([0.0, 1e-4, 1e-4, 0.0]),
            inflow_interval_s=0.25,
        )
