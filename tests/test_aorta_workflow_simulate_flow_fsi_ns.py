"""Tests for AortaWorkflowSimulateFlowFSINS on a synthetic aortic arch.

Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pxr import Usd, UsdGeom

pytest.importorskip("skimage")

from monai_physio.aorta import (
    AortaFlowParameters,
    AortaProcessFlow,
    AortaProcessFlowUSD,
    AortaProcessGeometry,
    AortaVisualizeFlowNS,
    AortaWorkflowSimulateFlow3DNS,
    AortaWorkflowSimulateFlowFSINS,
)
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries
from monai_physio.process_volumetric_mesh import ProcessVolumetricMesh
from monai_physio.usd_schema import attribute_name, read_attributes, read_regions
from monai_physio.warp_flow_ns import WarpFlowNS

from .test_aorta_process_flow import STROKE_ML, lv_volume_curve
from .test_aorta_process_geometry import AORTA, BRANCH, NETGEN, arch_labelmap
from .test_aorta_workflow_simulate_flow_3d_ns import (
    check_picture,
    check_rerun,
    check_saved_files,
)
from .test_warp_flow_ns import require_cudss

DT_S = 0.01
FRAME_INTERVAL_S = 0.05
# The workflow meshes the default 1.5 mm wall three 1 mm grid spacings thick.
SPACING_MM = 1.0
# Not the default, so that a run repeated from its file shows a lost setting, and
# near it, so that the wall moves as in the baseline picture.
COLLAR_MM = 2.01
MESHED_WALL_MM = 3.0
# Largest change of the wall motion (L2 norm, relative to the motion) when a run is
# repeated, in the frames before the last ejection and over the whole last beat.
WALL_RERUN_DIASTOLE = 0.001
WALL_RERUN_BEAT = 0.02


def run_fsi(flow_parameters: AortaFlowParameters) -> dict[str, Any]:
    """Two beats through the synthetic arch with one branch.

    The arch is the 56 x 24 x 64 labelmap of 1 mm voxels of
    ``test_aorta_process_geometry``; the inflow is the synthetic 36 mL LV
    curve.
    """
    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    workflow = AortaWorkflowSimulateFlowFSINS(flow_parameters)
    workflow.set_aorta_label_ids((AORTA,))
    workflow.set_branch_label_ids({"BCT": BRANCH})
    workflow.set_beats(2)
    workflow.set_dt_s(DT_S)
    workflow.set_spacing_mm(SPACING_MM)
    workflow.set_collar_mm(COLLAR_MM)
    workflow.set_frame_interval_s(FRAME_INTERVAL_S)
    return workflow.process(
        arch_labelmap(),
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )


def check_wall_rerun(
    result: dict[str, Any], again: dict[str, Any], domain: str, displacement: str
) -> None:
    """Compare the wall of a run with that of the run repeated from its file.

    Late in systole the flow amplifies rounding differences, so equal runs differ
    locally by up to about 2 % of the largest displacement there. The wall motion is
    therefore compared by its norm, and most strictly before the ejection, where equal
    runs agree best.

    Args:
        result: The first run.
        again: The run that was started from the file of the first.
        domain: Entry of the results that holds the meshes.
        displacement: Entry of the frames that holds the motion of the lumen.
    """
    first, second = result[domain], again[domain]
    for name in ("wall_tetrahedra", "wall_clamped", "wall_tether_faces"):
        np.testing.assert_array_equal(second[name], first[name])
    np.testing.assert_allclose(
        second["wall_points_mm"], first["wall_points_mm"], rtol=0, atol=2e-5
    )
    for name in (
        "meshed_wall_thickness_mm",
        "meshed_young_modulus_pa",
        "reference_pressure_mmhg",
    ):
        assert again["run"][name] == pytest.approx(result["run"][name], rel=1e-9)
    assert again["summary"]["wall_compliance_m3_pa"] == pytest.approx(
        result["summary"]["wall_compliance_m3_pa"], rel=1e-3
    )
    moved = np.asarray(result["frames"][displacement])
    repeated = np.asarray(again["frames"][displacement])
    assert repeated.shape == moved.shape
    change = repeated - moved
    inflow = result["frames"]["inlet_flow_m3_s"]
    ejection = int(np.argmax(inflow > 0.01 * inflow.max()))
    assert ejection > 0
    assert np.linalg.norm(change[:ejection]) <= WALL_RERUN_DIASTOLE * np.linalg.norm(
        moved[:ejection]
    )
    assert np.linalg.norm(change) <= WALL_RERUN_BEAT * np.linalg.norm(moved)


@pytest.fixture(scope="module")
def fsi_result() -> dict[str, Any]:
    """The arch with the default wall."""
    require_cudss()
    return run_fsi(AortaFlowParameters())


@NETGEN
@pytest.mark.requires_gpu
def test_coupling_converges_and_conserves_volume(fsi_result: dict[str, Any]) -> None:
    """Every step converges; inflow - outflow - dV/dt is small in the last beat.

    The blood mesh moves once per step, to the predicted interface, so the
    balance closes to first order in the time step: in a development run on
    this arch the largest last-beat imbalance was 1.28%, 0.63% and 0.27% of
    peak inflow at 10, 5 and 2.5 ms steps.  These 10 ms steps keep the test
    short.
    """
    summary = fsi_result["summary"]
    assert summary["unconverged_coupling_steps"] == 0
    assert np.all(fsi_result["series"]["converged"])
    assert summary["max_wall_residual"] <= 1e-6
    inflow = fsi_result["series"]["inlet_flow_m3_s"]
    np.testing.assert_allclose(
        fsi_result["series"]["root_flow_m3_s"], inflow, rtol=0, atol=1e-3 * inflow.max()
    )
    assert summary["max_net_port_flow_relative"] < 2e-2
    # The lumen does change volume, and the wall flux accounts for it.
    assert np.ptp(fsi_result["series"]["volume_m3"]) > 0
    outflow = sum(fsi_result["series"]["outlet_flow_m3_s"].values())
    stored = np.sum((inflow - outflow)[1:]) * DT_S
    change = (
        fsi_result["series"]["volume_m3"][-1] - fsi_result["series"]["volume_m3"][0]
    )
    assert abs(stored - change) < 1e-2 * np.sum(inflow) * DT_S


@NETGEN
@pytest.mark.requires_gpu
def test_meshes_conform_and_wall_is_meshed_thick(fsi_result: dict[str, Any]) -> None:
    """Lumen wall points are wall points; the thin wall is meshed 3 mm thick."""
    mesh = fsi_result["mesh"]
    lumen = mesh["points_mm"]
    wall_faces = mesh["boundary_faces"][mesh["boundary_regions"] == 0]
    on_wall = lumen[np.unique(wall_faces)]
    wall_points = {tuple(point) for point in mesh["wall_points_mm"]}
    assert all(tuple(point) in wall_points for point in on_wall)
    # Only port triangles fail to conform.
    assert mesh["nonconforming_faces"] < 0.05 * len(mesh["boundary_faces"])
    run = fsi_result["run"]
    assert run["meshed_wall_thickness_mm"] == pytest.approx(MESHED_WALL_MM)
    flow_parameters = AortaFlowParameters()
    assert run["meshed_young_modulus_pa"] == pytest.approx(
        flow_parameters.young_modulus_pa
        * flow_parameters.wall_thickness_mm
        / MESHED_WALL_MM
    )
    # The displacement is the wall's on the interface and zero on the caps,
    # their rims included.
    caps = np.unique(mesh["boundary_faces"][mesh["boundary_regions"] != 0])
    np.testing.assert_array_equal(fsi_result["frames"]["displacement_m"][:, caps], 0)


@NETGEN
@pytest.mark.requires_gpu
def test_summary_reports_compliance_and_wall(fsi_result: dict[str, Any]) -> None:
    """The summary has the 3D keys plus the wall's; the compliances add up."""
    summary = fsi_result["summary"]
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
    rigid_keys = {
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
        "peak_speed_m_s",
        "peak_speed_away_from_outlets_m_s",
        "speed_99_9_percentile_m_s",
        "root_peak_reynolds",
        "max_net_port_flow_relative",
        "max_linear_residual",
        "mean_gmres_iterations",
        "unconverged_steps",
    }
    assert set(summary) == rigid_keys | wall_keys
    assert summary["stroke_volume_ml"] == pytest.approx(STROKE_ML, rel=1e-3)
    assert 0 < summary["wall_compliance_m3_pa"] < summary["total_compliance_m3_pa"]
    assert summary["outlet_total_compliance_m3_pa"] == pytest.approx(
        summary["total_compliance_m3_pa"] - summary["wall_compliance_m3_pa"]
    )
    assert summary["peak_outward_wall_displacement_mm"] > 0
    assert summary["volume_strain_percent"] > summary["diameter_strain_percent"] > 0
    assert summary["bramwell_hill_wave_speed_m_s"] > 0
    # The lumen's dynamic dV/dP is close to the static wall solve's.
    assert summary["lumen_compliance_m3_pa"] == pytest.approx(
        summary["wall_compliance_m3_pa"], rel=0.3
    )
    assert summary["unconverged_steps"] == 0
    frame_times = fsi_result["frames"]["times_s"]
    assert len(frame_times) == round(1.0 / FRAME_INTERVAL_S)


@NETGEN
@pytest.mark.requires_gpu
def test_wall_compliance_is_the_static_volume_change(
    fsi_result: dict[str, Any],
) -> None:
    """The wall compliance gives a volume change like the simulated one.

    The pulse pressure times the static compliance and the lumen's simulated
    volume range agree within a third.
    """
    summary = fsi_result["summary"]
    mesh = fsi_result["mesh"]
    volume = ProcessVolumetricMesh.enclosed_volume(
        mesh["points_mm"] * 1e-3, mesh["boundary_faces"]
    )
    assert summary["lumen_volume_ml"] == pytest.approx(volume * 1e6, rel=0.05)
    pulse_pa = summary["root_pulse_pressure_mmhg"] * ProcessFlowBoundaries.MMHG_PA
    predicted = summary["wall_compliance_m3_pa"] * pulse_pa
    simulated = summary["volume_strain_percent"] / 100 * volume
    assert simulated == pytest.approx(predicted, rel=1 / 3)


@NETGEN
@pytest.mark.requires_gpu
def test_stiff_wall_matches_rigid_flow() -> None:
    """A very stiff wall gives the root pressure of rigid flow.

    On the same lumen mesh the rigid solver, fed the same inflow and
    outlets, gives the same root pressure during the slow flow of the first
    0.4 s, within the solvers' sensitivity to their linear-solve tolerance
    (rtol 1e-4); every coupled step takes a single iteration.  In the fast
    systolic flow after that the two differ more: in development runs on
    this arch the rigid solver alone changed by up to 0.6% between GMRES
    tolerances 1e-6 and 1e-9, and the stiff wall differed from it by up to
    0.5% in float32 and 0.2% in float64, so the 1% bound over the whole run
    reflects the rigid solver's own sensitivity to that tolerance.  The
    rigid 3D workflow's own, coarser mesh adds its mesh dependence to the
    pressure drop along the arch, so its root pressure is compared more
    loosely.
    """
    require_cudss()
    flow_parameters = AortaFlowParameters(young_modulus_pa=1e12)
    stiff = run_fsi(flow_parameters)
    summary = stiff["summary"]
    assert summary["peak_wall_displacement_mm"] < 1e-6
    assert summary["wall_compliance_m3_pa"] < 1e-6 * summary["total_compliance_m3_pa"]

    mesh = stiff["mesh"]
    ports = stiff["geometry"]["ports"]
    windkessels = AortaProcessFlow().windkessels(
        stiff["flow_parameters"], ["distal", "bct"]
    )
    faces, regions = mesh["boundary_faces"], mesh["boundary_regions"]
    solver = WarpFlowNS(
        mesh["points_mm"] * 1e-3,
        mesh["tetrahedra"],
        faces,
        regions,
        inlet_region=ports["root"]["label_id"],
        outlets={ports[n]["label_id"]: w for n, w in windkessels.items()},
        dt=DT_S,
        density=flow_parameters.density_kg_m3,
        viscosity=flow_parameters.viscosity_pa_s,
        backflow=AortaWorkflowSimulateFlowFSINS.BACKFLOW_BETA,
        blunt_fraction=AortaWorkflowSimulateFlowFSINS.INLET_BLUNT_FRACTION,
    )
    root = regions == ports["root"]["label_id"]
    weights = np.zeros(len(solver.points))
    np.add.at(
        weights,
        faces[root],
        np.linalg.norm(solver.area_vectors[root], axis=1)[:, None] / 3,
    )
    weights /= weights.sum()
    try:
        same_mesh = []
        for flow in stiff["series"]["inlet_flow_m3_s"]:
            solver.step(float(flow))
            same_mesh.append(weights @ solver.pressure())
    finally:
        solver.close()
    rigid_pa = np.asarray(same_mesh)
    early = stiff["series"]["times_s"] <= 0.4
    np.testing.assert_allclose(
        stiff["series"]["root_pressure_pa"][early], rigid_pa[early], rtol=1e-4
    )
    np.testing.assert_allclose(
        stiff["series"]["root_pressure_pa"],
        rigid_pa,
        rtol=0,
        atol=1e-2 * np.mean(rigid_pa),
    )

    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    workflow = AortaWorkflowSimulateFlow3DNS(flow_parameters)
    workflow.set_aorta_label_ids((AORTA,))
    workflow.set_branch_label_ids({"BCT": BRANCH})
    workflow.set_beats(2)
    workflow.set_dt_s(DT_S)
    workflow.set_frame_interval_s(FRAME_INTERVAL_S)
    rigid = workflow.process(
        arch_labelmap(),
        inflow_m3_s=inflow,
        inflow_interval_s=interval_s,
    )
    for key in ("root_mean_mmhg", "root_diastolic_mmhg", "root_systolic_mmhg"):
        assert summary[key] == pytest.approx(rigid["summary"][key], rel=1e-2)
    np.testing.assert_allclose(
        stiff["series"]["root_pressure_pa"],
        rigid["series"]["root_pressure_pa"],
        rtol=0,
        atol=3e-2 * np.mean(rigid["series"]["root_pressure_pa"]),
    )


@NETGEN
@pytest.mark.requires_gpu
def test_saved_files_hold_the_result(
    fsi_result: dict[str, Any], tmp_path: Path
) -> None:
    """The series, run record, summary and flow are saved; the view matches."""
    check_saved_files(AortaVisualizeFlowNS(), fsi_result, tmp_path)
    # The last blood solve's GMRES iterations, and their sum over the step.
    series = fsi_result["series"]
    assert np.all(series["total_gmres_iterations"] >= series["gmres_iterations"])
    check_picture(
        tmp_path,
        "aorta_workflow_simulate_flow_fsi_ns",
        "view_displacement.png",
        "displacement_m",
    )


@NETGEN
@pytest.mark.requires_gpu
def test_a_run_is_repeated_from_its_file(
    fsi_result: dict[str, Any], tmp_path: Path
) -> None:
    """The USD file alone gives the flow, the pressure and the wall motion again."""
    path = tmp_path / "aorta_flow.usd"
    again = check_rerun(AortaVisualizeFlowNS(), fsi_result, path)
    assert again["settings"]["collar_mm"] == COLLAR_MM
    check_wall_rerun(fsi_result, again, "mesh", "displacement_m")


@NETGEN
@pytest.mark.requires_gpu
def test_the_file_holds_the_wall_at_rest_and_what_holds_it(
    fsi_result: dict[str, Any], tmp_path: Path
) -> None:
    """The wall of the file is the one that runs, and a file without it says so."""
    # A mesh that is given to the workflow may have points of 32 bits.
    mesh = dict(fsi_result["mesh"])
    for name in ("points_mm", "wall_points_mm"):
        mesh[name] = np.asarray(mesh[name], dtype=np.float32)
    path = tmp_path / "aorta_flow.usd"
    AortaVisualizeFlowNS().save_flow_usd({**fsi_result, "mesh": mesh}, str(path))
    stage = Usd.Stage.Open(str(path))
    run = stage.GetPrimAtPath("/World/aorta_flow")
    wall = UsdGeom.TetMesh(run.GetChild("Wall"))
    assert wall.GetPurposeAttr().Get() == UsdGeom.Tokens.guide
    assert len(UsdGeom.TetMesh.FindInvertedElements(wall, Usd.TimeCode.Default())) == 0
    # The surface faces are those that OpenUSD finds, with the same winding.
    surface = np.asarray(wall.GetSurfaceFaceVertexIndicesAttr().Get())
    found = np.asarray(
        UsdGeom.TetMesh.ComputeSurfaceFaces(wall, Usd.TimeCode.Default())
    )

    def turned(faces: np.ndarray) -> set[tuple[int, ...]]:
        """The faces with their smallest corner first."""
        return {tuple(np.roll(face, -int(np.argmin(face)))) for face in faces}

    assert len(surface) == len(found) and turned(surface) == turned(found)
    for name, kind in (("clamp", "fixed"), ("tether", "spring")):
        condition = run.GetChild("Conditions").GetChild(name)
        values = read_attributes(condition, "PhysioConditionAPI")
        assert values["type"] == kind
        assert values["applies_to"] == f"{wall.GetPath()}/{name}"
    # The lumen moves, and its default points are those that the run started from.
    lumen = UsdGeom.Mesh(run.GetChild("Lumen"))
    rest = {tuple(point) for point in wall.GetPointsAttr().Get()}
    on_wall = np.unique(
        np.asarray(lumen.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)[
            read_regions(lumen)["wall"]
        ]
    )
    points = lumen.GetPointsAttr()
    assert {tuple(points.Get()[int(i)]) for i in on_wall} <= rest
    assert not {tuple(points.Get(0)[int(i)]) for i in on_wall} <= rest

    # What the file says of the wall is what runs.
    solid = stage.GetPrimAtPath("/World/aorta").GetAttribute(
        attribute_name("PhysioMaterialAPI", "young_modulus_pa", "solid")
    )
    solid.Set(2.0 * solid.Get())
    stage.Save()
    workflow, inputs = AortaProcessFlowUSD().load_run(str(path))
    assert isinstance(workflow, AortaWorkflowSimulateFlowFSINS)
    assert workflow.flow_parameters.young_modulus_pa == solid.Get()
    assert inputs["geometry"]["wall_thickness_mm"] == pytest.approx(MESHED_WALL_MM)

    stage.RemovePrim(wall.GetPath())
    stage.Save()
    with pytest.raises(ValueError, match="lacks the mesh of the wall of its run"):
        AortaProcessFlowUSD().load_run(str(path))
    run.RemoveProperty(attribute_name("PhysioSimulationAPI", "anatomy"))
    stage.Save()
    with pytest.raises(ValueError, match="lacks the anatomy, .*material of the wall"):
        AortaProcessFlowUSD().load_run(str(path))


@NETGEN
@pytest.mark.requires_gpu
def test_too_compliant_wall_is_an_error() -> None:
    """No outlets restore the input pressures behind a too-soft wall.

    With a thousandth of the synthetic stroke volume the wall alone damps
    the root pulse pressure far below the input's.
    """
    require_cudss()
    geometry = AortaProcessGeometry().prepare(
        arch_labelmap(),
        aorta_label_ids=(AORTA,),
        branch_label_ids={"BCT": BRANCH},
        spacing_mm=SPACING_MM,
        wall_thickness_mm=MESHED_WALL_MM,
    )
    flow_parameters = AortaFlowParameters()
    inflow, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    with pytest.raises(ValueError, match="No outlet resistance"):
        workflow = AortaWorkflowSimulateFlowFSINS(flow_parameters)
        workflow.set_dt_s(DT_S)
        workflow.process(
            geometry=geometry,
            inflow_m3_s=1e-3 * inflow,
            inflow_interval_s=interval_s,
        )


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
        AortaWorkflowSimulateFlowFSINS().process(
            geometry={"ports": ports, "wall_thickness_mm": 3.0},
            mesh=mesh,
            inflow_m3_s=np.array([0.0, 1e-4, 1e-4, 0.0]),
            inflow_interval_s=0.25,
        )


def test_process_requires_one_geometry_source() -> None:
    """Both or neither geometry source, one beat or a long frame interval fails."""
    workflow = AortaWorkflowSimulateFlowFSINS()
    inflow = np.ones(4)
    with pytest.raises(ValueError, match="exactly one"):
        workflow.process(inflow_m3_s=inflow, inflow_interval_s=0.25)
    with pytest.raises(ValueError, match="exactly one"):
        workflow.process(
            arch_labelmap(),
            geometry={},
            inflow_m3_s=inflow,
            inflow_interval_s=0.25,
        )
    with pytest.raises(ValueError, match="beats"):
        workflow.set_beats(1)
    with pytest.raises(ValueError, match="frame_interval_s"):
        workflow.set_frame_interval_s(1.5)
        workflow.process(
            arch_labelmap(),
            inflow_m3_s=inflow,
            inflow_interval_s=0.25,
        )
    # Settings persist on the workflow; restore the default for what follows.
    workflow.set_frame_interval_s(0.03)
