"""Tests of the set-up of a flow simulation in its USD file.

The reruns of the 3D workflows from their files are tested with those workflows.
Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom

pytest.importorskip("skimage")

from monai_physio.aorta import (
    AortaFlowParameters,
    AortaProcessFlow,
    AortaProcessFlowUSD,
    AortaProcessGeometry,
    AortaVisualizeFlowNS,
    AortaWorkflowSimulateFlow1DNS,
)
from monai_physio.usd_schema import attribute_name, read_attributes, read_regions
from monai_physio.view.process_usd_source import ProcessUSDSource
from monai_physio.view.visualize_usd import VisualizeUSD

from .test_aorta_process_flow import lv_volume_curve
from .test_aorta_process_geometry import AORTA, BRANCH, arch_labelmap

pytestmark = pytest.mark.requires_gpu


@pytest.fixture(scope="module")
def geometry() -> dict[str, Any]:
    """The synthetic arch with one branch."""
    return AortaProcessGeometry().prepare(arch_labelmap(), (AORTA,), {"BCT": BRANCH})


def simulate(
    geometry: dict[str, Any], systolic_pressure_mmhg: float = 121.0
) -> dict[str, Any]:
    """Run the 1D workflow with settings and inputs that are not its defaults."""
    parameters = AortaFlowParameters(
        systolic_pressure_mmhg=systolic_pressure_mmhg,
        inflow_smoothing_s=0.02,
        viscosity_pa_s=0.0035,
    )
    inflow, interval_s = AortaProcessFlow.lv_inflow(lv_volume_curve(), 60.0)
    workflow = AortaWorkflowSimulateFlow1DNS(parameters)
    workflow.set_beats(2)
    workflow.set_dt_s(0.004)
    return workflow.process(
        geometry=geometry, inflow_m3_s=inflow, inflow_interval_s=interval_s
    )


def check_rerun(usd_file: Path, result: dict[str, Any]) -> None:
    """The file alone gives the series and the summary of *result* again."""
    workflow, inputs = AortaProcessFlowUSD().load_run(str(usd_file))
    again = workflow.process(**inputs)
    assert again["settings"] == result["settings"] == {"beats": 2, "dt_s": 0.004}
    for name in ("pressure_pa", "velocity_m_s", "flow_m3_s"):
        np.testing.assert_allclose(
            again["series"][name], result["series"][name], rtol=1e-12, atol=1e-18
        )
    first, second = result["summary"], again["summary"]
    assert set(first) == set(second)
    for name, value in first.items():
        assert second[name] == pytest.approx(value, rel=1e-9, abs=1e-9), name


def test_a_run_is_repeated_from_its_file(
    geometry: dict[str, Any], tmp_path: Path
) -> None:
    result = simulate(geometry)
    path = tmp_path / "aorta_flow.usd"
    AortaVisualizeFlowNS().save_flow_usd_1d(result, str(path))
    check_rerun(path, result)
    # The file says where each condition acts.
    stage = Usd.Stage.Open(str(path))
    conditions = stage.GetPrimAtPath("/World/aorta_flow/Conditions").GetChildren()
    found = {
        prim.GetName(): read_attributes(prim, "PhysioConditionAPI")
        for prim in conditions
    }
    assert {name: values["type"] for name, values in found.items()} == {
        "root": "flow",
        "distal": "rcr",
        "bct": "rcr",
        "wall": "no_slip",
    }
    surface = UsdGeom.Mesh(stage.GetPrimAtPath("/World/aorta/Surface"))
    regions = read_regions(surface)
    assert list(regions) == ["wall", "root", "distal", "bct"]
    for name, values in found.items():
        assert values["applies_to"] == f"/World/aorta/Surface/{name}"
    region = geometry["surface"].cell_data["Region"]
    label = geometry["ports"]["bct"]["label_id"]
    np.testing.assert_array_equal(regions["bct"], np.flatnonzero(region == label))


def test_an_outlet_that_is_changed_in_the_file_is_the_one_that_runs(
    geometry: dict[str, Any], tmp_path: Path
) -> None:
    """The conditions of the file, not values derived from them, are simulated."""
    result = simulate(geometry)
    path = tmp_path / "aorta_flow.usd"
    AortaVisualizeFlowNS().save_flow_usd_1d(result, str(path))
    stage = Usd.Stage.Open(str(path))
    distal = stage.GetPrimAtPath("/World/aorta_flow/Conditions/distal")
    name = attribute_name("PhysioConditionAPI", "initial_pressure_pa")
    raised = distal.GetAttribute(name).Get() + 1000.0
    distal.GetAttribute(name).Set(raised)
    stage.Save()
    workflow, inputs = AortaProcessFlowUSD().load_run(str(path))
    models = workflow.flow_tools.windkessels(
        workflow.flow_parameters, ["distal", "bct"]
    )
    assert models["distal"].pressure == raised
    assert models["bct"].pressure == raised - 1000.0
    again = workflow.process(**inputs)
    first = result["series"]["root_pressure_pa"]
    assert again["series"]["root_pressure_pa"][0] > first[0] + 900.0
    # The file of the second run says what it ran with, for each outlet.
    second = tmp_path / "again.usd"
    AortaVisualizeFlowNS().save_flow_usd_1d(again, str(second))
    written = Usd.Stage.Open(str(second))
    for outlet, pressure in (("distal", raised), ("bct", raised - 1000.0)):
        prim = written.GetPrimAtPath(f"/World/aorta_flow/Conditions/{outlet}")
        assert prim.GetAttribute(name).Get() == pressure


def test_a_run_has_what_differs_from_a_case_of_the_same_shape(
    geometry: dict[str, Any], tmp_path: Path
) -> None:
    """Lumen areas and regions are compared too, not the points alone."""
    case = tmp_path / "case.usd"
    AortaProcessFlowUSD().save_case(geometry, AortaFlowParameters(), str(case))
    centerline, surface = geometry["centerline"].copy(), geometry["surface"].copy()
    centerline.point_data["area_mm2"] = 1.1 * centerline.point_data["area_mm2"]
    region = np.array(surface.cell_data["Region"])
    port = np.flatnonzero(region == geometry["ports"]["bct"]["label_id"])
    region[port[0]] = 0
    surface.cell_data["Region"] = region
    changed = {**geometry, "centerline": centerline, "surface": surface}
    path = tmp_path / "run.usd"
    result = simulate(changed)
    AortaVisualizeFlowNS().save_flow_usd_1d(result, str(path), case_usd_file=str(case))
    check_rerun(path, result)
    stage = Usd.Stage.Open(str(path))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/aorta/Surface"))
    np.testing.assert_array_equal(read_regions(mesh)["bct"], port[1:])


def test_runs_share_a_case(geometry: dict[str, Any], tmp_path: Path) -> None:
    """Runs refer to one file for the aorta, and hold only what differs."""
    tools, visualize = AortaProcessFlowUSD(), AortaVisualizeFlowNS()
    case = tmp_path / "case" / "case.usd"
    case.parent.mkdir()
    first = simulate(geometry)
    tools.save_case(geometry, first["flow_parameters"], str(case))
    # The second run prepares the aorta on another grid, without the branch.
    other = AortaProcessGeometry().prepare(arch_labelmap(), (AORTA,), spacing_mm=1.25)
    results = {"a": first, "b": simulate(other, systolic_pressure_mmhg=130.0)}
    for name, result in results.items():
        run = tmp_path / name / "aorta_flow.usd"
        run.parent.mkdir()
        visualize.save_flow_usd_1d(result, str(run), case_usd_file=str(case))
        check_rerun(run, result)

    def has_surface(name: str) -> bool:
        """Whether the run file itself, without its case, holds a surface."""
        layer = Sdf.Layer.FindOrOpen(str(tmp_path / name / "aorta_flow.usd"))
        path = Sdf.Path("/World/aorta/Surface.points")
        return layer.GetAttributeAtPath(path) is not None

    assert has_surface("b") and not has_surface("a")
    stage = Usd.Stage.Open(str(tmp_path / "b" / "aorta_flow.usd"))
    surface = UsdGeom.Mesh(stage.GetPrimAtPath("/World/aorta/Surface"))
    assert list(read_regions(surface)) == ["wall", "root", "distal"]
    assert len(surface.GetPointsAttr().Get()) == other["surface"].n_points
    # Both files can move together, and the viewer opens them.
    moved = tmp_path / "moved"
    moved.mkdir()
    for name in ("a", "case"):
        shutil.copytree(tmp_path / name, moved / name)
    shutil.rmtree(tmp_path / "case")
    check_rerun(moved / "a" / "aorta_flow.usd", first)
    source = ProcessUSDSource(moved / "a" / "aorta_flow.usd")
    (layer,) = source.layers()
    assert isinstance(layer, VisualizeUSD)
    assert {name.rsplit("/", 1)[-1] for name in layer.surfaces()} == {
        "Centerline",
        "Mesh",
    }
    source.close()
    with pytest.raises(FileNotFoundError, match="No case file"):
        visualize.save_flow_usd_1d(
            first, str(tmp_path / "c.usd"), case_usd_file=str(case)
        )


def test_a_file_that_cannot_run_says_why(
    geometry: dict[str, Any], tmp_path: Path
) -> None:
    tools, visualize = AortaProcessFlowUSD(), AortaVisualizeFlowNS()
    path = str(tmp_path / "case.usd")
    tools.save_case(geometry, AortaFlowParameters(), path)
    with pytest.raises(ValueError, match="no simulation"):
        tools.load_run(path)
    result = simulate(geometry)
    path = str(tmp_path / "wall.usd")
    visualize.save_flow_usd_1d({**result, "workflow": "Other"}, path)
    with pytest.raises(ValueError, match="run of Other, which cannot"):
        tools.load_run(path)
    path = str(tmp_path / "bare.usd")
    visualize.save_flow_usd_1d({**result, "inflow": {}}, path)
    with pytest.raises(ValueError, match="lacks the inflow of its run"):
        tools.load_run(path)


@pytest.mark.parametrize(
    ("removed", "missing"),
    [
        (
            "/World/aorta",
            "the anatomy, the blood, the surface of the aorta, the centerline",
        ),
        (
            "/World/aorta_flow.physio:simulation:anatomy",
            "the anatomy, the blood, the surface of the aorta, the centerline",
        ),
        ("/World/aorta/Centerline", "the centerline"),
        ("/World/aorta/Surface/distal", "the surface of the aorta"),
        ("/World/aorta_flow/Conditions", "the inflow, the outlets"),
        ("/World/aorta_flow/Conditions/root", "the inflow"),
        ("/World/aorta_flow/Conditions/bct", "the outlets"),
        ("/World/aorta_flow.physio:simulation:dt_s", "the settings"),
        ("/World/aorta_flow.physio:simulation:heart_rate_bpm", "the settings"),
    ],
)
def test_a_file_that_lost_a_part_says_which(
    removed: str, missing: str, geometry: dict[str, Any], tmp_path: Path
) -> None:
    path = str(tmp_path / "aorta_flow.usd")
    AortaVisualizeFlowNS().save_flow_usd_1d(simulate(geometry), path)
    stage = Usd.Stage.Open(path)
    target = Sdf.Path(removed)
    if target.IsPropertyPath():
        assert stage.GetPrimAtPath(target.GetPrimPath()).RemoveProperty(target.name)
    else:
        assert stage.RemovePrim(target)
    stage.Save()
    with pytest.raises(ValueError, match=f"lacks {missing} of its run"):
        AortaProcessFlowUSD().load_run(path)


def test_ports_that_a_file_cannot_tell_apart_are_refused(
    geometry: dict[str, Any], tmp_path: Path
) -> None:
    """Else a port would take the place of the wall, or of another port."""
    ports = dict(geometry["ports"])
    ports["wall"] = ports.pop("bct")
    with pytest.raises(ValueError, match="must differ"):
        AortaProcessFlowUSD().save_case(
            {**geometry, "ports": ports},
            AortaFlowParameters(),
            str(tmp_path / "case.usd"),
        )
