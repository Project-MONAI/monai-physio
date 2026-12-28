"""Tests for the plots, series and USD files of synthetic flow results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv
from pxr import Usd, UsdGeom

from monai_physio.aorta import (
    AortaFlowParameters,
    AortaVisualizeFlow,
    AortaVisualizeFlowLB,
    AortaVisualizeFlowNS,
)
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries
from monai_physio.process_tests import ProcessTests
from monai_physio.usd_schema import (
    attribute_name,
    read_attributes,
    read_labels,
    read_regions,
)
from monai_physio.view import VisualizeFlowUSD
from monai_physio.view.visualize_usd import VisualizeUSD

# Agg renders with matplotlib's own fonts; the tolerance covers antialiasing
# differences between platforms, far below a missing curve or panel.
PX_TOL = 10.0
MAX_PX = 2000


def to_usd(vectors: Any) -> Any:
    """Turn vectors from LPS to the Y-up axes of the USD files."""
    return np.c_[vectors[:, 0], vectors[:, 2], -vectors[:, 1]]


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


def check_description(stage: Usd.Stage, result: dict[str, Any], solver: str) -> None:
    """The file says what its blood, cycle, inflow and first view are."""
    inflow = result["frames"]["inlet_flow_m3_s"]
    parameters = result["flow_parameters"]
    world = stage.GetPrimAtPath("/World")
    scene = read_attributes(world, "PhysioSceneAPI")
    assert scene["cycle"] == "cardiac" and scene["cycle_period_s"] == 1.0
    assert scene["phase_at_zero_percent"] == pytest.approx(25.0)
    view = read_attributes(world, "PhysioViewAPI")
    assert view["camera"] == "/World/Camera"
    peak_s = np.argmax(inflow) / stage.GetTimeCodesPerSecond()
    assert view["start_time_s"] == pytest.approx(peak_s)
    run = stage.GetPrimAtPath("/World/aorta_flow")
    simulation = read_attributes(run, "PhysioSimulationAPI")
    assert simulation["solver"] == solver
    assert simulation["start_time_s"] == result["frames"]["times_s"][0]
    assert simulation["anatomy"] == "/World/aorta"
    root = stage.GetPrimAtPath("/World/aorta_flow/Conditions/root")
    flow = root.GetAttribute(attribute_name("PhysioConditionAPI", "flow_m3_s"))
    np.testing.assert_allclose(
        [flow.Get(frame) for frame in range(len(inflow))], inflow
    )
    mesh = stage.GetPrimAtPath("/World/aorta_flow/Mesh")
    # Viewers other than monai-physio-view leave the tetrahedra out.
    assert UsdGeom.Imageable(mesh).GetPurposeAttr().Get() == UsdGeom.Tokens.guide
    aorta = stage.GetPrimAtPath("/World/aorta")
    assert read_labels(aorta, "class") == ["aorta"]
    assert read_labels(aorta, "snomed_ct") == ["15825003"]
    blood = read_attributes(aorta, "PhysioMaterialAPI", instance="fluid")
    assert blood["model"] == "newtonian"
    assert blood["density_kg_m3"] == parameters.density_kg_m3
    assert blood["viscosity_pa_s"] == parameters.viscosity_pa_s
    pressure = read_attributes(mesh, "PhysioFieldAPI", instance="pressure_pa")
    assert (pressure["quantity"], pressure["unit"]) == ("pressure", "Pa")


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


def test_saved_series_load_back(tmp_path: Path) -> None:
    """load_series returns the series save_series wrote, outlets nested."""
    result = synthetic_result(wall=True)
    visualize = AortaVisualizeFlow()
    series = visualize.load_series(
        visualize.save_series(result, str(tmp_path))["steps"]
    )
    assert set(series) == set(result["series"])
    for key, values in result["series"].items():
        if isinstance(values, dict):
            assert set(series[key]) == set(values)
            for name, array in values.items():
                np.testing.assert_array_equal(series[key][name], array)
        else:
            np.testing.assert_array_equal(series[key], values)


def test_overlay_plot_matches_the_baseline(tmp_path: Path) -> None:
    """The last beat of two results, one line style each."""
    rigid = synthetic_result(wall=False)["series"]
    shifted = {
        **rigid,
        "root_pressure_pa": 1.05 * rigid["root_pressure_pa"],
        "outlet_flow_m3_s": {
            name: np.roll(flow, 2) for name, flow in rigid["outlet_flow_m3_s"].items()
        },
    }
    name = "overlay.png"
    AortaVisualizeFlow().save_overlay_plot(
        {"NS": rigid, "LB": shifted}, 1.0, str(tmp_path / name)
    )
    checks = ProcessTests(class_name="aorta_visualize_flow", results_dir=tmp_path)
    assert checks.compare_result_to_baseline_image(
        name,
        per_pixel_absolute_error_tol=PX_TOL,
        max_number_of_pixels_above_tol=MAX_PX,
        total_absolute_error_tol=float("inf"),
    )


def test_overlay_plot_rejects_more_results_than_line_styles(tmp_path: Path) -> None:
    """Four line styles tell at most four results apart."""
    series = synthetic_result(wall=False)["series"]
    results = {f"run {index}": series for index in range(5)}
    with pytest.raises(ValueError, match="At most 4 results"):
        AortaVisualizeFlow().save_overlay_plot(
            results, 1.0, str(tmp_path / "overlay.png")
        )


@pytest.mark.parametrize("wall", [False, True], ids=["rigid", "wall"])
def test_save_flow_usd_round_trips_points_velocity_and_pressure(
    wall: bool, tmp_path: Path
) -> None:
    """The USD file holds the vertex fields of every frame in the USD frame."""
    rng = np.random.default_rng(1)
    points_mm = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
    )
    points_mm = np.r_[points_mm, [[10.0, 10.0, 10.0]]]
    tetrahedra = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    frames: dict[str, Any] = {
        "times_s": np.array([2.0, 2.25, 2.5]),
        "inlet_flow_m3_s": np.array([1e-5, 1e-4, 3e-5]),
        # Five vertices, then nine edge nodes that the file does not store.
        "velocity_m_s": rng.random((3, 14, 3)),
        "pressure_pa": rng.random((3, 5)) * 1e4,
    }
    if wall:
        frames["displacement_m"] = rng.random((3, 5, 3)) * 1e-3
    # The outer faces of the two tetrahedra, one of them a port.
    boundary_faces = np.array(
        [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 4], [2, 3, 4], [3, 1, 4]]
    )
    regions = np.array([10, 0, 0, 0, 0, 0])
    result = {
        "mesh": {
            "points_mm": points_mm,
            "tetrahedra": tetrahedra,
            "boundary_faces": boundary_faces,
            "boundary_regions": regions,
        },
        "frames": frames,
        "flow_parameters": AortaFlowParameters(heart_rate_bpm=60.0),
        "beat_start_s": 0.25,
    }
    path = tmp_path / "aorta_flow.usd"
    assert AortaVisualizeFlowNS().save_flow_usd(result, str(path)) == str(path)

    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    assert stage.GetTimeCodesPerSecond() == pytest.approx(4.0)
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0.0, 2.0)
    mesh = UsdGeom.TetMesh(stage.GetPrimAtPath("/World/aorta_flow/Mesh"))
    np.testing.assert_array_equal(mesh.GetTetVertexIndicesAttr().Get(), tetrahedra)
    check_description(stage, result, "navier_stokes")
    lumen = UsdGeom.Mesh(stage.GetPrimAtPath("/World/aorta_flow/Lumen"))
    surface = UsdGeom.PrimvarsAPI(lumen)
    np.testing.assert_array_equal(
        np.reshape(lumen.GetFaceVertexIndicesAttr().Get(), (-1, 3)), boundary_faces
    )
    # The result does not say what the port is, so its region has a number.
    region = read_regions(lumen)
    assert list(region) == ["wall", "region_10"]
    assert region["wall"].tolist() == [1, 2, 3, 4, 5]
    assert region["region_10"].tolist() == [0]
    assert surface.HasPrimvar("physio:displacement_m") == wall
    primvars = UsdGeom.PrimvarsAPI(mesh)
    velocity = primvars.GetPrimvar("physio:velocity_m_s")
    pressure = primvars.GetPrimvar("physio:pressure_pa")
    assert velocity.GetInterpolation() == UsdGeom.Tokens.vertex
    assert pressure.GetInterpolation() == UsdGeom.Tokens.vertex

    for frame in range(3):
        moved_mm = points_mm + (1e3 * frames["displacement_m"][frame] if wall else 0.0)
        np.testing.assert_allclose(
            mesh.GetPointsAttr().Get(frame), to_usd(moved_mm) * 1e-3, atol=1e-7
        )
        np.testing.assert_allclose(
            velocity.Get(frame), to_usd(frames["velocity_m_s"][frame][:5]), rtol=1e-6
        )
        np.testing.assert_allclose(
            pressure.Get(frame), frames["pressure_pa"][frame], rtol=1e-6
        )
        # Every vertex is on the boundary here.
        np.testing.assert_allclose(
            lumen.GetPointsAttr().Get(frame), mesh.GetPointsAttr().Get(frame)
        )
        np.testing.assert_array_equal(
            surface.GetPrimvar("physio:pressure_pa").Get(frame), pressure.Get(frame)
        )
        if wall:
            np.testing.assert_allclose(
                surface.GetPrimvar("physio:displacement_m").Get(frame),
                to_usd(frames["displacement_m"][frame]),
                rtol=1e-6,
            )
    visualize = VisualizeUSD(path)
    assert visualize.surfaces() == ["/World/aorta_flow/Lumen"]
    assert VisualizeFlowUSD.flow_prims(path) == ["/World/aorta_flow/Mesh"]


@pytest.mark.parametrize("wall", [False, True], ids=["rigid", "wall"])
def test_save_flow_usd_holds_the_lattice_fields_and_the_lumen(
    wall: bool, tmp_path: Path
) -> None:
    """The fluid voxels keep the node values; the lumen surface is what is drawn."""
    rng = np.random.default_rng(2)
    shape = (4, 3, 5)
    nodes = np.argwhere(np.ones(shape, dtype=bool)) + 7
    nodes = np.r_[nodes, [[20, 20, 20]]]  # A node of no voxel.
    origin_m, spacing_m = np.array([0.01, -0.02, 0.03]), 5e-4
    surface = pv.Box((13.5, 15.0, -16.5, -15.5, 33.5, 35.5)).triangulate()
    frames: dict[str, Any] = {
        "times_s": np.array([1.03, 1.06, 1.09]),
        "inlet_flow_m3_s": np.array([1e-5, 1e-4, 3e-5]),
        "velocity_m_s": rng.random((3, len(nodes), 3)),
        "pressure_pa": rng.random((3, len(nodes))) * 1e4,
    }
    voxels = 3 * 2 * 4
    if wall:
        # The corner node of the block is dry in the second frame.
        fluid = np.ones((3, len(nodes)), dtype=bool)
        fluid[1, 0] = False
        frames["fluid_nodes"] = fluid
        frames["pressure_pa"][1, 0] = np.nan
        frames["wall_displacement_m"] = rng.random((3, surface.n_points, 3)) * 1e-4
        voxels -= 1
    result = {
        "lattice": {
            "origin_m": origin_m,
            "spacing_m": spacing_m,
            "nodes": nodes,
            "surface_points_mm": np.asarray(surface.points),
            "surface_faces": surface.faces.reshape(-1, 4)[:, 1:],
            "surface_regions": np.zeros(surface.n_cells, dtype=np.int32),
        },
        "frames": frames,
        "flow_parameters": AortaFlowParameters(heart_rate_bpm=60.0),
        "beat_start_s": 0.22,
    }
    path = tmp_path / "aorta_flow.usd"
    assert AortaVisualizeFlowLB().save_flow_usd(result, str(path)) == str(path)

    stage = Usd.Stage.Open(str(path))
    assert stage.GetTimeCodesPerSecond() == pytest.approx(1 / 0.03)
    check_description(stage, result, "lattice_boltzmann")
    tissue = read_attributes(
        stage.GetPrimAtPath("/World/aorta"), "PhysioMaterialAPI", instance="solid"
    )
    assert ("young_modulus_pa" in tissue) == wall
    tether = stage.GetPrimAtPath("/World/aorta_flow/Conditions/tether")
    assert bool(tether) == wall
    if wall:
        values = read_attributes(tether, "PhysioConditionAPI")
        assert values["type"] == "spring"
        assert values["applies_to"] == "/World/aorta_flow/Lumen/wall"
    mesh = UsdGeom.TetMesh(stage.GetPrimAtPath("/World/aorta_flow/Mesh"))
    points = np.asarray(mesh.GetPointsAttr().Get(0), dtype=np.float64)
    tetrahedra = np.asarray(mesh.GetTetVertexIndicesAttr().Get())
    # The tetrahedra fill the voxels: positive volumes that add up to theirs.
    corners = points[tetrahedra]
    volumes = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    assert volumes.min() > 0
    assert volumes.sum() == pytest.approx(voxels * spacing_m**3, rel=1e-4)
    # Every point is a node, and holds the values of that node.
    node_points = to_usd(origin_m + spacing_m * nodes)
    distance = np.linalg.norm(points[:, None] - node_points[None], axis=2)
    rows = distance.argmin(axis=1)
    assert distance.min(axis=1).max() < 1e-7
    kept = set(range(int(wall), len(nodes) - 1))
    assert set(rows) == kept and len(rows) == len(kept)
    primvars = UsdGeom.PrimvarsAPI(mesh)
    lumen = UsdGeom.Mesh(stage.GetPrimAtPath("/World/aorta_flow/Lumen"))
    lumen_pressure = UsdGeom.PrimvarsAPI(lumen).GetPrimvar("physio:pressure_pa")
    surface_points = np.asarray(surface.points)
    nearest = rows[
        np.linalg.norm(
            to_usd(surface_points * 1e-3)[:, None] - points[None], axis=2
        ).argmin(axis=1)
    ]
    for frame in range(3):
        np.testing.assert_array_equal(
            primvars.GetPrimvar("physio:velocity_m_s").Get(frame),
            to_usd(frames["velocity_m_s"][frame][rows]).astype(np.float32),
        )
        pressure = frames["pressure_pa"][frame].astype(np.float32)
        np.testing.assert_array_equal(
            primvars.GetPrimvar("physio:pressure_pa").Get(frame), pressure[rows]
        )
        moved_m = surface_points * 1e-3
        if wall:
            moved_m = moved_m + frames["wall_displacement_m"][frame]
        np.testing.assert_allclose(
            lumen.GetPointsAttr().Get(frame), to_usd(moved_m), atol=1e-7
        )
        drawn = np.asarray(lumen_pressure.Get(frame))
        # Several nodes can be equally near a point of the surface.
        assert np.isin(drawn, pressure[rows]).all()
        assert np.mean(drawn == pressure[nearest]) > 0.5
    # The viewer draws the lumen, not the staircase, and finds the flow.
    visualize = VisualizeUSD(path)
    assert visualize.surfaces() == ["/World/aorta_flow/Lumen"]
    assert visualize.surfaces("pressure_pa") == ["/World/aorta_flow/Lumen"]
    assert VisualizeFlowUSD.flow_prims(path) == ["/World/aorta_flow/Mesh"]


def test_save_flow_usd_1d_holds_the_last_beat(tmp_path: Path) -> None:
    """The curve has the sections' values and diameters; the lumen the nearest."""
    rng = np.random.default_rng(3)
    points_mm = np.c_[np.linspace(0, 5, 11), np.zeros(11), np.linspace(0, 50, 11)]
    area_m2 = np.pi * np.linspace(0.010, 0.012, 11) ** 2
    times = (np.arange(300) + 0.5) * 0.01
    series = {
        "times_s": times,
        "velocity_m_s": rng.random((300, 11)),
        "pressure_pa": rng.random((300, 11)) * 1e4,
        "flow_m3_s": rng.random((300, 11)) * 1e-4,
        "inlet_flow_m3_s": rng.random(300) * 1e-4,
    }
    # One point of the surface next to each section.
    surface = pv.PolyData(
        points_mm + [0.0, 1.0, 0.0], np.array([3, 0, 1, 2, 3, 8, 9, 10])
    )
    result = {
        "geometry": {"centerline": pv.PolyData(points_mm), "surface": surface},
        "sections": {"area_m2": area_m2},
        "series": series,
        "summary": {"heart_rate_bpm": 60.0},
        "flow_parameters": AortaFlowParameters(heart_rate_bpm=60.0),
    }
    path = tmp_path / "aorta_flow.usd"
    AortaVisualizeFlowNS().save_flow_usd_1d(result, str(path), frame_interval_s=0.05)

    stage = Usd.Stage.Open(str(path))
    rows = np.arange(200, 300, 5)
    assert stage.GetTimeCodesPerSecond() == pytest.approx(20.0)
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0.0, len(rows) - 1)
    curves = UsdGeom.BasisCurves(stage.GetPrimAtPath("/World/aorta_flow/Centerline"))
    np.testing.assert_allclose(
        curves.GetPointsAttr().Get(), to_usd(points_mm) * 1e-3, atol=1e-7
    )
    np.testing.assert_allclose(
        curves.GetWidthsAttr().Get(), 2 * np.linspace(0.010, 0.012, 11), rtol=1e-6
    )
    primvars = UsdGeom.PrimvarsAPI(curves)
    lumen = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/aorta_flow/Mesh"))
    for name, key in (
        ("mean_velocity_m_s", "velocity_m_s"),
        ("pressure_pa", "pressure_pa"),
        ("flow_m3_s", "flow_m3_s"),
    ):
        primvar = primvars.GetPrimvar(f"physio:{name}")
        assert primvar.GetInterpolation() == UsdGeom.Tokens.vertex
        assert primvar.GetAttr().GetNumTimeSamples() == len(rows)
        for frame, row in enumerate(rows):
            expected = series[key][row].astype(np.float32)
            np.testing.assert_array_equal(primvar.Get(frame), expected)
            if name != "flow_m3_s":
                np.testing.assert_array_equal(
                    lumen.GetPrimvar(f"physio:{name}").Get(frame), expected
                )
    visualize = VisualizeUSD(path)
    assert set(visualize.surfaces("mean_velocity_m_s")) == {
        "/World/aorta_flow/Centerline",
        "/World/aorta_flow/Mesh",
    }
    np.testing.assert_allclose(visualize.times, 0.05 * np.arange(len(rows)), atol=1e-9)
