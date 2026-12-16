"""Tests for AortaVisualizeFlow plots of a synthetic flow result."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from monai_physio.aorta import AortaVisualizeFlow, AortaVisualizeFlowNS
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries
from monai_physio.process_tests import ProcessTests
from monai_physio.view import VisualizeFlowFieldsNS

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


def test_int32_mesh_above_46340_vertices_reopens_in_the_viewer(tmp_path: Path) -> None:
    """Edge keys of a large int32 mesh do not overflow when saved and reopened."""
    rng = np.random.default_rng(0)
    vertex_count = 50_000
    points_mm = rng.random((vertex_count, 3)) * 100.0
    tetrahedra = np.array([[49_996, 49_997, 49_998, 49_999]], dtype=np.int32)
    result = synthetic_result(wall=False)
    result["mesh"] = {
        "points_mm": points_mm,
        "tetrahedra": tetrahedra,
        "boundary_faces": tetrahedra[:, :3],
        "boundary_regions": np.zeros(1, dtype=np.int32),
    }
    result["frames"] = {
        "times_s": np.zeros(1),
        "inlet_flow_m3_s": np.zeros(1),
        "velocity_m_s": np.zeros((1, vertex_count + 6, 3)),
        "pressure_pa": np.zeros((1, vertex_count)),
    }
    AortaVisualizeFlowNS().save_results_3d(result, str(tmp_path))
    mesh = np.load(tmp_path / "mesh.npz")
    assert mesh["tetrahedra"].dtype == np.int64
    assert mesh["edges"].dtype == np.int64
    # The viewer also promotes a mesh.npz saved with int32 connectivity.
    np.savez(
        tmp_path / "mesh.npz",
        **{key: mesh[key] for key in mesh.files if key not in ("tetrahedra", "edges")},
        tetrahedra=tetrahedra,
        edges=mesh["edges"].astype(np.int32),
    )
    viewer = VisualizeFlowFieldsNS.__new__(VisualizeFlowFieldsNS)
    grid = viewer._load_grid(tmp_path)
    cell = grid.cells.reshape(-1, 11)[0]
    assert cell[0] == 10
    nodes = np.asarray(grid.points)
    vertices = nodes[cell[1:5]]
    for edge_node, (a, b) in zip(cell[5:], VisualizeFlowFieldsNS.VTK_TET_EDGES):
        np.testing.assert_allclose(nodes[edge_node], vertices[[a, b]].mean(axis=0))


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
        "inlet_flow_m3_s": np.zeros(3),
        # Five vertices, then nine edge nodes that the file does not store.
        "velocity_m_s": rng.random((3, 14, 3)),
        "pressure_pa": rng.random((3, 5)) * 1e4,
    }
    if wall:
        frames["displacement_m"] = rng.random((3, 5, 3)) * 1e-3
    result = {"mesh": {"points_mm": points_mm, "tetrahedra": tetrahedra}}
    result["frames"] = frames
    path = tmp_path / "aorta_flow.usd"
    assert AortaVisualizeFlowNS().save_flow_usd(result, str(path)) == str(path)

    stage = Usd.Stage.Open(str(path))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y
    assert stage.GetTimeCodesPerSecond() == pytest.approx(4.0)
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0.0, 2.0)
    mesh = UsdGeom.TetMesh(stage.GetPrimAtPath("/World/aorta_flow/Mesh"))
    np.testing.assert_array_equal(mesh.GetTetVertexIndicesAttr().Get(), tetrahedra)
    primvars = UsdGeom.PrimvarsAPI(mesh)
    velocity = primvars.GetPrimvar("vtk_point_velocity_m_s")
    pressure = primvars.GetPrimvar("vtk_point_pressure_pa")
    assert velocity.GetInterpolation() == UsdGeom.Tokens.vertex
    assert pressure.GetInterpolation() == UsdGeom.Tokens.vertex

    def to_usd(vectors: Any) -> Any:
        return np.c_[vectors[:, 0], vectors[:, 2], -vectors[:, 1]]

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
