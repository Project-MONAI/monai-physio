"""Tests of utils/convert_flow_results_to_usd.py on the three folder layouts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv
from pxr import Usd, UsdGeom

from monai_physio.usd_schema import read_attributes

_SCRIPT = Path(__file__).parents[1] / "utils" / "convert_flow_results_to_usd.py"
_SPEC = importlib.util.spec_from_file_location("convert_flow_results_to_usd", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

RNG = np.random.default_rng(0)


def _save_common(folder: Path, frames: int = 3) -> dict[str, Any]:
    """Write the files both 3D layouts have and return the frames."""
    summary = {"heart_rate_bpm": 75.0, "input_systolic_mmhg": 112.0}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "run.json").write_text(json.dumps({"dt_s": 0.01}), encoding="utf-8")
    inflow = np.array([0.0, 2e-4, 1e-4])[:frames]
    times = 1.6 + 0.02 * np.arange(frames)
    np.savez(folder / "time.npz", frame_times_s=times, frame_inlet_flow_m3_s=inflow)
    return summary


def _save_ns(folder: Path) -> dict[str, np.ndarray]:
    _save_common(folder)
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) * 1e-2
    tetrahedra = np.array([[0, 1, 2, 3]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    regions = np.array([10, 0, 0, 0])
    np.savez(
        folder / "mesh.npz",
        points_m=points,
        tetrahedra=tetrahedra,
        boundary_faces=faces,
        boundary_regions=regions,
    )
    arrays = {
        "velocity_m_s": RNG.random((3, 10, 3)),
        "pressure_pa": RNG.random((3, 4)) * 1e4,
        "displacement_m": RNG.random((3, 4, 3)) * 1e-3,
    }
    for name, values in arrays.items():
        np.save(folder / f"{name}.npy", values)
    return arrays


def _save_lb(folder: Path) -> dict[str, np.ndarray]:
    _save_common(folder)
    nodes = np.argwhere(np.ones((3, 3, 4), dtype=bool))
    surface = pv.Box((0.1, 1.9, 0.1, 1.9, 0.1, 2.9)).triangulate()
    np.savez(
        folder / "lattice.npz",
        origin_m=np.zeros(3),
        spacing_m=1e-3,
        nodes=nodes,
        surface_points_m=np.asarray(surface.points) * 1e-3,
        surface_faces=surface.regular_faces,
        surface_regions=np.zeros(surface.n_cells, dtype=np.int32),
    )
    arrays = {
        "velocity_m_s": RNG.random((3, len(nodes), 3)),
        "pressure_pa": RNG.random((3, len(nodes))) * 1e4,
    }
    for name, values in arrays.items():
        np.save(folder / f"{name}.npy", values)
    return arrays


@pytest.mark.parametrize("save", [_save_ns, _save_lb], ids=["ns", "lb"])
def test_a_3d_folder_becomes_one_file(
    save: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fields are those of the folder, which is not changed."""
    arrays = save(tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    monkeypatch.setattr(sys, "argv", ["convert", str(tmp_path)])
    _MODULE.main()
    path = tmp_path / "aorta_flow.usd"
    assert {
        file.name: file.read_bytes() for file in tmp_path.iterdir() if file != path
    } == before
    stage = Usd.Stage.Open(str(path))
    mesh = stage.GetPrimAtPath("/World/aorta_flow/Mesh")
    pressure = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("physio:pressure_pa")
    for frame in range(3):
        np.testing.assert_allclose(
            np.sort(pressure.Get(frame)), np.sort(arrays["pressure_pa"][frame]), 1e-6
        )
    lumen = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/World/aorta_flow/Lumen"))
    assert lumen.HasPrimvar("physio:displacement_m") == ("displacement_m" in arrays)
    simulation = read_attributes(
        stage.GetPrimAtPath("/World/aorta_flow"), "PhysioSimulationAPI"
    )
    assert simulation["heart_rate_bpm"] == 75.0
    assert simulation["systolic_pressure_mmhg"] == 112.0
    # What the folder does not say is left out.
    assert "diastolic_pressure_mmhg" not in simulation
    assert simulation["dt_s"] == 0.01
    aorta = stage.GetPrimAtPath("/World/aorta")
    assert not read_attributes(aorta, "PhysioMaterialAPI", instance="fluid")
    view = read_attributes(stage.GetPrimAtPath("/World"), "PhysioViewAPI")
    assert view["start_time_s"] == pytest.approx(0.02)
    del stage

    # An existing file is kept unless told otherwise.
    with pytest.raises(SystemExit):
        _MODULE.main()
    monkeypatch.setattr(sys, "argv", ["convert", str(tmp_path), "--overwrite"])
    _MODULE.main()


def test_a_1d_folder_becomes_one_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "saved"
    folder.mkdir()
    summary = {"heart_rate_bpm": 60.0}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    line = pv.Line((0, 0, 0), (0, 0, 50), resolution=10)
    line.save(folder / "centerline.vtp")
    pv.Cylinder(
        center=(0, 0, 25), direction=(0, 0, 1), radius=10, height=50
    ).triangulate().save(folder / "lumen_surface.vtp")
    pressure = RNG.random((200, 11)) * 1e4
    np.savez(
        folder / "fields.npz",
        times_s=0.01 * np.arange(1, 201),
        inlet_flow_m3_s=RNG.random(200) * 1e-4,
        velocity_m_s=RNG.random((200, 11)),
        pressure_pa=pressure,
        flow_m3_s=RNG.random((200, 11)) * 1e-4,
        area_m2=np.full(11, 3e-4),
    )
    path = tmp_path / "out.usd"
    monkeypatch.setattr(sys, "argv", ["convert", str(folder), "--output", str(path)])
    _MODULE.main()
    stage = Usd.Stage.Open(str(path))
    curve = stage.GetPrimAtPath("/World/aorta_flow/Centerline")
    primvar = UsdGeom.PrimvarsAPI(curve).GetPrimvar("physio:pressure_pa")
    # The first of every third sample of the last beat.
    np.testing.assert_allclose(primvar.Get(0), pressure[100], rtol=1e-6)
    np.testing.assert_allclose(primvar.Get(1), pressure[103], rtol=1e-6)
