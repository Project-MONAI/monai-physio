"""Checks of the compliant-aorta FSI outputs and of their USD file.

Output checks use ``output/prepared`` and ``output/fsi`` (or the folders in
AORTA_FSI_PREPARED and AORTA_FSI_RESULTS) and skip when they are missing. The
wall and the coupling are tested on analytic tubes in
tests/test_warp_hyperelastic_wall.py and
tests/test_warp_fluid_structure_ns.py.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.view import RecordUSD

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "BloodFlow-1D-Rigid-Warp"))
from flow_usd import save_flow_usd_3d

PREPARED = Path(os.environ.get("AORTA_FSI_PREPARED", ROOT / "output" / "prepared"))
RESULTS = Path(os.environ.get("AORTA_FSI_RESULTS", ROOT / "output" / "fsi"))


def require(path: Path) -> None:
    """Skip when a saved output is missing."""
    if not path.exists():
        pytest.skip(f"Run prepare.py and run.py first: {path} is missing")


def six_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Return six times the signed volume of every tetrahedron."""
    q = points[tets]
    return np.asarray(
        np.einsum(
            "ij,ij->i",
            q[:, 1] - q[:, 0],
            np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]),
        )
    )


def test_prepared_meshes() -> None:
    """Positive meshes, a closed lumen, a conforming wall and clamped port rims."""
    require(PREPARED / "mesh.npz")
    mesh = np.load(PREPARED / "mesh.npz")
    fluid, solid = mesh["fluid_points_m"], mesh["solid_points_m"]
    assert np.all(six_volumes(fluid, mesh["fluid_tetrahedra"]) > 0)
    assert np.all(six_volumes(solid, mesh["solid_tetrahedra"]) > 0)
    faces, regions = mesh["fluid_boundary_faces"], mesh["fluid_boundary_regions"]
    corners = fluid[faces]
    area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    flux_volume = np.einsum("ij,ij->", corners.mean(axis=1), area) / 6
    volume = six_volumes(fluid, mesh["fluid_tetrahedra"]).sum() / 6
    assert abs(flux_volume / volume - 1) < 1e-10
    ports = json.loads((PREPARED / "ports.json").read_text(encoding="utf-8"))
    assert set(np.unique(regions)) == {0} | {p["region_id"] for p in ports.values()}
    distance, nearest = cKDTree(solid).query(fluid[np.unique(faces[regions == 0])])
    assert np.max(distance) == 0
    clamped = mesh["solid_clamped"]
    for name, port in ports.items():
        cap = np.unique(faces[regions == port["region_id"]])
        gap, rim = cKDTree(solid).query(fluid[cap])
        assert np.all(clamped[np.asarray(rim)[np.asarray(gap) == 0]]), name
        assert port["rim_vertices"] > 0
        assert 0 < port["collar_depth_m"] < 0.003, name
    assert clamped[nearest].mean() < 0.1


def test_saved_fsi() -> None:
    """Finite fields, the requested inflow, replayable Windkessels, a moving wall.

    A full run must also give a 30-50 mmHg root pulse, converge the
    coupling in at least 95% of the reported steps, keep every reported
    step within 5% coupling residual and balance each reported step's
    volume within 1% of the peak inflow.
    """
    require(RESULTS / "steps.npz")
    steps = np.load(RESULTS / "steps.npz")
    report = json.loads((RESULTS / "run.json").read_text(encoding="utf-8"))
    names = list(steps["port_names"])
    flows = steps["port_flow_m3_s"]
    inflow = steps["inlet_flow_m3_s"]
    assert steps["residual"].max() <= report["gmres_tolerance"]
    np.testing.assert_allclose(
        -flows[:, names.index("root_inlet")], inflow, atol=1e-10 * inflow.max()
    )
    settings = report["config"]["windkessel"]
    outlets = [name for name in names if name != "root_inlet"]
    for column, name in enumerate(outlets):
        windkessel = Windkessel.from_total(
            settings["flow_fractions"][name],
            settings["total_resistance_pa_s_m3"],
            settings["total_compliance_m3_pa"],
            settings["proximal_fraction"],
            settings["initial_pressure_pa"],
        )
        replay = [
            windkessel.advance(q, report["dt_s"]) for q in flows[:, names.index(name)]
        ]
        np.testing.assert_allclose(steps["outlet_pressure_pa"][:, column], replay)
    for name in ("velocity_m_s", "pressure_pa", "displacement_m"):
        assert np.isfinite(np.load(RESULTS / f"{name}.npy", mmap_mode="r")).all()
    summary = report["summary"]
    assert summary["peak_wall_displacement_mm"] < 5
    if report["steps"] * report["dt_s"] > 1.5:  # A full run, not a smoke test.
        assert 60 < summary["root_diastolic_mmhg"] < summary["root_systolic_mmhg"] < 160
        pulse = summary["root_systolic_mmhg"] - summary["root_diastolic_mmhg"]
        assert 30 < pulse < 50
        assert 0.2 < summary["peak_wall_displacement_mm"]
        reported = int(np.sum(steps["time_s"] >= report["report_from_s"]))
        assert summary["nonconverged_steps"] <= summary["capped_steps"]
        assert summary["capped_steps"] <= 0.05 * reported
        # Every reported (beat-2) step, capped ones at their best iterate,
        # must stay close; beat 1 is not bounded.
        assert summary["max_coupling_residual"] <= 0.05
        assert summary["max_volume_imbalance_relative"] <= 0.01


@pytest.mark.requires_gpu
def test_usd_file(tmp_path: Path) -> None:
    """The lumen of the USD file moves with the wall and shows its displacement."""
    require(RESULTS / "displacement_m.npy")
    usd_file = tmp_path / "aorta_flow.usd"
    save_flow_usd_3d(PREPARED, RESULTS, usd_file)
    stage = Usd.Stage.Open(str(usd_file))
    lumen = UsdGeom.Mesh(stage.GetPrimAtPath("/World/aorta_flow/Lumen"))
    mesh = np.load(RESULTS / "mesh.npz")
    surface = np.unique(mesh["boundary_faces"])
    moved = np.load(RESULTS / "displacement_m.npy", mmap_mode="r")[-1][surface]
    primvar = UsdGeom.PrimvarsAPI(lumen).GetPrimvar("physio:displacement_m")
    last = primvar.GetAttr().GetTimeSamples()[-1]
    np.testing.assert_allclose(primvar.Get(last), moved, atol=1e-9)
    # The experiment and the USD file are both in metres with Y up.
    expected = mesh["points_m"][surface] + moved
    np.testing.assert_allclose(lumen.GetPointsAttr().Get(last), expected, atol=1e-7)
    with RecordUSD(usd_file, size=(640, 480)) as record:
        record.show_field("displacement_m")
        displacement = record.screenshot(tmp_path / "displacement.png")
        record.show_cut("displacement_m")
        cut = record.screenshot(tmp_path / "cut.png")
        assert not np.array_equal(cut, displacement)
        record.show_field("pressure_pa")
        pressure = record.screenshot(tmp_path / "pressure.png")
    assert not np.array_equal(displacement, pressure)
