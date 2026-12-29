"""Test the script that gives old USD files the current field names."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv
from pxr import Sdf, Usd, UsdGeom

from monai_physio import ConvertVTKToUSD

SCRIPT = Path(__file__).parents[1] / "utils" / "code_migration" / "rename_usd_fields.py"
#: Old name of each field that the mesh below has.
OLD_NAMES = {
    "physio:pressure": "vtk_point_pressure",
    "physio:label": "vtk_point_label",
    "physio:label_face": "vtk_point_label_face",
    "physio:label_face_face": "vtk_cell_label",
    "physio:stress": "vtk_cell_stress",
}


@pytest.fixture(scope="module")
def script() -> Any:
    """The script as a module."""
    spec = importlib.util.spec_from_file_location("rename_usd_fields", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_copy_in_another_folder_refers_to_the_same_files(
    script: Any, tmp_path: Path
) -> None:
    """With or without "./", and from a sublayer; other names stay as they are."""
    source = tmp_path / "source"
    source.mkdir()
    for name in ("case", "part", "base"):
        stage = Usd.Stage.CreateNew(str(source / f"{name}.usda"))
        stage.SetDefaultPrim(stage.DefinePrim(f"/{name}", "Xform"))
        stage.DefinePrim(f"/{name}/of_{name}", "Xform")
        stage.Save()
    stage = Usd.Stage.CreateNew(str(source / "run.usda"))
    world = stage.DefinePrim("/World", "Xform")
    world.GetReferences().AddReference("./case.usda")
    world.GetReferences().AddReference("part.usda")
    note = world.CreateAttribute("note", Sdf.ValueTypeNames.Asset)
    note.Set(Sdf.AssetPath("OmniPBR.mdl"))
    stage.GetRootLayer().subLayerPaths.append("./base.usda")
    stage.Save()
    for output in (tmp_path / "other" / "run.usda", source / "copy.usda"):
        output.parent.mkdir(exist_ok=True)
        assert script.rename_fields(source / "run.usda", output) == 0
        copy = Usd.Stage.Open(str(output))
        for path in ("/World/of_case", "/World/of_part", "/base/of_base"):
            assert copy.GetPrimAtPath(path), f"{output} lost {path}"
        kept = copy.GetPrimAtPath("/World").GetAttribute("note").Get()
        assert kept.path == "OmniPBR.mdl"


def test_old_names_become_current_ones(script: Any, tmp_path: Path) -> None:
    """Values, time samples and interpolation stay; the source file does too."""
    meshes = []
    for frame in range(2):
        mesh = pv.Plane(i_resolution=2, j_resolution=2).triangulate()
        for name in ("pressure", "label", "label_face"):
            mesh.point_data[name] = np.full(mesh.n_points, frame + 1.0, np.float32)
        for name in ("label", "stress"):
            mesh.cell_data[name] = np.full(mesh.n_cells, frame + 5.0, np.float32)
        meshes.append(mesh)
    current = tmp_path / "current.usd"
    stage = ConvertVTKToUSD("Plane", meshes).convert(str(current))
    expected = {}
    for primvar in UsdGeom.PrimvarsAPI(
        stage.GetPrimAtPath("/World/Plane/Mesh")
    ).GetPrimvars():
        if primvar.GetPrimvarName() in OLD_NAMES:
            values = [np.asarray(primvar.Get(time)) for time in (0.0, 1.0)]
            expected[primvar.GetPrimvarName()] = (primvar.GetInterpolation(), values)
    assert set(expected) == set(OLD_NAMES), "A shared name must not lose a field"
    assert expected["physio:label"][1][1][0] == 2.0
    assert expected["physio:label_face"][1][1][0] == 2.0
    assert expected["physio:label_face_face"][1][1][0] == 6.0

    old = tmp_path / "old.usd"
    layer = Sdf.Layer.CreateNew(str(old))
    layer.TransferContent(stage.GetRootLayer())
    prim = layer.GetPrimAtPath("/World/Plane/Mesh")
    for name, old_name in OLD_NAMES.items():
        prim.properties[f"primvars:{name}"].name = f"primvars:{old_name}"
    layer.Save()
    before = old.read_bytes()

    renamed = tmp_path / "renamed.usd"
    assert script.rename_fields(old, renamed) == len(OLD_NAMES)
    assert old.read_bytes() == before
    reopened = Usd.Stage.Open(str(renamed))
    primvars = UsdGeom.PrimvarsAPI(reopened.GetPrimAtPath("/World/Plane/Mesh"))
    for name, (interpolation, values) in expected.items():
        primvar = primvars.GetPrimvar(name)
        assert primvar.GetInterpolation() == interpolation
        for time, value in enumerate(values):
            np.testing.assert_array_equal(np.asarray(primvar.Get(time)), value)
    with pytest.raises(FileExistsError):
        script.rename_fields(old, renamed)
