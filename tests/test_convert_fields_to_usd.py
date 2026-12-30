"""Tests of writing velocity and displacement fields to USD as fields.

Small synthetic grids and tetrahedra with analytic values; no image data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import itk
import numpy as np
import pytest
import pyvista as pv
from numpy.typing import NDArray
from pxr import Gf, Usd, UsdGeom

from monai_physio import ConvertFieldsToUSD, ConvertImageToUSD
from monai_physio.usd_schema import read_attributes

PRIM = "/World/Fields/field"
#: Points along i, j and k of the grids.
SIZE = (5, 4, 3)
MMHG_PA = 133.322387415


def _oblique() -> NDArray[np.float64]:
    """Turns by 20 degrees about z, then by 35 about x."""
    a, b = np.deg2rad(20.0), np.deg2rad(35.0)
    about_z = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    about_x = [[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]
    return np.asarray(np.array(about_x) @ np.array(about_z), dtype=np.float64)


def _linear(points: NDArray[Any], scale: float = 1.0) -> NDArray[np.float32]:
    """A vector per point, which differs in every component and never vanishes."""
    x, y, z = np.asarray(points, dtype=np.float64).T
    vectors = np.stack([100 + x + 2 * y, 200 - y + z, 300 + 3 * z - x], axis=1)
    return np.asarray(scale * vectors, dtype=np.float32)


def _image(scale: float = 1.0) -> Any:
    """An oblique ITK displacement field [mm] of 2 x 3 x 4 mm voxels."""
    image = itk.image_from_array(np.zeros((*SIZE[::-1], 3), np.float32), is_vector=True)
    image.SetSpacing((2.0, 3.0, 4.0))
    image.SetOrigin((-10.0, 20.0, 5.0))
    image.SetDirection(itk.matrix_from_array(_oblique()))
    view = itk.array_view_from_image(image)
    for k, j, i in np.ndindex(view.shape[:3]):
        point = image.TransformIndexToPhysicalPoint((i, j, k))
        view[k, j, i] = _linear(np.array([point]), scale)[0]
    return image


def _grid(name: str, scale: float = 1.0) -> pv.ImageData:
    """The grid of :func:`_image` as VTK image data, without its first plane.

    Its first point has index 1, as in a part that VTK extracts of a grid.
    """
    whole = pv.ImageData(dimensions=SIZE, spacing=(2.0, 3.0, 4.0))
    whole.origin = (-10.0, 20.0, 5.0)
    whole.direction_matrix = _oblique()
    whole.point_data[name] = _linear(whole.points, scale)
    part = whole.extract_subset((1, 4, 0, 3, 0, 2))
    assert isinstance(part, pv.ImageData)
    # PyVista moves the origin instead.
    part.offset, part.origin = (1, 0, 0), whole.origin
    return part


def _tetrahedra(moved_mm: float = 0.0) -> pv.UnstructuredGrid:
    """Two tetrahedra, moved by a displacement that differs from point to point."""
    rest = np.array(
        [[0, 0, 0], [10, 0, 0], [0, 20, 0], [0, 0, 30], [10, 20, 30]], np.float64
    )
    moved = moved_mm * np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3], [1, 1, 1], [0, 1, 0]])
    cells = np.array([4, 0, 1, 2, 3, 4, 1, 2, 3, 4])
    kinds = np.full(2, pv.CellType.TETRA, np.uint8)
    mesh = pv.UnstructuredGrid(cells, kinds, rest + moved)
    mesh.point_data["displacement_mm"] = moved
    mesh.point_data["velocity_m_s"] = _linear(rest, 1e-3)
    mesh.point_data["pressure_mmHg"] = np.arange(5.0)
    mesh.point_data["speed_m_s"] = np.ones(5)
    return mesh


def _primvar(prim: Usd.Prim, name: str, time: Optional[float] = None) -> NDArray[Any]:
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(f"physio:{name}")
    assert primvar and primvar.GetInterpolation() == UsdGeom.Tokens.vertex
    return np.asarray(
        primvar.Get(Usd.TimeCode.Default() if time is None else Usd.TimeCode(time))
    )


def _to_usd(vectors: NDArray[Any]) -> NDArray[Any]:
    """LPS axes to those of a Y-up file."""
    return np.stack([vectors[:, 0], vectors[:, 2], -vectors[:, 1]], axis=1)


def _grid_points(prim: Usd.Prim, time: float = 0.0) -> NDArray[np.float64]:
    """Where a file says that the points of a grid are, as LPS millimetres."""
    size = read_attributes(prim, "PhysioGridAPI")["dimensions"]
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
    points = np.array(
        [
            matrix.Transform(Gf.Vec3d(i, j, k))
            for k in range(size[2])
            for j in range(size[1])
            for i in range(size[0])
        ]
    )
    lps_m = np.stack([points[:, 0], -points[:, 2], points[:, 1]], axis=1)
    return np.asarray(1e3 * lps_m, dtype=np.float64)


def test_an_itk_displacement_field_keeps_its_values_and_place(tmp_path: Path) -> None:
    path = ConvertFieldsToUSD("field", [_image()]).add_to_usd(tmp_path / "f.usd")
    stage = Usd.Stage.Open(path)
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    prim = stage.GetPrimAtPath(PRIM)
    assert tuple(read_attributes(prim, "PhysioGridAPI")["dimensions"]) == SIZE
    points = _grid_points(prim)
    np.testing.assert_allclose(points[0], (-10.0, 20.0, 5.0), atol=1e-9)
    # The field is a function of the place, so both are right only together.
    np.testing.assert_allclose(
        _primvar(prim, "displacement_m"), 1e-3 * _to_usd(_linear(points)), rtol=1e-6
    )
    described = read_attributes(prim, "PhysioFieldAPI", instance="displacement_m")
    assert (described["quantity"], described["unit"]) == ("displacement", "m")
    assert read_attributes(prim, "PhysioFlowDisplayAPI")["mode"] == "arrows"


@pytest.mark.parametrize(
    ("name", "factor"),
    [("velocity_m_s", 1.0), ("Velocity [mm/s]", 1e-3), ("velocity_cm_s", 1e-2)],
)
def test_the_name_of_an_array_gives_its_unit(
    name: str, factor: float, tmp_path: Path
) -> None:
    """The grid starts at index 1 of the one that it is a part of."""
    convert = ConvertFieldsToUSD("field", [_grid(name)])
    stage = Usd.Stage.Open(convert.add_to_usd(tmp_path / "f.usd"))
    prim = stage.GetPrimAtPath(PRIM)
    assert tuple(read_attributes(prim, "PhysioGridAPI")["dimensions"]) == (4, 4, 3)
    np.testing.assert_allclose(
        _primvar(prim, "velocity_m_s"),
        factor * _to_usd(_linear(_grid_points(prim))),
        rtol=1e-6,
    )
    assert read_attributes(prim, "PhysioFlowDisplayAPI")["mode"] == "particles"


def test_a_name_without_a_unit_is_taken_as_the_usual_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for name, field, factor in (
        ("velocity", "velocity_m_s", 1.0),
        ("Displacement", "displacement_m", 1e-3),
    ):
        convert = ConvertFieldsToUSD("field", [_grid(name)])
        convert.logger.addHandler(caplog.handler)
        try:
            path = convert.add_to_usd(tmp_path / f"{name}.usd")
        finally:
            convert.logger.removeHandler(caplog.handler)
        assert f"unit of {name} is taken as" in caplog.text
        stage = Usd.Stage.Open(path)
        prim = stage.GetPrimAtPath(PRIM)
        points = _grid_points(prim)
        np.testing.assert_allclose(
            _primvar(prim, field), factor * _to_usd(_linear(points)), rtol=1e-6
        )


def test_an_array_with_any_name_can_be_chosen(tmp_path: Path) -> None:
    for frame, array in ((_grid("U"), "U"), (_image(), None)):
        convert = ConvertFieldsToUSD("field", [frame])
        convert.set_field("velocity", 0.5, array)
        convert.set_display("streamlines")
        path = convert.add_to_usd(tmp_path / "f.usd")
        stage = Usd.Stage.Open(path)
        prim = stage.GetPrimAtPath(PRIM)
        points = _grid_points(prim)
        np.testing.assert_allclose(
            _primvar(prim, "velocity_m_s"), 0.5 * _to_usd(_linear(points)), rtol=1e-6
        )
        assert not prim.HasAttribute("primvars:physio:displacement_m")
        view = read_attributes(prim, "PhysioFlowDisplayAPI")
        assert view["mode"] == "streamlines"
        del prim, stage


def test_a_grid_that_moves_and_changes(tmp_path: Path) -> None:
    """The frames are files, and their times are kept on the clock of the file."""
    files = []
    for index in range(3):
        grid = _grid("velocity_m_s", 1.0 + index)
        grid.origin = np.asarray(grid.origin) + (0.0, index, 0.0)
        files.append(tmp_path / f"{index}.vti")
        grid.save(files[-1])
    path = tmp_path / "f.usd"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    stage.SetTimeCodesPerSecond(49.0)
    prim = ConvertFieldsToUSD("field", files, [n / 49.0 for n in range(3)]).write(stage)
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:velocity_m_s")
    # 1 / 49 * 49 is not 1 in floating point.
    assert primvar.GetTimeSamples() == [0.0, 1.0, 2.0]
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0.0, 2.0)
    start = _grid_points(prim, 0.0)
    for index in range(3):
        points = _grid_points(prim, index)
        np.testing.assert_allclose(points - start, [[0, index, 0]] * 48, atol=1e-9)
        np.testing.assert_allclose(
            _primvar(prim, "velocity_m_s", index),
            _to_usd(_linear(start, 1.0 + index)),
            rtol=1e-6,
        )


def test_tetrahedra_keep_their_fields_and_their_shape_at_rest(tmp_path: Path) -> None:
    frames = [_tetrahedra(moved) for moved in (0.5, 1.0, 2.0)]
    convert = ConvertFieldsToUSD("field", frames, [0.0, 0.5, 1.0])
    stage = Usd.Stage.Open(convert.add_to_usd(tmp_path / "f.usd"))
    prim = stage.GetPrimAtPath(PRIM)
    mesh = UsdGeom.TetMesh(prim)
    assert mesh.ComputePurpose() == UsdGeom.Tokens.guide
    corners = np.asarray(mesh.GetTetVertexIndicesAttr().Get())
    np.testing.assert_array_equal(corners, [[0, 1, 2, 3], [1, 2, 3, 4]])
    assert not mesh.GetTetVertexIndicesAttr().GetNumTimeSamples()
    assert len(mesh.GetSurfaceFaceVertexIndicesAttr().Get()) == 6
    rest = np.asarray(mesh.GetPointsAttr().Get())
    np.testing.assert_allclose(
        rest, 1e-3 * _to_usd(np.asarray(_tetrahedra().points)), atol=1e-8
    )
    for time, frame in zip((0.0, 0.5, 1.0), frames):
        points = np.asarray(mesh.GetPointsAttr().Get(time))
        np.testing.assert_allclose(points, 1e-3 * _to_usd(frame.points), atol=1e-8)
        for name, expected in (
            ("displacement_m", 1e-3 * _to_usd(frame.point_data["displacement_mm"])),
            ("velocity_m_s", _to_usd(frame.point_data["velocity_m_s"])),
            ("pressure_pa", MMHG_PA * np.arange(5.0)),
        ):
            np.testing.assert_allclose(
                _primvar(prim, name, time), expected, rtol=1e-5, atol=1e-8
            )
    # The viewer computes the speed.
    assert not prim.HasAttribute("primvars:physio:speed_m_s")
    pressure = read_attributes(prim, "PhysioFieldAPI", instance="pressure_pa")
    assert tuple(pressure["display_range"]) == pytest.approx((0.0, 4 * MMHG_PA))


def test_tetrahedra_that_do_not_move_are_at_rest_in_the_file(tmp_path: Path) -> None:
    """Many files hold the shape at rest and the displacement from it."""
    frames = [_tetrahedra(moved) for moved in (0.5, 1.0)]
    for frame in frames:
        frame.points = _tetrahedra().points
    path = ConvertFieldsToUSD("field", frames, [0, 1]).add_to_usd(tmp_path / "f.usd")
    stage = Usd.Stage.Open(path)
    points = UsdGeom.TetMesh(stage.GetPrimAtPath(PRIM)).GetPointsAttr()
    assert not points.GetNumTimeSamples()
    np.testing.assert_allclose(
        points.Get(), 1e-3 * _to_usd(np.asarray(_tetrahedra().points)), atol=1e-8
    )


def test_tetrahedra_that_are_cut_anew_in_each_frame(tmp_path: Path) -> None:
    second = _tetrahedra().extract_cells([1])
    assert isinstance(second, pv.UnstructuredGrid)
    frames = [_tetrahedra(), second]
    path = ConvertFieldsToUSD("field", frames, [0, 1]).add_to_usd(tmp_path / "f.usd")
    stage = Usd.Stage.Open(path)
    mesh = UsdGeom.TetMesh(stage.GetPrimAtPath(PRIM))
    for time, tetrahedra, faces in ((0, 2, 6), (1, 1, 4)):
        assert len(mesh.GetTetVertexIndicesAttr().Get(time)) == tetrahedra
        assert len(mesh.GetSurfaceFaceVertexIndicesAttr().Get(time)) == faces
        count = len(mesh.GetPointsAttr().Get(time))
        assert len(_primvar(mesh.GetPrim(), "velocity_m_s", time)) == count


def test_a_field_replaces_one_of_its_name_and_nothing_else(tmp_path: Path) -> None:
    path = tmp_path / "f.usd"
    image = itk.image_from_array(np.zeros((2, 2, 2), np.int16))
    ConvertImageToUSD("field", [image]).add_to_usd(path)
    ConvertFieldsToUSD("other", [_image()]).add_to_usd(path)
    ConvertFieldsToUSD("field", [_grid("velocity_m_s")]).add_to_usd(path)
    ConvertFieldsToUSD("field", [_image(2.0)]).add_to_usd(path)
    stage = Usd.Stage.Open(str(path))
    assert stage.GetPrimAtPath("/World/Images/field")
    assert stage.GetPrimAtPath("/World/Fields/other")
    prim = stage.GetPrimAtPath(PRIM)
    assert not prim.HasAttribute("primvars:physio:velocity_m_s")
    np.testing.assert_allclose(
        _primvar(prim, "displacement_m"),
        1e-3 * _to_usd(_linear(_grid_points(prim), 2.0)),
        rtol=1e-6,
    )


def test_what_cannot_be_a_field_is_refused_before_writing(tmp_path: Path) -> None:
    grid = _grid("velocity_m_s")
    smaller = grid.extract_subset((1, 3, 0, 3, 0, 2))
    flat = pv.ImageData(dimensions=(3, 3, 1))
    flat.point_data["velocity"] = np.ones((9, 3))
    scalar = itk.image_from_array(np.zeros((2, 2, 2), np.float32))
    for frames, message in (
        ([], "At least one frame"),
        ([grid, grid], "needs the time"),
        ([_grid("stress")], "neither a velocity nor a displacement"),
        ([flat], "two points or more"),
        ([scalar], "must hold 3D vectors"),
    ):
        with pytest.raises(ValueError, match=message):
            ConvertFieldsToUSD("field", frames).add_to_usd(tmp_path / "f.usd")
    for second, message in (
        (smaller, "differ in size"),
        (_tetrahedra(), "mix grids and tetrahedra"),
        (_grid("displacement_mm"), "nor a displacement in every frame"),
    ):
        with pytest.raises(ValueError, match=message):
            ConvertFieldsToUSD("field", [grid, second], [0, 1]).add_to_usd(
                tmp_path / "f.usd"
            )
    with pytest.raises(TypeError, match="on an image or on tetrahedra"):
        ConvertFieldsToUSD("field", [pv.Sphere()]).add_to_usd(tmp_path / "f.usd")
    assert not (tmp_path / "f.usd").exists()
    convert = ConvertFieldsToUSD("field", [grid])
    with pytest.raises(ValueError, match="quantity must be"):
        convert.set_field("stress")
    with pytest.raises(ValueError, match="factor must be positive"):
        convert.set_field("velocity", 0.0)
    with pytest.raises(ValueError, match="mode must be"):
        convert.set_display("smoke")
    with pytest.raises(ValueError, match="'!!!' has no character"):
        ConvertFieldsToUSD("!!!", [grid])
    motion = ConvertFieldsToUSD("motion", [_grid("displacement_mm")])
    motion.set_display("particles")
    with pytest.raises(ValueError, match="motion cannot be shown as particles"):
        motion.add_to_usd(tmp_path / "f.usd")
    convert.set_field("velocity", 1.0, "U")
    with pytest.raises(ValueError, match="has no array U"):
        convert.add_to_usd(tmp_path / "f.usd")


@pytest.mark.parametrize(
    "name", ["velocity_mm_per_s", "displacement_um", "velocity_x", "speed_m_s"]
)
def test_an_array_in_an_unknown_unit_is_not_taken(name: str, tmp_path: Path) -> None:
    """Its values would be wrong by a factor; ``set_field`` takes it."""
    grid = _grid(name)
    assert not ConvertFieldsToUSD.has_field(grid)
    assert ConvertFieldsToUSD.has_field(grid, name)
    with pytest.raises(ValueError, match=f"its arrays: {name}"):
        ConvertFieldsToUSD("field", [grid]).add_to_usd(tmp_path / "f.usd")


def test_one_array_is_written_in_every_frame(tmp_path: Path) -> None:
    """It is the plainest of those that all frames have, in whatever order."""
    first, second = _grid("velocity_mean_m_s", 2.0), _grid("velocity_mean_m_s", 2.0)
    first.point_data["velocity_m_s"] = _linear(first.points)
    path = tmp_path / "f.usd"
    for frames, scale in (([first, second], 2.0), ([first, first.copy()], 1.0)):
        ConvertFieldsToUSD("field", frames, [0, 1]).add_to_usd(path)
        stage = Usd.Stage.Open(str(path))
        prim = stage.GetPrimAtPath(PRIM)
        expected = _to_usd(_linear(_grid_points(prim), scale))
        for time in (0, 1):
            values = _primvar(prim, "velocity_m_s", time)
            np.testing.assert_allclose(values, expected, rtol=1e-6)
        del prim, stage


def test_an_array_that_states_its_unit_is_taken_first(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Others that could have been the field are named in a warning."""
    frames = [_grid("velocity_mm_s", 1e3), _grid("velocity_mm_s", 1e3)]

    def convert() -> dict[str, str]:
        """Messages about the arrays that were left out -> their level."""
        field = ConvertFieldsToUSD("field", frames, [0, 1])
        caplog.clear()
        field.logger.addHandler(caplog.handler)
        try:
            stage = Usd.Stage.Open(field.add_to_usd(tmp_path / "f.usd"))
        finally:
            field.logger.removeHandler(caplog.handler)
        prim = stage.GetPrimAtPath(PRIM)
        expected = _to_usd(_linear(_grid_points(prim)))
        for time in (0, 1):
            values = _primvar(prim, "velocity_m_s", time)
            np.testing.assert_allclose(values, expected, rtol=1e-6)
        assert "taken as" not in caplog.text
        return {
            record.getMessage().split("with the field: ")[1]: record.levelname
            for record in caplog.records
            if "Not written" in record.getMessage()
        }

    for frame in frames:
        frame.point_data["label"] = np.ones(frame.n_points)
    assert convert() == {"label": "INFO"}
    for frame in frames:
        frame.point_data["velocity"] = _linear(frame.points, 100.0)
        frame.point_data["Velocity_"] = _linear(frame.points, 100.0)
    assert convert() == {"label, velocity, Velocity_": "WARNING"}
    for frame in frames:
        frame.point_data.remove("velocity")
        frame.point_data.remove("Velocity_")
    # In one frame only.
    frames[1].point_data["velocity_std_m_s"] = _linear(frames[1].points, 100.0)
    assert convert() == {"label, velocity_std_m_s": "WARNING"}


def test_a_grid_of_displacements_can_move(tmp_path: Path) -> None:
    frames = [_grid("displacement_mm"), _grid("displacement_mm")]
    frames[1].origin = np.asarray(frames[1].origin) + (0.0, 0.0, 7.0)
    path = ConvertFieldsToUSD("field", frames, [0, 1]).add_to_usd(tmp_path / "f.usd")
    stage = Usd.Stage.Open(path)
    prim = stage.GetPrimAtPath(PRIM)
    moved = _grid_points(prim, 1) - _grid_points(prim, 0)
    np.testing.assert_allclose(moved, [[0, 0, 7]] * 48, atol=1e-9)


def test_displacement_fields_are_read_from_files(tmp_path: Path) -> None:
    files = [tmp_path / f"phase{index}.mha" for index in range(2)]
    for index, file in enumerate(files):
        itk.imwrite(_image(1.0 + index), str(file))
    path = ConvertFieldsToUSD("field", files, [0, 1]).add_to_usd(tmp_path / "f.usd")
    stage = Usd.Stage.Open(path)
    prim = stage.GetPrimAtPath(PRIM)
    for index in range(2):
        np.testing.assert_allclose(
            _primvar(prim, "displacement_m", index),
            1e-3 * _to_usd(_linear(_grid_points(prim), 1.0 + index)),
            rtol=1e-6,
        )


def test_values_that_show_nothing_are_refused(tmp_path: Path) -> None:
    """A field may be zero at some time, but not always, and has no gaps of NaN."""
    zero, one = _grid("velocity_m_s", 0.0), _grid("velocity_m_s")
    gap = _grid("velocity_m_s")
    gap.point_data["velocity_m_s"][3] = np.nan
    path = tmp_path / "f.usd"
    with pytest.raises(ValueError, match="not finite; zero leaves a grid point out"):
        ConvertFieldsToUSD("field", [one, gap], [0, 1]).add_to_usd(path)
    huge = _grid("velocity_m_s")
    # More than the single precision of the file holds.
    huge.point_data["velocity_m_s"] = np.full((huge.n_points, 3), 1e39)
    with pytest.raises(ValueError, match="velocity_m_s of field has values"):
        ConvertFieldsToUSD("field", [huge]).add_to_usd(path)
    torn = _tetrahedra()
    torn.points[0] = np.nan
    with pytest.raises(ValueError, match="place of field has values"):
        ConvertFieldsToUSD("field", [torn]).add_to_usd(path)
    with pytest.raises(ValueError, match="zero everywhere"):
        ConvertFieldsToUSD("field", [zero, zero], [0, 1]).add_to_usd(path)
    assert not path.exists()
    ConvertFieldsToUSD("field", [zero, one], [0, 1]).add_to_usd(path)
    # An array that the user chose is not left out in silence.
    both = _grid("displacement_mm")
    both.point_data["U"] = zero.point_data["velocity_m_s"]
    chosen = ConvertFieldsToUSD("field", [both])
    chosen.set_field("velocity", 1.0, "U")
    with pytest.raises(ValueError, match="velocity of field is zero everywhere"):
        chosen.add_to_usd(path)
    # A velocity of zero would hide the displacement.
    both = _grid("displacement_mm")
    both.point_data["velocity_m_s"] = zero.point_data["velocity_m_s"]
    ConvertFieldsToUSD("field", [both]).add_to_usd(path)
    stage = Usd.Stage.Open(str(path))
    prim = stage.GetPrimAtPath(PRIM)
    assert not prim.HasAttribute("primvars:physio:velocity_m_s")
    assert read_attributes(prim, "PhysioFlowDisplayAPI")["mode"] == "arrows"
    del prim, stage
    # Tetrahedra have a shape, also where nothing moves.
    still = _tetrahedra()
    still.point_data.remove("velocity_m_s")
    still.point_data.remove("pressure_mmHg")
    ConvertFieldsToUSD("still", [still]).add_to_usd(path)
