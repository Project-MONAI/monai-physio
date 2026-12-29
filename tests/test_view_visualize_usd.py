"""Tests of VisualizeUSD on a small time-sampled stage written by the test."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from monai_physio.view.visualize_base import TissueLook
from monai_physio.view.visualize_usd import VisualizeUSD

pytestmark = pytest.mark.requires_gpu


@pytest.fixture
def stage_path(tmp_path: Path) -> Path:
    """A Y-up stage in centimetres: a translated quad and a triangle over 3 frames.

    The quad has four points and one four-sided face, so it is fan-triangulated;
    its points rise 1 cm per frame. A camera looks along -Z.
    """
    path = tmp_path / "scene.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(2.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(2)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    root = UsdGeom.Xform.Define(stage, "/World")
    root.AddTranslateOp().Set(Gf.Vec3d(100.0, 0.0, 0.0))
    quad = UsdGeom.Mesh.Define(stage, "/World/quad")
    quad.GetFaceVertexCountsAttr().Set([4])
    quad.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    base = np.array([[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10]], float)
    for frame in range(3):
        quad.GetPointsAttr().Set(
            Vt.Vec3fArray.FromNumpy((base + [0, frame, 0]).astype(np.float32)),
            Usd.TimeCode(frame),
        )
    quad.GetDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.0, 0.0)])
    quad.GetDisplayOpacityAttr().Set([0.5])
    tri = UsdGeom.Mesh.Define(stage, "/World/tri")
    tri.GetFaceVertexCountsAttr().Set([3])
    tri.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    tri.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    tri.CreateDoubleSidedAttr(True)
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 50.0))
    stage.GetRootLayer().Save()
    return path


class _Recorder:
    """A DrawTarget that keeps the arguments of each mesh call."""

    def __init__(self) -> None:
        self.meshes: dict[str, dict[str, Any]] = {}
        self.arrows: dict[str, dict[str, Any]] = {}
        self.points: dict[str, dict[str, Any]] = {}

    def log_points(
        self,
        name: str,
        points: Any,
        radii: Any = None,
        colors: Any = None,
        hidden: bool = False,
    ) -> None:
        self.points[name] = {"points": points.numpy(), "hidden": hidden}

    def remove_mesh(self, name: str) -> None:
        raise AssertionError("nothing is removed here")

    def log_mesh(
        self,
        name: str,
        points: Any,
        indices: Any,
        *,
        scalars: Optional[Any] = None,
        colormap: Optional[str] = None,
        color: Optional[tuple[float, float, float]] = None,
        tissue: Optional[TissueLook] = None,
        opacity: Optional[float] = None,
        dynamic: bool = False,
        hidden: bool = False,
        backface_culling: bool = True,
    ) -> None:
        self.meshes[name] = {
            "tissue": tissue,
            "points": points.numpy(),
            "indices": indices.numpy(),
            "color": color,
            "opacity": opacity,
            "scalars": None if scalars is None else scalars.numpy(),
            "colormap": colormap,
            "hidden": hidden,
            "backface_culling": backface_culling,
        }

    def log_arrows(
        self,
        name: str,
        starts: Any,
        ends: Any,
        colors: Any,
        width: float = 0.01,
        hidden: bool = False,
    ) -> None:
        self.arrows[name] = {
            "starts": starts.numpy(),
            "ends": ends.numpy(),
            "hidden": hidden,
        }


def test_time_axis_is_the_union_of_point_samples_in_seconds(stage_path: Path) -> None:
    """Three samples at 2 time codes per second are 0, 0.5 and 1 s."""
    visualize = VisualizeUSD(stage_path)
    np.testing.assert_allclose(visualize.times, [0.0, 0.5, 1.0])


def test_points_are_world_metres_z_up_and_fan_triangulated(stage_path: Path) -> None:
    """The quad is moved by its parent, scaled to metres and turned Z up."""
    visualize = VisualizeUSD(stage_path)
    visualize.set_time(2)
    recorder = _Recorder()
    visualize.draw(recorder)  # type: ignore[arg-type]
    quad = recorder.meshes["/World/quad"]
    # Stage (x, y, z) cm, translated +100 cm in x, is (x, -z, y) in metres.
    expected = np.array(
        [[1.0, 0.0, 0.02], [1.1, 0.0, 0.02], [1.1, -0.1, 0.02], [1.0, -0.1, 0.02]]
    )
    np.testing.assert_allclose(quad["points"], expected, atol=1e-6)
    assert quad["indices"].tolist() == [0, 1, 2, 0, 2, 3]
    assert quad["color"] == pytest.approx((1.0, 0.0, 0.0))
    assert quad["opacity"] == pytest.approx(0.5)
    assert recorder.meshes["/World/tri"]["color"] == pytest.approx((0.7, 0.7, 0.7))


def test_a_double_sided_mesh_is_drawn_from_both_sides(stage_path: Path) -> None:
    """Only the mesh the file marks ``doubleSided`` keeps its back faces."""
    visualize = VisualizeUSD(stage_path)
    recorder = _Recorder()
    visualize.draw(recorder)  # type: ignore[arg-type]
    assert recorder.meshes["/World/tri"]["backface_culling"] is False
    assert recorder.meshes["/World/quad"]["backface_culling"] is True


def test_camera_becomes_a_named_viewpoint(stage_path: Path) -> None:
    """A camera at +50 cm in z looking along -z looks along +y, Z up."""
    camera = VisualizeUSD(stage_path).cameras["Camera"]
    assert camera.position == pytest.approx((1.0, -0.5, 0.0), abs=1e-6)
    assert camera.yaw == pytest.approx(90.0, abs=1e-4)
    assert camera.pitch == pytest.approx(0.0, abs=1e-4)


def test_camera_target_is_the_center_of_the_meshes(stage_path: Path) -> None:
    """The mouse rotates about the middle of the meshes' box at the first frame."""
    visualize = VisualizeUSD(stage_path)
    lower, upper = visualize.bounds()
    assert visualize.cameras["Camera"].target == pytest.approx(
        tuple((lower + upper) / 2.0)
    )


def _write_painted_stage(path: Path, *, with_camera: bool) -> None:
    """One mesh bound to a material with a grey UsdPreviewSurface and a red OmniSurface."""
    stage = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(stage, "/World/organ")
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    mesh.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    material = UsdShade.Material.Define(stage, "/World/Looks/organ")
    preview = UsdShade.Shader.Define(stage, "/World/Looks/organ/PreviewSurface")
    preview.CreateIdAttr("UsdPreviewSurface")
    preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.8, 0.8, 0.8)
    )
    omni = UsdShade.Shader.Define(stage, "/World/Looks/organ/Shader")
    omni.CreateInput("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.34, 0.0, 0.0)
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    if with_camera:
        UsdGeom.Camera.Define(stage, "/World/Camera")
    stage.GetRootLayer().Save()


def test_color_comes_from_the_bound_material_without_display_color(
    tmp_path: Path,
) -> None:
    """The exporters paint through materials: OmniSurface color wins over grey preview."""
    path = tmp_path / "painted.usda"
    _write_painted_stage(path, with_camera=False)
    recorder = _Recorder()
    VisualizeUSD(path).draw(recorder)  # type: ignore[arg-type]
    assert recorder.meshes["/World/organ"]["color"] == pytest.approx((0.34, 0.0, 0.0))


def test_the_look_of_a_tissue_comes_from_its_omnisurface(tmp_path: Path) -> None:
    """The share of scattered light is kept; the scale is taken as centimetres."""
    path = tmp_path / "painted.usda"
    _write_painted_stage(path, with_camera=False)
    painted, recorder = _Recorder(), _Recorder()
    VisualizeUSD(path).draw(painted)  # type: ignore[arg-type]
    assert painted.meshes["/World/organ"]["tissue"] is None  # only a color

    stage = Usd.Stage.Open(str(path))
    shader = UsdShade.Shader.Get(stage, "/World/Looks/organ/Shader")
    material = UsdShade.Material.Get(stage, "/World/Looks/organ")
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    kinds = Sdf.ValueTypeNames
    for name, value in (
        ("diffuse_reflection_weight", 0.15),
        ("subsurface_weight", 0.2),
        ("subsurface_scale", 0.5),
        ("specular_reflection_weight", 0.6),
        ("specular_reflection_roughness", 0.3),
    ):
        shader.CreateInput(name, kinds.Float).Set(value)
    for name, color in (
        ("subsurface_transmission_color", (0.75, 0.25, 0.125)),
        ("subsurface_scattering_color", (1.0, 0.5, 0.25)),
    ):
        shader.CreateInput(name, kinds.Color3f).Set(Gf.Vec3f(*color))
    stage.GetRootLayer().Save()
    VisualizeUSD(path).draw(recorder)  # type: ignore[arg-type]
    look = recorder.meshes["/World/organ"]["tissue"]
    # 0.2 of the light scatters and 0.15 of the other 0.8 is reflected.
    assert look.scattering == pytest.approx(0.2 / (0.2 + 0.15 * 0.8))
    assert look.scattering_color == (0.75, 0.25, 0.125)
    assert look.depth_m == pytest.approx(0.005)
    assert look.depth_ratios == (1.0, 0.5, 0.25)
    assert (look.specular, look.roughness) == pytest.approx((0.6, 0.3))

    # A material may switch scattering off; its highlights stay.
    switch = shader.CreateInput("enable_diffuse_transmission", kinds.Bool)
    for enabled, scattering in ((True, look.scattering), (False, 0.0)):
        switch.Set(enabled)
        stage.GetRootLayer().Save()
        VisualizeUSD(path).draw(recorder)  # type: ignore[arg-type]
        switched = recorder.meshes["/World/organ"]["tissue"]
        assert switched == replace(look, scattering=scattering)
    # Also when nothing but the highlights is left.
    shader.GetInput("diffuse_reflection_weight").Set(0.0)
    stage.GetRootLayer().Save()
    VisualizeUSD(path).draw(recorder)  # type: ignore[arg-type]
    only_highlights = recorder.meshes["/World/organ"]["tissue"]
    assert only_highlights == replace(look, scattering=0.0)


def test_a_file_without_cameras_gets_a_front_view(tmp_path: Path) -> None:
    """A synthesized front camera looks along +y at the center of the meshes."""
    path = tmp_path / "painted.usda"
    _write_painted_stage(path, with_camera=False)
    visualize = VisualizeUSD(path)
    assert list(visualize.cameras) == ["front"]
    front = visualize.cameras["front"]
    assert front.yaw == pytest.approx(90.0)
    assert front.target is not None


def test_reading_leaves_the_file_unchanged(stage_path: Path) -> None:
    """Opening, playing and drawing never write to the stage."""
    before = hashlib.sha256(stage_path.read_bytes()).hexdigest()
    visualize = VisualizeUSD(stage_path)
    visualize.set_time(1)
    visualize.draw(_Recorder())  # type: ignore[arg-type]
    assert hashlib.sha256(stage_path.read_bytes()).hexdigest() == before


def test_missing_and_empty_files_are_rejected(tmp_path: Path) -> None:
    """A missing file and a stage without meshes raise."""
    with pytest.raises(FileNotFoundError):
        VisualizeUSD(tmp_path / "none.usd")
    empty = tmp_path / "empty.usda"
    stage = Usd.Stage.CreateNew(str(empty))
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="No meshes"):
        VisualizeUSD(empty)


@pytest.fixture
def field_path(tmp_path: Path) -> Path:
    """Two triangles sharing an edge over 3 frames, with values, beside a tetrahedron.

    Per point: ``Stretch`` is ``frame * [0, 1, 2, 3]``, ``Signed`` is
    ``[-1, 0, 1, 2]`` and ``Motion`` is the vector ``(3, 4, 0) * frame``. Per
    face: ``Label`` is ``[1, 5]``. The tetrahedron carries ``Stretch`` ``[9] * 4``.
    """
    path = tmp_path / "fields.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    mesh = UsdGeom.Mesh.Define(stage, "/World/pair")
    mesh.GetFaceVertexCountsAttr().Set([3, 3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    primvars = UsdGeom.PrimvarsAPI(mesh)
    vertex, uniform = UsdGeom.Tokens.vertex, UsdGeom.Tokens.uniform
    stretch = primvars.CreatePrimvar(
        "physio:Stretch", Sdf.ValueTypeNames.FloatArray, vertex
    )
    motion = primvars.CreatePrimvar(
        "physio:Motion", Sdf.ValueTypeNames.Float3Array, vertex
    )
    for frame in range(3):
        time = Usd.TimeCode(frame)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(corners), time)
        stretch.Set([0.0, 1.0 * frame, 2.0 * frame, 3.0 * frame], time)
        motion.Set([Gf.Vec3f(3.0 * frame, 4.0 * frame, 0.0)] * 4, time)
    primvars.CreatePrimvar("physio:Signed", Sdf.ValueTypeNames.FloatArray, vertex).Set(
        [-1.0, 0.0, 1.0, 2.0]
    )
    primvars.CreatePrimvar("physio:Label", Sdf.ValueTypeNames.IntArray, uniform).Set(
        [1, 5]
    )
    primvars.CreatePrimvar(
        "physio:vtkOriginalPointIds", Sdf.ValueTypeNames.IntArray, vertex
    ).Set([0, 1, 2, 3])
    tet = UsdGeom.TetMesh.Define(stage, "/World/tet")
    tet.GetPointsAttr().Set([(2, 0, 0), (3, 0, 0), (2, 1, 0), (2, 0, 1)])
    tet.GetTetVertexIndicesAttr().Set([Gf.Vec4i(0, 1, 2, 3)])
    UsdGeom.PrimvarsAPI(tet).CreatePrimvar(
        "physio:Stretch", Sdf.ValueTypeNames.FloatArray, vertex
    ).Set([9.0] * 4)
    stage.GetRootLayer().Save()
    return path


def _draw(visualize: VisualizeUSD) -> dict[str, dict[str, Any]]:
    recorder = _Recorder()
    visualize.draw(recorder)  # type: ignore[arg-type]
    return recorder.meshes


def test_fields_are_the_numeric_primvars_and_usd_color_is_the_default(
    field_path: Path,
) -> None:
    """Names lose the VTK prefix, vectors add components, bookkeeping ids are left out."""
    visualize = VisualizeUSD(field_path)
    assert list(visualize.fields) == [
        VisualizeUSD.USD_COLOR,
        "Motion",
        "Motion x",
        "Motion y",
        "Motion z",
        "Signed",
        "Stretch",
        "Label",
        "displacement",
        "speed",
        "area strain",
        "max principal strain",
        "min principal strain",
        "mean curvature",
    ]
    assert visualize.fields["displacement"][0] == "displacement (mm)"
    # The tetrahedron does not move, so it offers curvature but no strain.
    assert visualize.surfaces("area strain") == ["/World/pair"]
    assert visualize.surfaces("mean curvature") == ["/World/pair", "/World/tet"]
    assert visualize.field == VisualizeUSD.USD_COLOR
    assert visualize.surfaces("Stretch") == ["/World/pair", "/World/tet"]
    assert visualize.surfaces("Label") == ["/World/pair"]
    meshes = _draw(visualize)
    assert meshes["/World/pair"]["scalars"] is None
    assert meshes["/World/pair"]["color"] == pytest.approx((0.7, 0.7, 0.7))


def test_a_tetrahedral_mesh_shows_its_surface(field_path: Path) -> None:
    """One tetrahedron has four boundary triangles."""
    tet = _draw(VisualizeUSD(field_path))["/World/tet"]
    assert len(tet["points"]) == 4
    assert len(tet["indices"]) == 12


def test_a_field_colors_surfaces_over_the_range_of_all_frames(field_path: Path) -> None:
    """Stretch spans 0 to 9 over both surfaces and all frames; frame 1 is [0, 1, 2, 3]."""
    visualize = VisualizeUSD(field_path)
    visualize.set_field("Stretch")
    visualize.set_time(1)
    assert visualize.display_limits() == pytest.approx((0.0, 9.0))
    assert visualize.colormap_name() == "viridis"
    meshes = _draw(visualize)
    np.testing.assert_allclose(
        meshes["/World/pair"]["scalars"], np.array([0, 1, 2, 3]) / 9.0
    )
    assert meshes["/World/pair"]["colormap"] == "viridis"
    np.testing.assert_allclose(meshes["/World/tet"]["scalars"], 1.0)


def test_one_surface_can_be_colored_while_the_others_keep_their_color(
    field_path: Path,
) -> None:
    """The range then covers that surface only: 0 to 6."""
    visualize = VisualizeUSD(field_path)
    visualize.set_field("Stretch", "/World/pair")
    assert visualize.display_limits() == pytest.approx((0.0, 6.0))
    meshes = _draw(visualize)
    assert meshes["/World/tet"]["scalars"] is None
    assert meshes["/World/pair"]["scalars"] is not None
    with pytest.raises(ValueError, match="no field"):
        visualize.set_field("Label", "/World/tet")
    with pytest.raises(ValueError, match="Unknown field"):
        visualize.set_field("nope")


def test_two_surfaces_can_show_different_values_with_their_own_range_and_colormap(
    field_path: Path,
) -> None:
    visualize = VisualizeUSD(field_path)
    visualize.set_field("Stretch", "/World/tet")
    visualize.set_field("Motion", "/World/pair")
    visualize.set_colormap("turbo", "/World/pair")
    visualize.set_range("manual", 0.0, 20.0, surface="/World/pair")
    assert visualize.look("/World/tet").field == "Stretch"
    assert visualize.look("/World/pair").field == "Motion"
    assert visualize.colored_surfaces() == ["/World/pair", "/World/tet"]
    assert visualize.display_limits("/World/tet") == pytest.approx((9.0, 9.0), abs=1e-5)
    assert visualize.display_limits("/World/pair") == (0.0, 20.0)
    assert visualize.colormap_name("/World/tet") == "viridis"
    visualize.set_time(1)
    meshes = _draw(visualize)
    assert meshes["/World/tet"]["colormap"] == "viridis"
    assert meshes["/World/pair"]["colormap"] == "turbo"
    # The motion is (3, 4, 0) at frame 1: 5 of the 20 at the top of the range.
    np.testing.assert_allclose(meshes["/World/pair"]["scalars"], 0.25, atol=1e-6)
    # Surfaces colored by the same value share its range.
    visualize.set_field("Stretch", "/World/pair")
    assert visualize.display_limits("/World/tet") == pytest.approx((0.0, 9.0))
    # Naming no surface colors every surface that has the value.
    visualize.set_field(VisualizeUSD.USD_COLOR)
    assert visualize.colored_surfaces() == []


def test_range_modes(field_path: Path) -> None:
    """Current frame, percentile and manual ranges of Stretch on the pair."""
    visualize = VisualizeUSD(field_path)
    visualize.set_field("Stretch", "/World/pair")
    visualize.set_time(1)
    visualize.set_range("current frame")
    assert visualize.display_limits() == pytest.approx((0.0, 3.0))
    visualize.set_range("percentile", percentile=75.0)
    values = np.outer(np.arange(3), np.arange(4)).ravel()
    assert visualize.display_limits() == pytest.approx(
        tuple(np.percentile(values, [25.0, 75.0]))
    )
    visualize.set_range("manual", 1.0, 2.0)
    assert visualize.display_limits() == (1.0, 2.0)
    # Values outside the range are not clipped before the viewer colors them.
    np.testing.assert_allclose(
        _draw(visualize)["/World/pair"]["scalars"], [-1, 0, 1, 2]
    )
    for arguments in (("nope",), ("manual",), ("manual", 2.0, 1.0)):
        with pytest.raises(ValueError):
            visualize.set_range(*arguments)
    with pytest.raises(ValueError, match="percentile"):
        visualize.set_range("percentile", percentile=40.0)


def test_a_range_spanning_zero_is_symmetric_with_a_diverging_colormap(
    field_path: Path,
) -> None:
    """Signed spans -1 to 2, shown over -2 to 2 so zero is the middle color."""
    visualize = VisualizeUSD(field_path)
    visualize.set_field("Signed")
    assert visualize.display_limits() == pytest.approx((-2.0, 2.0))
    assert visualize.colormap_name() == "coolwarm"
    np.testing.assert_allclose(
        _draw(visualize)["/World/pair"]["scalars"], [0.25, 0.5, 0.75, 1.0]
    )
    visualize.set_colormap("turbo")
    assert visualize.colormap_name() == "turbo"
    with pytest.raises(ValueError, match="Unknown colormap"):
        visualize.set_colormap("nope")


def test_vector_fields_give_magnitude_and_components(field_path: Path) -> None:
    """Motion is (3, 4, 0) * frame: magnitude 5 * frame, x component 3 * frame."""
    visualize = VisualizeUSD(field_path)
    visualize.set_time(2)
    visualize.set_field("Motion")
    assert visualize.display_limits() == pytest.approx((0.0, 10.0))
    visualize.set_field("Motion x")
    assert visualize.display_limits() == pytest.approx((0.0, 6.0))


def test_a_per_face_field_is_drawn_with_unshared_points(field_path: Path) -> None:
    """Each triangle gets its own points, so the shared edge shows both labels."""
    visualize = VisualizeUSD(field_path)
    visualize.set_field("Label")
    meshes = _draw(visualize)
    faces = meshes["faces/World/pair"]
    assert meshes["/World/pair"]["hidden"]
    assert not faces["hidden"]
    assert len(faces["points"]) == 6
    assert faces["indices"].tolist() == [0, 1, 2, 3, 4, 5]
    np.testing.assert_allclose(faces["scalars"], [0, 0, 0, 1, 1, 1])
    visualize.set_field(VisualizeUSD.USD_COLOR)
    meshes = _draw(visualize)
    assert meshes["faces/World/pair"]["hidden"]
    assert not meshes["/World/pair"]["hidden"]


@pytest.fixture
def moving_path(tmp_path: Path) -> Path:
    """A 1 cm square that, per frame, moves 1 mm along x and stretches 10% along y.

    Three frames at one per second, in centimetres with Z up.
    """
    path = tmp_path / "moving.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.01)
    mesh = UsdGeom.Mesh.Define(stage, "/World/square")
    mesh.GetFaceVertexCountsAttr().Set([3, 3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 2, 3])
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    for frame in range(3):
        moved = corners * [1.0, 1.0 + 0.1 * frame, 1.0] + [0.1 * frame, 0.0, 0.0]
        mesh.GetPointsAttr().Set(
            Vt.Vec3fArray.FromNumpy(moved.astype(np.float32)), Usd.TimeCode(frame)
        )
    stage.GetRootLayer().Save()
    return path


def _shown(visualize: VisualizeUSD) -> Any:
    """Values of the current field on the square, undoing the color normalization."""
    low, high = visualize.display_limits()
    return low + _draw(visualize)["/World/square"]["scalars"] * (high - low)


def test_displacement_and_speed_come_from_the_moving_points(moving_path: Path) -> None:
    """At frame 2 the lower corners moved 2 mm; the upper ones also rose 2 mm."""
    visualize = VisualizeUSD(moving_path)
    visualize.set_time(2)
    visualize.set_field("displacement")
    upper = float(np.hypot(2.0, 2.0))
    np.testing.assert_allclose(_shown(visualize), [2, 2, upper, upper], atol=1e-4)
    assert visualize.display_limits() == pytest.approx((0.0, upper), abs=1e-4)
    visualize.set_reference_frame(1)
    np.testing.assert_allclose(
        _shown(visualize), [1, 1, np.sqrt(2), np.sqrt(2)], atol=1e-4
    )
    visualize.set_field("speed")
    visualize.set_time(1)
    np.testing.assert_allclose(
        _shown(visualize), [1, 1, np.sqrt(2), np.sqrt(2)], atol=1e-4
    )
    with pytest.raises(ValueError, match="reference frame"):
        visualize.set_reference_frame(3)


def test_strain_is_measured_from_the_reference_frame(moving_path: Path) -> None:
    """Stretching y by 1.2 at frame 2: E_yy = (1.44 - 1) / 2 and 20% more area."""
    visualize = VisualizeUSD(moving_path)
    visualize.set_time(2)
    visualize.set_field("max principal strain")
    # Strains default to a percentile range, which a few bad triangles cannot stretch.
    assert visualize.look().range_mode == "percentile"
    visualize.set_range("current frame")
    assert visualize.display_limits() == pytest.approx((0.22, 0.22), abs=1e-4)
    visualize.set_field("min principal strain")
    visualize.set_range("current frame")
    assert visualize.display_limits() == pytest.approx((0.0, 0.0), abs=1e-4)
    visualize.set_field("area strain")
    visualize.set_range("current frame")
    assert visualize.display_limits() == pytest.approx((0.2, 0.2), abs=1e-4)
    visualize.set_reference_frame(2)
    assert visualize.display_limits() == pytest.approx((0.0, 0.0), abs=1e-4)
    visualize.set_field("speed")
    assert visualize.look().range_mode == "all frames"


def test_derived_values_of_a_frame_are_kept_and_given_again(moving_path: Path) -> None:
    """A frame shown again has the very same values, not recomputed ones."""
    visualize = VisualizeUSD(moving_path)
    mesh = visualize.meshes[0]
    first = visualize._field_values(mesh, "area strain", 1)
    visualize._field_values(mesh, "area strain", 0)
    assert set(mesh.derived) == {(1, 0), (0, 0)}
    kept = mesh.derived[(1, 0)]["area strain"]
    np.testing.assert_array_equal(
        visualize._field_values(mesh, "area strain", 1), first
    )
    assert mesh.derived[(1, 0)]["area strain"] is kept
    visualize.set_reference_frame(1)
    again = visualize._field_values(mesh, "area strain", 1)
    np.testing.assert_allclose(again, 0.0, atol=1e-4)


def test_the_ghost_stays_at_the_reference_frame_and_can_be_hidden(
    moving_path: Path,
) -> None:
    """The ghost is the square of frame 0 in metres; switching it off hides it."""
    visualize = VisualizeUSD(moving_path)
    assert visualize.moves()
    visualize.set_time(2)
    assert "ghost/World/square" not in _draw(visualize)
    visualize.set_ghost(True)
    ghost = _draw(visualize)["ghost/World/square"]
    expected = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]) * 0.01
    np.testing.assert_allclose(ghost["points"], expected, atol=1e-7)
    assert ghost["opacity"] == pytest.approx(0.25)
    assert not ghost["hidden"]
    visualize.set_reference_frame(1)
    np.testing.assert_allclose(
        _draw(visualize)["ghost/World/square"]["points"][2], [0.011, 0.011, 0.0]
    )
    visualize.set_ghost(False)
    assert _draw(visualize)["ghost/World/square"]["hidden"]


def test_amplification_scales_the_drawn_displacement_only(moving_path: Path) -> None:
    """Twice the motion from frame 0 to 2 is drawn; the displacement field is unchanged."""
    visualize = VisualizeUSD(moving_path)
    visualize.set_time(2)
    true_points = _draw(visualize)["/World/square"]["points"]
    visualize.set_amplification(2.0)
    reference = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]) * 0.01
    np.testing.assert_allclose(
        _draw(visualize)["/World/square"]["points"],
        reference + 2.0 * (true_points - reference),
        atol=1e-7,
    )
    visualize.set_field("displacement")
    assert visualize.display_limits()[1] == pytest.approx(np.hypot(2.0, 2.0), abs=1e-4)
    visualize.set_amplification(0.0)
    np.testing.assert_allclose(
        _draw(visualize)["/World/square"]["points"], reference, atol=1e-7
    )
    with pytest.raises(ValueError, match="amplification"):
        visualize.set_amplification(-1.0)


def test_displacement_arrows_run_from_the_reference_to_the_drawn_points(
    moving_path: Path,
) -> None:
    """Up to ``count`` arrows per surface, following the amplification."""
    visualize = VisualizeUSD(moving_path)
    visualize.set_time(2)
    visualize.set_displacement_arrows(True, count=2)
    recorder = _Recorder()
    visualize.draw(recorder)  # type: ignore[arg-type]
    arrows = recorder.arrows["arrows/World/square"]
    points = recorder.meshes["/World/square"]["points"]
    reference = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]) * 0.01
    np.testing.assert_allclose(arrows["starts"], reference[[0, 3]], atol=1e-7)
    np.testing.assert_allclose(arrows["ends"], points[[0, 3]], atol=1e-7)
    visualize.set_displacement_arrows(False)
    visualize.draw(recorder)  # type: ignore[arg-type]
    assert recorder.arrows["arrows/World/square"]["hidden"]
    with pytest.raises(ValueError, match="count"):
        visualize.set_displacement_arrows(True, count=0)


def test_a_ray_probes_the_nearest_corner_of_the_triangle_it_hits(
    field_path: Path,
) -> None:
    """Straight down at (0.9, 0.1) hits triangle 0 of the pair nearest point 1."""
    visualize = VisualizeUSD(field_path)
    down = np.array([0.0, 0.0, -1.0])
    assert visualize.probe_values() is None
    assert not visualize.pick(np.array([5.0, 5.0, 3.0]), down)
    # Through getattr, so that mypy does not take the probe to stay ``None``.
    assert getattr(visualize, "probe") is None  # noqa: B009
    assert visualize.pick(np.array([0.9, 0.1, 3.0]), down)
    assert visualize.probe == ("/World/pair", 1, 0)
    # Hits outside the allowed part of the ray are ignored and keep the probe.
    assert not visualize.pick(np.array([0.1, 0.9, 3.0]), down, start=3.5)
    assert not visualize.pick(np.array([0.1, 0.9, 3.0]), down, reach=2.5)
    assert visualize.probe == ("/World/pair", 1, 0)
    assert visualize.pick(np.array([0.1, 0.9, 3.0]), down)
    assert visualize.probe == ("/World/pair", 3, 1)
    # The tetrahedron is hit on its nearest face, not the far one.
    assert visualize.pick(np.array([2.1, 0.1, 3.0]), down)
    assert visualize.probe is not None and visualize.probe[0] == "/World/tet"
    # From below, the single-sided pair shows its back, which is not drawn
    # unless both sides are (a cutting plane, or ViewerRTX).
    up = np.array([0.0, 0.0, 1.0])
    assert not visualize.pick(np.array([0.9, 0.1, -3.0]), up)
    assert visualize.pick(np.array([0.9, 0.1, -3.0]), up, both_sides=True)
    assert visualize.probe == ("/World/pair", 1, 0)


def _probe_values(visualize: VisualizeUSD) -> np.ndarray:
    """The values at the probe, which must be set and have a field."""
    values = visualize.probe_values()
    assert values is not None
    return values


def test_probe_values_are_the_field_at_the_probe_over_all_frames(
    field_path: Path,
) -> None:
    """Stretch at point 1 is the frame number; Label is that of the hit face."""
    visualize = VisualizeUSD(field_path)
    down = np.array([0.0, 0.0, -1.0])
    visualize.pick(np.array([0.9, 0.1, 3.0]), down)
    assert visualize.probe_values() is None  # USD color has no values.
    visualize.set_field("Stretch")
    np.testing.assert_allclose(_probe_values(visualize), [0.0, 1.0, 2.0])
    visualize.set_field("Label")
    np.testing.assert_allclose(_probe_values(visualize), [1.0, 1.0, 1.0])
    visualize.pick(np.array([0.1, 0.9, 3.0]), down)
    np.testing.assert_allclose(_probe_values(visualize), [5.0, 5.0, 5.0])
    recorder = _Recorder()
    visualize.draw(recorder)  # type: ignore[arg-type]
    np.testing.assert_allclose(recorder.points["probe"]["points"], [[0.0, 1.0, 0.0]])
    visualize.clear_probe()
    visualize.draw(recorder)  # type: ignore[arg-type]
    assert recorder.points["probe"]["hidden"]
    assert visualize.probe_values() is None


def test_the_probe_follows_the_amplified_surface(moving_path: Path) -> None:
    """With the motion doubled, the far edge of the square is where a ray finds it."""
    visualize = VisualizeUSD(moving_path)
    visualize.set_time(2)
    visualize.set_amplification(2.0)
    down = np.array([0.0, 0.0, -1.0])
    # True far edge at frame 2: y = 1.2 cm; drawn at 1.4 cm.
    assert visualize.pick(np.array([0.006, 0.0135, 1.0]), down)
    visualize.set_amplification(1.0)
    visualize.clear_probe()
    assert not visualize.pick(np.array([0.006, 0.0135, 1.0]), down)


def test_opacity_overrides_the_usd_opacity_and_zero_hides(stage_path: Path) -> None:
    """The quad's USD opacity is 0.5; the triangle has none."""
    visualize = VisualizeUSD(stage_path)
    meshes = _draw(visualize)
    assert meshes["/World/quad"]["opacity"] == 0.5
    assert meshes["/World/tri"]["opacity"] is None
    visualize.set_opacity(0.2)
    meshes = _draw(visualize)
    assert meshes["/World/quad"]["opacity"] == meshes["/World/tri"]["opacity"] == 0.2
    assert not meshes["/World/quad"]["hidden"]
    visualize.set_opacity(0.0)
    assert all(mesh["hidden"] for mesh in _draw(visualize).values())
    visualize.set_opacity(None)
    meshes = _draw(visualize)
    assert (
        meshes["/World/quad"]["opacity"] == 0.5 and not meshes["/World/quad"]["hidden"]
    )
    with pytest.raises(ValueError):
        visualize.set_opacity(1.5)


def test_one_surface_can_be_hidden_or_given_its_own_opacity(stage_path: Path) -> None:
    visualize = VisualizeUSD(stage_path)
    assert visualize.surfaces() == ["/World/quad", "/World/tri"]
    assert (visualize.shown_opacity("/World/quad"), visualize.shown_opacity()) == (
        0.5,
        0.5,
    )
    assert visualize.shown_opacity("/World/tri") == 1.0
    visualize.set_opacity(0.3, "/World/tri")
    visualize.set_visible(False, "/World/quad")
    meshes = _draw(visualize)
    assert meshes["/World/tri"]["opacity"] == 0.3 and not meshes["/World/tri"]["hidden"]
    assert meshes["/World/quad"]["opacity"] == 0.5 and meshes["/World/quad"]["hidden"]
    assert visualize.is_visible() and not visualize.is_visible("/World/quad")
    visualize.set_visible(False)
    assert not visualize.is_visible()
    assert all(mesh["hidden"] for mesh in _draw(visualize).values())
    with pytest.raises(ValueError):
        visualize.set_visible(True, "/World/none")


def test_a_hidden_surface_is_not_probed_and_shows_no_field(field_path: Path) -> None:
    visualize = VisualizeUSD(field_path)
    assert visualize.colored_surfaces() == []
    visualize.set_field("Stretch")
    assert visualize.colored_surfaces() == visualize.surfaces("Stretch")
    visualize.set_visible(False)
    assert visualize.colored_surfaces() == []
    lower, upper = visualize.bounds()
    origin = (lower + upper) / 2.0 + np.array([0.0, 0.0, 10.0])
    assert not visualize.pick(origin, np.array([0.0, 0.0, -1.0]))


def test_time_sampled_values_on_still_points_give_frames(tmp_path: Path) -> None:
    """A pressure that changes on points that do not is played too."""
    path = tmp_path / "still.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    mesh.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    pressure = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "pressure", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
    )
    for frame in range(3):
        pressure.Set([float(frame)] * 3, Usd.TimeCode(frame))
    stage.GetRootLayer().Save()
    visualize = VisualizeUSD(path)
    np.testing.assert_array_equal(visualize.times, [0.0, 1.0, 2.0])
    visualize.set_field("pressure")
    assert visualize.display_limits() == (0.0, 2.0)
    visualize.set_time(2)
    np.testing.assert_array_equal(_draw(visualize)["/wall"]["scalars"], [1.0] * 3)


def test_faces_that_change_over_time_are_read_at_each_frame(tmp_path: Path) -> None:
    """A triangle becomes a square: each frame is drawn with its own faces,
    and nothing that needs the same points in every frame is offered."""
    path = tmp_path / "varying.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    square = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    frames = (([3], [0, 1, 2], square[:3]), ([3, 3], [0, 1, 2, 0, 2, 3], square))
    for frame, (counts, corners, points) in enumerate(frames):
        time = Usd.TimeCode(frame)
        mesh.GetFaceVertexCountsAttr().Set(counts, time)
        mesh.GetFaceVertexIndicesAttr().Set(corners, time)
        mesh.GetPointsAttr().Set(points, time)
    stage.GetRootLayer().Save()
    visualize = VisualizeUSD(path)
    assert list(visualize.fields) == [VisualizeUSD.USD_COLOR]
    drawn = _draw(visualize)["/wall"]
    assert (len(drawn["points"]), len(drawn["indices"])) == (3, 3)
    visualize.set_time(1)
    drawn = _draw(visualize)["/wall"]
    assert (len(drawn["points"]), len(drawn["indices"])) == (4, 6)
    assert visualize.pick(np.array([0.5, 0.4, 3.0]), np.array([0.0, 0.0, -1.0])) is None

    # Faces that change on points that do not give frames too.
    still = Usd.Stage.Open(str(path))
    points = UsdGeom.Mesh(still.GetPrimAtPath("/wall")).GetPointsAttr()
    points.Clear()
    points.Set(square)
    still.GetRootLayer().Export(str(tmp_path / "still.usda"))
    np.testing.assert_array_equal(
        VisualizeUSD(tmp_path / "still.usda").times, [0.0, 1.0]
    )


def test_faces_repeated_at_every_time_do_not_stop_the_motion(tmp_path: Path) -> None:
    """Some exporters write the same faces at each time."""
    path = tmp_path / "repeated.usda"
    stage = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    for frame in range(3):
        time = Usd.TimeCode(frame)
        mesh.GetFaceVertexCountsAttr().Set([3], time)
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2], time)
        mesh.GetPointsAttr().Set([(0, 0, 0), (1 + frame, 0, 0), (0, 1, 0)], time)
    stage.GetRootLayer().Save()
    visualize = VisualizeUSD(path)
    assert visualize.moves()
    assert visualize.surfaces("displacement") == ["/wall"]
    assert visualize.surfaces("max principal strain") == ["/wall"]


def test_faces_that_change_by_their_counts_alone_are_read_at_each_frame(
    tmp_path: Path,
) -> None:
    """The same six corners are two triangles, then one hexagon."""
    path = tmp_path / "counts.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    mesh.GetPointsAttr().Set(
        [(0, 0, 0), (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 2, 0), (-1, 1, 0)]
    )
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3, 4, 5])
    mesh.GetFaceVertexCountsAttr().Set([3, 3], Usd.TimeCode(0))
    mesh.GetFaceVertexCountsAttr().Set([6], Usd.TimeCode(1))
    stage.GetRootLayer().Save()
    visualize = VisualizeUSD(path)
    assert len(_draw(visualize)["/wall"]["indices"]) == 6
    visualize.set_time(1)
    assert len(_draw(visualize)["/wall"]["indices"]) == 12


def test_a_frame_without_faces_is_drawn_empty_over_the_range_of_all_frames(
    tmp_path: Path,
) -> None:
    """The range of the shown frame has no values to span there."""
    path = tmp_path / "emptied.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    load = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "load", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform
    )
    square = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    frames: tuple[tuple[Any, ...], ...] = (
        ([3, 3], [0, 1, 2, 0, 2, 3], square, [1.0, 3.0]),
        ([], [], [], []),
    )
    for frame, (counts, corners, points, values) in enumerate(frames):
        time = Usd.TimeCode(frame)
        mesh.GetFaceVertexCountsAttr().Set(counts, time)
        mesh.GetFaceVertexIndicesAttr().Set(corners, time)
        mesh.GetPointsAttr().Set(points, time)
        load.Set(values, time)
    stage.GetRootLayer().Save()
    visualize = VisualizeUSD(path)
    visualize.set_field("load")
    visualize.set_range("current frame")
    assert visualize.display_limits() == (1.0, 3.0)
    visualize.set_time(1)
    assert visualize.display_limits() == (1.0, 3.0)
    assert all(len(mesh["indices"]) == 0 for mesh in _draw(visualize).values())


def test_stress_is_a_field_and_texture_coordinates_are_not(tmp_path: Path) -> None:
    """``st`` is skipped by its whole name, not as a part of ``stress``."""
    path = tmp_path / "stress.usda"
    stage = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    mesh.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    primvars = UsdGeom.PrimvarsAPI(mesh)
    vertex = UsdGeom.Tokens.vertex
    primvars.CreatePrimvar(
        "physio:von_mises_stress", Sdf.ValueTypeNames.FloatArray, vertex
    ).Set([1.0, 2.0, 3.0])
    primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, vertex).Set(
        [(0, 0), (1, 0), (0, 1)]
    )
    stage.GetRootLayer().Save()
    assert list(VisualizeUSD(path).fields) == [
        VisualizeUSD.USD_COLOR,
        "von_mises_stress",
        "mean curvature",
    ]


def test_a_retired_file_is_hidden_without_being_read(field_path: Path) -> None:
    """The file may have been rewritten without a surface that was drawn."""
    visualize = VisualizeUSD(field_path)
    visualize.set_field("Label", "/World/pair")
    recorder = _Recorder()
    visualize.draw(recorder)  # type: ignore[arg-type]
    drawn = set(recorder.meshes)
    assert not recorder.meshes["faces/World/pair"]["hidden"]
    visualize.stage.RemovePrim("/World/pair")
    visualize.retire()
    visualize.draw(recorder)  # type: ignore[arg-type]
    assert set(recorder.meshes) == drawn
    assert all(mesh["hidden"] for mesh in recorder.meshes.values())


def test_the_probe_marker_is_hidden_with_its_surface(field_path: Path) -> None:
    visualize = VisualizeUSD(field_path)
    distance = visualize.pick(np.array([0.9, 0.1, 3.0]), np.array([0.0, 0.0, -1.0]))
    assert distance == pytest.approx(3.0)
    recorder = _Recorder()
    visualize.draw(recorder)  # type: ignore[arg-type]
    assert not recorder.points["probe"]["hidden"]
    visualize.set_opacity(0.0, "/World/pair")
    visualize.draw(recorder)  # type: ignore[arg-type]
    assert recorder.points["probe"]["hidden"]
    visualize.set_opacity(None, "/World/pair")
    visualize.draw(recorder)  # type: ignore[arg-type]
    assert not recorder.points["probe"]["hidden"]


@pytest.mark.parametrize("faces_change", [True, False])
def test_a_file_that_starts_empty_is_shown_from_its_first_points(
    tmp_path: Path, faces_change: bool
) -> None:
    """The camera, the box and the offered values come from the first frame
    that has a mesh, whether the faces or the points alone start empty."""
    path = tmp_path / "appears.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    primvars = UsdGeom.PrimvarsAPI(mesh)
    floats = Sdf.ValueTypeNames.FloatArray
    load = primvars.CreatePrimvar("load", floats, UsdGeom.Tokens.uniform)
    heat = primvars.CreatePrimvar("heat", floats, UsdGeom.Tokens.vertex)
    counts, corners = [3, 3], [0, 1, 2, 0, 2, 3]
    square = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)]
    if not faces_change:
        mesh.GetFaceVertexCountsAttr().Set(counts)
        mesh.GetFaceVertexIndicesAttr().Set(corners)
    for frame, shown in enumerate((False, True, True, False)):
        time = Usd.TimeCode(frame)
        if faces_change:
            mesh.GetFaceVertexCountsAttr().Set(counts if shown else [], time)
            mesh.GetFaceVertexIndicesAttr().Set(corners if shown else [], time)
        mesh.GetPointsAttr().Set(square if shown else [], time)
        load.Set([1.0, 3.0] if shown else [], time)
        heat.Set([0.0, 1.0, 2.0, 4.0] if shown else [], time)
    stage.GetRootLayer().Save()
    visualize = VisualizeUSD(path)
    lower, upper = visualize.bounds()
    np.testing.assert_allclose((lower, upper), [(0, 0, 0), (2, 1, 0)])
    assert visualize.cameras["front"].target == pytest.approx((1.0, 0.5, 0.0))
    assert list(visualize.fields) == [VisualizeUSD.USD_COLOR, "heat", "load"]
    for field, drawn, limits in (
        ("load", "faces/wall", (1.0, 3.0)),
        ("heat", "/wall", (0.0, 4.0)),
    ):
        visualize.set_field(field)
        assert visualize.display_limits() == limits
        for frame, triangles in enumerate((0, 2, 2, 0)):
            visualize.set_time(frame)
            assert len(_draw(visualize)[drawn]["indices"]) == 3 * triangles


def test_a_file_without_points_in_any_frame_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "nothing.usda"
    stage = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    mesh.GetFaceVertexCountsAttr().Set([])
    mesh.GetFaceVertexIndicesAttr().Set([])
    mesh.GetPointsAttr().Set([])
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="has points"):
        VisualizeUSD(path)


def test_values_of_the_surface_are_not_offered_by_a_mesh_without_faces(
    tmp_path: Path,
) -> None:
    """An empty mesh beside a moving one does not stop its values and motion."""
    path = tmp_path / "beside.usda"
    stage = Usd.Stage.CreateNew(str(path))
    wall = UsdGeom.Mesh.Define(stage, "/wall")
    wall.GetFaceVertexCountsAttr().Set([3])
    wall.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    empty = UsdGeom.Mesh.Define(stage, "/empty")
    empty.GetFaceVertexCountsAttr().Set([])
    empty.GetFaceVertexIndicesAttr().Set([])
    for frame in range(2):
        corners = [(0, 0, 0), (1 + frame, 0, 0), (0, 1, 0)]
        wall.GetPointsAttr().Set(corners, Usd.TimeCode(frame))
        empty.GetPointsAttr().Set([], Usd.TimeCode(frame))
    stage.GetRootLayer().Save()
    visualize = VisualizeUSD(path)
    visualize.set_time(1)
    visualize.set_ghost(True)
    visualize.set_displacement_arrows(True)
    for field in ("mean curvature", "displacement", "max principal strain"):
        assert visualize.surfaces(field) == ["/wall"]
        visualize.set_field(field)
        assert _draw(visualize)["/wall"]["scalars"] is not None


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("orientation", ["rightHanded", "leftHanded"])
@pytest.mark.parametrize("tetrahedral", [False, True])
def test_the_outside_follows_the_orientation_and_a_mirroring_transform(
    tmp_path: Path, tetrahedral: bool, orientation: str, mirrored: bool
) -> None:
    """A single-sided tetrahedron is hit on its near face and bulges outward."""
    path = tmp_path / "solid.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    left = orientation == "leftHanded"
    solid: Any
    if tetrahedral:
        solid = UsdGeom.TetMesh.Define(stage, "/solid")
        corners = (0, 2, 1, 3) if left else (0, 1, 2, 3)
        solid.GetTetVertexIndicesAttr().Set([Gf.Vec4i(*corners)])
    else:
        solid = UsdGeom.Mesh.Define(stage, "/solid")
        faces = np.array([[0, 1, 3], [0, 2, 1], [0, 3, 2], [1, 2, 3]])
        solid.GetFaceVertexCountsAttr().Set([3] * 4)
        solid.GetFaceVertexIndicesAttr().Set(
            (faces[:, ::-1] if left else faces).ravel().tolist()
        )
    solid.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    solid.CreateOrientationAttr(orientation)
    side = -1.0 if mirrored else 1.0
    solid.AddScaleOp().Set(Gf.Vec3f(side, 1.0, 1.0))
    stage.GetRootLayer().Save()
    visualize = VisualizeUSD(path)
    visualize.set_field("mean curvature")
    # The near face is at z = 0.8 there; inside out, the far one at 0 is hit.
    distance = visualize.pick(
        np.array([0.1 * side, 0.1, 3.0]), np.array([0.0, 0.0, -1.0])
    )
    assert distance == pytest.approx(2.2, abs=1e-5)
    assert _probe_values(visualize)[0] > 0


def _curves_stage(path: Path, points: Any, counts: list[int], widths: list[float],
                  interpolation: str, wrap: str = "nonperiodic") -> Path:  # fmt: skip
    """Write a triangle and linear curves; ``points`` is per time code, or one."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    mesh = UsdGeom.Mesh.Define(stage, "/M")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    curves = UsdGeom.BasisCurves.Define(stage, "/C")
    curves.CreateTypeAttr("linear")
    curves.CreateWrapAttr(wrap)
    if isinstance(points, dict):
        for time, value in points.items():
            curves.CreatePointsAttr().Set(value, time)
            curves.CreateCurveVertexCountsAttr().Set(counts if value else [], time)
    elif points is not None:
        curves.CreatePointsAttr(points)
        curves.CreateCurveVertexCountsAttr(counts)
    curves.CreateWidthsAttr(widths)
    curves.SetWidthsInterpolation(interpolation)
    stage.Save()
    return path


def test_curves_with_a_width_each_are_drawn_as_separate_tubes(tmp_path: Path) -> None:
    line = [(0, 0, 0), (1, 0, 0), (0, 5, 0), (0, 5, 1), (0, 5, 3)]
    path = _curves_stage(tmp_path / "c.usda", line, [2, 3], [0.2, 0.6], "uniform")
    layer = VisualizeUSD(path)
    curves = next(mesh for mesh in layer.meshes if mesh.name == "/C")
    rings = curves.points.Get(Usd.TimeCode(0)).reshape(5, -1, 3)
    distances = np.linalg.norm(rings - np.array(line)[:, None], axis=2)
    np.testing.assert_allclose(distances[:2], 0.1, atol=1e-6)
    np.testing.assert_allclose(distances[2:], 0.3, atol=1e-6)
    # One segment, then two: no triangle joins the curves.
    triangles = curves.triangles.reshape(-1, 3) // rings.shape[1]
    assert len(triangles) == 3 * 2 * rings.shape[1]
    assert not ((triangles.min(axis=1) < 2) & (triangles.max(axis=1) >= 2)).any()


@pytest.mark.parametrize(
    ("points", "counts", "drawn"),
    [
        ([(0, 0, 0)], [1], True),
        ([(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)], [5], True),
        ([(0, 0, 0), (1, 0, 0), (0, 0, 0)], [3], True),
        ([], [], True),
        ({0.0: [(0, 0, 0), (1, 0, 0)], 1.0: []}, [2], True),
        (None, [], False),
    ],
    ids=["one point", "repeated points", "reversal", "empty", "empty later", "unset"],
)
def test_degenerate_curves_leave_the_rest_of_the_file_shown(
    tmp_path: Path, points: Any, counts: list[int], drawn: bool
) -> None:
    path = _curves_stage(tmp_path / "c.usda", points, counts, [0.1], "constant")
    layer = VisualizeUSD(path)
    assert [mesh.name for mesh in layer.meshes] == ["/M", "/C"][: 1 + drawn]
    recorder = _Recorder()
    for frame in range(layer.frame_count):
        layer.set_time(frame)
        layer.draw(recorder)  # type: ignore[arg-type]
        assert np.isfinite(layer.bounds()).all()
    for mesh in layer.meshes:
        for time in layer.timecodes:
            assert np.isfinite(np.asarray(mesh.points.Get(Usd.TimeCode(time)))).all()


def test_closed_curves_are_not_drawn(tmp_path: Path) -> None:
    square = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    path = _curves_stage(
        tmp_path / "c.usda", square, [4], [0.1], "constant", wrap="periodic"
    )
    assert [mesh.name for mesh in VisualizeUSD(path).meshes] == ["/M"]
