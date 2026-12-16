"""Tests of VisualizeUSD on a small time-sampled stage written by the test."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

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
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 50.0))
    stage.GetRootLayer().Save()
    return path


class _Recorder:
    """A DrawTarget that keeps the arguments of each mesh call."""

    def __init__(self) -> None:
        self.meshes: dict[str, dict[str, Any]] = {}

    def log_mesh(
        self,
        name: str,
        points: Any,
        indices: Any,
        *,
        scalars: Optional[Any] = None,
        colormap: Optional[str] = None,
        color: Optional[tuple[float, float, float]] = None,
        opacity: Optional[float] = None,
        dynamic: bool = False,
        hidden: bool = False,
        backface_culling: bool = True,
    ) -> None:
        self.meshes[name] = {
            "points": points.numpy(),
            "indices": indices.numpy(),
            "color": color,
            "opacity": opacity,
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
