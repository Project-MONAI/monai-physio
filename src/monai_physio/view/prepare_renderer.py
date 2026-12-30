"""Compile what the viewer runs on the GPU, so that opening a file need not.

Warp compiles a kernel when it is first launched, which takes seconds, and keeps
the result on disk for the next time. The RTX renderer does the same with its
shaders, which takes minutes. :func:`prepare_renderer` draws a small scene
offscreen in each way the viewer can draw one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

from ..usd_schema import FIELD_PREFIX, write_attributes
from .process_usd_source import ProcessUSDSource
from .viewer_newton import ViewerNewton
from .visualize_flow_usd import VisualizeFlowUSD
from .visualize_usd import VisualizeUSD


def _write_scene(path: Path) -> None:
    """Write a moving tetrahedron, as a surface and as a flow field, a flow field on
    a grid, and an image."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    surface = UsdGeom.Mesh.Define(stage, "/World/surface")
    surface.GetFaceVertexCountsAttr().Set([3, 3, 3, 3])
    surface.GetFaceVertexIndicesAttr().Set([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
    for frame in range(2):
        surface.GetPointsAttr().Set(
            Vt.Vec3fArray.FromNumpy(corners * (1.0 + frame)), frame
        )
    # RTX draws a surface with this material by another shader than one without.
    material = UsdShade.Material.Define(stage, "/World/tissue")
    shader = UsdShade.Shader.Define(stage, "/World/tissue/shader")
    kinds = Sdf.ValueTypeNames
    for name, kind, value in (
        ("diffuse_reflection_weight", kinds.Float, 0.2),
        ("subsurface_weight", kinds.Float, 0.2),
        ("subsurface_transmission_color", kinds.Color3f, Gf.Vec3f(0.8, 0.3, 0.2)),
        ("subsurface_scale", kinds.Float, 0.5),
        ("subsurface_scattering_color", kinds.Color3f, Gf.Vec3f(1.0, 0.5, 0.25)),
        ("specular_reflection_weight", kinds.Float, 0.5),
        ("specular_reflection_roughness", kinds.Float, 0.5),
    ):
        shader.CreateInput(name, kind).Set(value)
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    UsdShade.MaterialBindingAPI.Apply(surface.GetPrim()).Bind(material)
    lumen = UsdGeom.TetMesh.Define(stage, "/World/lumen")
    lumen.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(corners))
    lumen.GetTetVertexIndicesAttr().Set(
        Vt.Vec4iArray.FromNumpy(np.array([[0, 1, 2, 3]], np.int32))
    )
    grid = stage.DefinePrim("/World/grid", "Xform")
    write_attributes(grid, "PhysioGridAPI", {"dimensions": Gf.Vec3i(2)})
    for prim, count in ((lumen.GetPrim(), 4), (grid, 8)):
        velocity = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
            f"{FIELD_PREFIX}velocity",
            Sdf.ValueTypeNames.Vector3fArray,
            UsdGeom.Tokens.vertex,
        )
        velocity.Set(Vt.Vec3fArray(count, Gf.Vec3f(1.0)))
    write_attributes(
        stage.DefinePrim("/World/image", "Xform"),
        "PhysioImageAPI",
        {"dimensions": Gf.Vec3i(2), "voxels": Vt.IntArray(range(8))},
    )
    stage.GetRootLayer().Save()


def prepare_renderer(renderer: str) -> None:
    """Draw a small scene offscreen in each way the viewer can draw one.

    Args:
        renderer: ``"gl"`` or ``"rtx"``. Prepare each in a process of its own: the
            graphics driver saves the shaders of RTX where RTX later looks for them
            only if the process has not used OpenGL before.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "scene.usdc"
        _write_scene(path)
        source = ProcessUSDSource(path)
        viewer = ViewerNewton(source.layers(), renderer=renderer, headless=True)
        viewer.source = source
        try:
            viewer.run(frames=1)
            viewer.cutting_plane.enabled = True
            for layer in viewer.layers:
                if isinstance(layer, VisualizeUSD):
                    # The viewer starts with a translucent wall around a flow, which
                    # is not drawn as tissue. RTX draws a new material a frame late.
                    layer.set_opacity(None)
                    viewer.run(frames=3)
                    for field in layer.fields:
                        layer.set_field(field)
                        viewer.run(frames=1)
                elif isinstance(layer, VisualizeFlowUSD):
                    layer.set_cut_face(next(iter(layer.cut_fields), ""))
                    for mode in layer.modes:
                        layer.set_mode(mode)
                        viewer.run(frames=1)
            viewer.pixels()
        finally:
            viewer.close()
