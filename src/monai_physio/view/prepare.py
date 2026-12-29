"""Compile what the viewer runs on the GPU, so that opening a file need not.

Warp compiles a kernel when it is first launched, which takes seconds, and keeps
the result on disk for the next time. :func:`prepare` draws a small scene
offscreen in each way the viewer can draw one.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from ..usd_schema import FIELD_PREFIX, write_attributes
from .process_usd_source import ProcessUSDSource
from .viewer_newton import ViewerNewton
from .visualize_flow_usd import VisualizeFlowUSD
from .visualize_usd import VisualizeUSD


def _write_scene(path: Path) -> None:
    """Write a moving tetrahedron, as a surface and as a flow field, and an image."""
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
    lumen = UsdGeom.TetMesh.Define(stage, "/World/lumen")
    lumen.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(corners))
    lumen.GetTetVertexIndicesAttr().Set(
        Vt.Vec4iArray.FromNumpy(np.array([[0, 1, 2, 3]], np.int32))
    )
    velocity = UsdGeom.PrimvarsAPI(lumen).CreatePrimvar(
        f"{FIELD_PREFIX}velocity",
        Sdf.ValueTypeNames.Vector3fArray,
        UsdGeom.Tokens.vertex,
    )
    velocity.Set(Vt.Vec3fArray.FromNumpy(corners + 1.0))
    write_attributes(
        stage.DefinePrim("/World/image", "Xform"),
        "PhysioImageAPI",
        {"dimensions": Gf.Vec3i(2), "voxels": Vt.IntArray(range(8))},
    )
    stage.GetRootLayer().Save()


def prepare() -> None:
    """Draw a small scene offscreen in each way the viewer can draw one."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "scene.usdc"
        _write_scene(path)
        source = ProcessUSDSource(path)
        viewer = ViewerNewton(source.layers(), headless=True)
        viewer.source = source
        try:
            viewer.run(frames=1)
            viewer.cutting_plane.enabled = True
            for layer in viewer.layers:
                if isinstance(layer, VisualizeUSD):
                    for field in layer.fields:
                        layer.set_field(field)
                        viewer.run(frames=1)
                elif isinstance(layer, VisualizeFlowUSD):
                    layer.set_cut_face(layer.cut_fields[0])
                    for mode in layer.MODES:
                        layer.set_mode(mode)
                        viewer.run(frames=1)
            viewer.pixels()
        finally:
            viewer.close()
