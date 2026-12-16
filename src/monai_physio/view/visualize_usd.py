"""Play the time-sampled meshes of a USD file written by the exporters.

:class:`VisualizeUSD` reads a stage with usd-core and never writes to it. Its
time axis is the union of the time samples of the meshes' points; each frame
sends the meshes, in world space and metres, to a viewer. Color is the first
``displayColor`` value, else the base color of the bound material; opacity is
the first ``displayOpacity`` value. USD cameras are offered as named
viewpoints, or a ``front`` view when the file has none.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import warp as wp
from numpy.typing import NDArray
from pxr import Gf, Usd, UsdGeom, UsdShade

from .visualize_base import Camera, DrawTarget, VisualizeBase

_DEFAULT_COLOR = (0.7, 0.7, 0.7)


class _Mesh:
    """One triangulated mesh prim and what is constant over time."""

    def __init__(self, prim: Usd.Prim) -> None:
        mesh = UsdGeom.Mesh(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        self.prim = prim
        self.name = str(prim.GetPath())
        self.points = mesh.GetPointsAttr()
        self.triangles: NDArray[np.int32] = _triangulate(counts, indices)
        self.indices = wp.array(self.triangles, dtype=wp.int32)
        colors = mesh.GetDisplayColorAttr().Get()
        self.color = (
            (float(colors[0][0]), float(colors[0][1]), float(colors[0][2]))
            if colors is not None and len(colors)
            else _material_color(prim) or _DEFAULT_COLOR
        )
        opacities = mesh.GetDisplayOpacityAttr().Get()
        self.opacity = (
            float(opacities[0]) if opacities is not None and len(opacities) else None
        )


#: Shader inputs holding a base color, most specific first: OmniSurface, then
#: UsdPreviewSurface. The exporters author the real tissue color on OmniSurface
#: and leave the UsdPreviewSurface fallback grey.
_COLOR_INPUTS = ("diffuse_reflection_color", "diffuse_color_constant", "diffuseColor")


def _material_color(prim: Usd.Prim) -> Optional[tuple[float, float, float]]:
    """Return the base color of the material bound to a prim, or ``None``."""
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not material:
        return None
    shaders = [
        UsdShade.Shader(child)
        for child in Usd.PrimRange(material.GetPrim())
        if child.IsA(UsdShade.Shader)
    ]
    for name in _COLOR_INPUTS:
        for shader in shaders:
            attribute = shader.GetInput(name)
            value = attribute.Get() if attribute else None
            if value is not None:
                return (float(value[0]), float(value[1]), float(value[2]))
    return None


def _triangulate(
    counts: NDArray[np.int64], indices: NDArray[np.int32]
) -> NDArray[np.int32]:
    """Fan-triangulate polygons; triangles pass through unchanged."""
    if np.all(counts == 3):
        return indices
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    triangles: list[int] = []
    for start, count in zip(starts, counts):
        for k in range(1, count - 1):
            triangles.extend(
                (indices[start], indices[start + k], indices[start + k + 1])
            )
    return np.asarray(triangles, dtype=np.int32)


class VisualizeUSD(VisualizeBase):
    """Play the meshes and cameras of a time-sampled USD stage."""

    def __init__(self, path: Path, *, loop: bool = True) -> None:
        """Open the stage and index its meshes, cameras and time samples.

        Args:
            path: A ``.usd``, ``.usda`` or ``.usdc`` file.
            loop: Wrap around after the last frame while playing.
        """
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.stage = Usd.Stage.Open(str(path))
        if self.stage is None:
            raise ValueError(f"Cannot open USD stage: {path}")
        self.meshes = [
            _Mesh(prim)
            for prim in self.stage.Traverse()
            if prim.IsA(UsdGeom.Mesh)
            and UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.default_
        ]
        if not self.meshes:
            raise ValueError(f"No meshes in {path}")
        samples = sorted(
            {t for mesh in self.meshes for t in mesh.points.GetTimeSamples()}
        )
        self.timecodes: list[float] = samples or [self.stage.GetStartTimeCode()]
        rate = self.stage.GetTimeCodesPerSecond() or 24.0
        super().__init__(np.asarray(self.timecodes, dtype=np.float64) / rate, loop=loop)
        self.up_axis = UsdGeom.GetStageUpAxis(self.stage)
        self.scale = UsdGeom.GetStageMetersPerUnit(self.stage) or 1.0
        self._add_cameras()

    def _to_world(self, vectors: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert stage vectors to metres, Z up."""
        scaled = vectors * self.scale
        if self.up_axis == UsdGeom.Tokens.y:
            return np.stack([scaled[:, 0], -scaled[:, 2], scaled[:, 1]], axis=1)
        return scaled

    def _add_cameras(self) -> None:
        """Offer every USD camera, as placed at the first frame.

        A file without cameras gets a ``front`` view framing the meshes. The
        mouse rotates about the center of the meshes.
        """
        lower, upper = self.bounds()
        center = (lower + upper) / 2.0
        target = (float(center[0]), float(center[1]), float(center[2]))
        cache = UsdGeom.XformCache(Usd.TimeCode(self.timecodes[0]))
        for prim in self.stage.Traverse():
            if not prim.IsA(UsdGeom.Camera):
                continue
            matrix = np.array(cache.GetLocalToWorldTransform(prim))
            position = self._to_world(matrix[3:4, :3])[0]
            forward = self._to_world(-matrix[2:3, :3])[0]
            forward /= np.linalg.norm(forward)
            self.cameras[prim.GetName()] = Camera(
                position=(float(position[0]), float(position[1]), float(position[2])),
                yaw=float(np.degrees(np.arctan2(forward[1], forward[0]))),
                pitch=float(np.degrees(np.arcsin(np.clip(forward[2], -1.0, 1.0)))),
                target=target,
            )
        if not self.cameras:
            self.cameras["front"] = Camera.framing(lower, upper)

    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Lower and upper corners [m] of the meshes at the first frame."""
        points = self._frame_points(0)
        stacked = np.concatenate(list(points.values()))
        return stacked.min(axis=0), stacked.max(axis=0)

    def _frame_points(self, index: int) -> dict[str, NDArray[np.float64]]:
        """World points [m], Z up, of every mesh at a frame."""
        time = Usd.TimeCode(self.timecodes[index])
        cache = UsdGeom.XformCache(time)
        result = {}
        for mesh in self.meshes:
            points = np.asarray(mesh.points.Get(time), dtype=np.float64)
            matrix = np.array(cache.GetLocalToWorldTransform(mesh.prim))
            if not np.allclose(matrix, np.array(Gf.Matrix4d(1.0))):
                points = points @ matrix[:3, :3] + matrix[3, :3]
            result[mesh.name] = self._to_world(points)
        return result

    def draw(self, target: DrawTarget) -> None:
        """Send every mesh at the current frame."""
        points = self._frame_points(self.index)
        for mesh in self.meshes:
            target.log_mesh(
                mesh.name,
                wp.array(points[mesh.name].astype(np.float32), dtype=wp.vec3),
                mesh.indices,
                color=mesh.color,
                opacity=mesh.opacity,
                dynamic=True,
            )
