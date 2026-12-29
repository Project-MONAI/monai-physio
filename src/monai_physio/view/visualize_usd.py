"""Play the time-sampled meshes of a USD file written by the exporters.

:class:`VisualizeUSD` reads a stage with usd-core and never writes to it. Its
time axis is the union of the time samples of the meshes' points; each frame
sends the surface meshes and the surfaces of the tetrahedral meshes, in world
space and metres, to a viewer. Linear curves (``UsdGeom.BasisCurves``), such as
the centerline of a 1D flow, are drawn as tubes with the widths of the file.

By default a surface has its USD color: the first ``displayColor`` value, else
the base color of the bound material; opacity is the first ``displayOpacity``
value. Each surface has its own :class:`SurfaceLook`:
:meth:`VisualizeUSD.set_visible` and :meth:`VisualizeUSD.set_opacity` hide it
or change its opacity, and :meth:`VisualizeUSD.set_field` colors it by a value
instead, through a colormap over a range chosen with
:meth:`VisualizeUSD.set_range`. The setters change one surface, or every
surface when none is named, so surfaces can show different values.
The values are the numeric primvars of the file and, derived from the points
of the surfaces alone: mean curvature and, for surfaces that move,
displacement from a reference frame, speed, and the surface strains of
:class:`~monai_physio.view.process_surface_fields.ProcessSurfaceFields`.
Motion can also be shown directly: a translucent ghost of each moving surface
at the reference frame, arrows from the ghost to the surface, and an
amplification of the displacement. :meth:`VisualizeUSD.pick` probes the
surface point a ray hits, and :meth:`VisualizeUSD.probe_values` gives the
field there over all frames. USD cameras are offered as named viewpoints, or a
``front`` view when the file has none.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Optional, Union

import numpy as np
import warp as wp
from numpy.typing import NDArray
from pxr import Gf, Usd, UsdGeom, UsdShade

from ..usd_schema import FIELD_PREFIX, read_attributes
from .process_surface_fields import ProcessSurfaceFields
from .visualize_base import (
    Camera,
    DrawTarget,
    TissueLook,
    VisualizeBase,
    ray_triangles,
)

# What is drawn besides a mesh (its ghost, arrows, per-face copy) is named
# "<kind><prim path>", not "<prim path>/<kind>": ViewerRTX makes a prim of
# every name, and a prim under the mesh's prim is hidden with the mesh.


@dataclass
class SurfaceLook:
    """How one surface is drawn; changed through the setters of :class:`VisualizeUSD`."""

    #: The field that shows a surface in its USD color.
    USD_COLOR: ClassVar[str] = "usd color"

    visible: bool = True
    #: Opacity chosen in the viewer; ``None`` keeps the opacity of the USD file.
    opacity: Optional[float] = None
    #: The value that colors the surface; ``USD_COLOR`` is its USD color.
    field: str = USD_COLOR
    #: Colormap name; ``None`` picks one from the range.
    colormap: Optional[str] = None
    #: One of ``VisualizeUSD.RANGE_MODES``.
    range_mode: str = "all frames"
    range_percentile: float = 99.0
    manual_limits: tuple[float, float] = (0.0, 1.0)


class _Field:
    """One numeric primvar of a mesh, or one component of a vector primvar."""

    def __init__(
        self, primvar: UsdGeom.Primvar, component: Optional[int], per_face: bool
    ) -> None:
        self.primvar = primvar
        #: Column of a vector primvar; ``None`` is the scalar, or the magnitude.
        self.component = component
        #: One value per face instead of per point.
        self.per_face = per_face

    def values(self, time: Usd.TimeCode) -> NDArray[np.float32]:
        """Values at a time, one per point or per face."""
        array = np.asarray(self.primvar.ComputeFlattened(time), dtype=np.float32)
        if array.ndim == 2:
            array = (
                np.linalg.norm(array, axis=1)
                if self.component is None
                else array[:, self.component]
            )
        return np.nan_to_num(array)


class _Mesh:
    """One mesh or tetrahedral mesh prim and what is constant over time."""

    #: Color of a mesh for which the file gives none.
    DEFAULT_COLOR = (0.7, 0.7, 0.7)
    #: Values derived from the points of a surface: name -> (label, factor from
    #: metres and seconds to the shown unit). All but the curvature need motion.
    CURVATURE = "mean curvature"
    DERIVED: ClassVar[dict[str, tuple[str, float]]] = {
        "displacement": ("displacement (mm)", 1e3),
        "speed": ("speed (mm/s)", 1e3),
        **{name: (name, 1.0) for name in ProcessSurfaceFields.STRAINS},
        CURVATURE: ("mean curvature (1/mm)", 1e-3),
    }
    #: Primvars that are appearance or VTK bookkeeping, not values to show: the
    #: texture coordinates ``st``, and names that contain one of the others.
    SKIPPED = ("displayColor", "displayOpacity", "vtkOriginal")

    #: Shader inputs holding a base color, most specific first: OmniSurface, then
    #: UsdPreviewSurface. The exporters author the real tissue color on OmniSurface
    #: and leave the UsdPreviewSurface fallback grey.
    _COLOR_INPUTS = (
        "diffuse_reflection_color",
        "diffuse_color_constant",
        "diffuseColor",
    )

    #: Shader inputs of OmniSurface that make a :class:`TissueLook`.
    _TISSUE_INPUTS = (
        "diffuse_reflection_weight",
        "subsurface_weight",
        "subsurface_transmission_color",
        "subsurface_scale",
        "subsurface_scattering_color",
        "specular_reflection_weight",
        "specular_reflection_roughness",
    )

    def __init__(self, prim: Usd.Prim) -> None:
        self.prim = prim
        self.name = str(prim.GetPath())
        gprim = UsdGeom.PointBased(prim)
        self.points = self._points()
        #: Flat triangle indices, and the face each triangle came from
        #: (``None`` for the surface of tetrahedra, which has no face values).
        #: Both are empty at a time at which the mesh has no points. The
        #: corners run counterclockwise seen from outside, in world space.
        self.triangles: NDArray[np.int32]
        self.faces: Optional[NDArray[np.int64]] = None
        self.face_count = 0
        self._topology_time: Optional[Usd.TimeCode] = None
        #: The attributes that hold the faces of a polygon mesh, or the
        #: tetrahedra and their surface.
        self.topology = self._topology()
        start = self._first_drawn()
        #: Whether the faces or the number of points change over time. Such a
        #: mesh has no point that stays the same from frame to frame, so it
        #: offers no motion, no derived value and no probe. The same corners
        #: are other faces under other counts. A file may repeat the same faces
        #: at every time, so their values are compared.
        self.varying = (
            any(self._changes(attribute) for attribute in self.topology)
            or len({len(self.points.Get(t)) for t in self.points.GetTimeSamples()}) > 1
        )
        colors = gprim.GetDisplayColorAttr().Get()
        self.color = (
            (float(colors[0][0]), float(colors[0][1]), float(colors[0][2]))
            if colors is not None and len(colors)
            else self._material_color() or self.DEFAULT_COLOR
        )
        self.tissue = self._material_tissue()
        opacities = gprim.GetDisplayOpacityAttr().Get()
        self.opacity = (
            float(opacities[0]) if opacities is not None and len(opacities) else None
        )
        #: Whether the file asks for both sides of the surface to be drawn.
        self.double_sided = bool(UsdGeom.Gprim(prim).GetDoubleSidedAttr().Get())
        self.look = SurfaceLook()
        self.fields = self._find_fields(start)
        #: Whether the points of a surface change over time, which strain and
        #: motion need.
        self.moving = (
            not self.varying
            and len(self.triangles) > 0
            and len(self.points.GetTimeSamples()) > 1
        )
        self.surface_fields: Optional[ProcessSurfaceFields] = None
        #: The reference frame last read, and its world points.
        self.reference: tuple[int, NDArray[np.float64]] = (-1, np.empty((0, 3)))
        #: Whether the ghost and the arrows were drawn, so they can be hidden.
        self.ghost_shown = False
        self.arrows_shown = False
        #: The derived values of the frames they were last computed for, by
        #: frame and reference frame.
        self.derived: dict[tuple[int, int], dict[str, NDArray[np.float32]]] = {}
        #: Per-face drawing arrays last sent, to hide that object again.
        self.face_arrays: Optional[tuple[wp.array, wp.array]] = None

    def _points(self) -> Union[Usd.Attribute, _TubePoints]:
        """The points of the drawn surface over time."""
        return UsdGeom.PointBased(self.prim).GetPointsAttr()

    def _topology(self) -> tuple[Usd.Attribute, ...]:
        """See :attr:`topology`."""
        if self.prim.IsA(UsdGeom.TetMesh):
            tetrahedra = UsdGeom.TetMesh(self.prim)
            return (
                tetrahedra.GetTetVertexIndicesAttr(),
                tetrahedra.GetSurfaceFaceVertexIndicesAttr(),
            )
        mesh = UsdGeom.Mesh(self.prim)
        return (mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr())

    def _read_triangles(self, time: Usd.TimeCode) -> None:
        """Set :attr:`triangles` and :attr:`faces` to those of a time."""
        if self.prim.IsA(UsdGeom.TetMesh):
            self.triangles = _tetrahedra_surface(UsdGeom.TetMesh(self.prim), time)
            return
        counts = np.asarray(self.topology[0].Get(time), dtype=np.int64)
        self.face_count = len(counts)
        self.triangles, self.faces = _triangulate(
            counts, np.asarray(self.topology[1].Get(time), dtype=np.int32)
        )

    @staticmethod
    def _changes(attribute: Usd.Attribute) -> bool:
        """Whether an array attribute has different values at different times."""
        times = attribute.GetTimeSamples()
        if len(times) < 2:
            return False
        first = np.asarray(attribute.Get(times[0]))
        return any(
            not np.array_equal(first, np.asarray(attribute.Get(time)))
            for time in times[1:]
        )

    def _first_drawn(self) -> Usd.TimeCode:
        """The first time at which the mesh has points and faces, which are
        then read, or the earliest time if it never has."""
        earliest = Usd.TimeCode.EarliestTime()
        samples = {
            time
            for sampled in (self.points, *self.topology)
            for time in sampled.GetTimeSamples()
        }
        for time in (earliest, *map(Usd.TimeCode, sorted(samples))):
            self.set_topology(time)
            if len(self.triangles):
                return time
        return earliest

    def set_topology(self, time: Usd.TimeCode) -> None:
        """Read the faces, or the surface of the tetrahedra, at a time, once
        per time."""
        if time == self._topology_time:
            return
        self._topology_time = time
        self._read_triangles(time)
        if not len(self.points.Get(time)):
            self.triangles = self.triangles[:0]
            self.faces = None if self.faces is None else self.faces[:0]
        # A left-handed mesh lists its corners the other way around, and so does
        # a mirrored one once its points are in world space.
        gprim = UsdGeom.Gprim(self.prim)
        left_handed = gprim.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        mirrored = gprim.ComputeLocalToWorldTransform(time).GetDeterminant3() < 0
        if left_handed != mirrored:
            self.triangles = self.triangles.reshape(-1, 3)[:, ::-1].reshape(-1)
        self.indices = wp.array(self.triangles, dtype=wp.int32)

    def has(self, field: str) -> bool:
        """Whether the mesh carries a field, in the file or derived from its
        surface, which a mesh without faces does not have."""
        return field in self.fields or (
            field in self.DERIVED
            and not self.varying
            and len(self.triangles) > 0
            and (self.moving or field == self.CURVATURE)
        )

    def _material_color(self) -> Optional[tuple[float, float, float]]:
        """Return the base color of the material bound to the prim, or ``None``."""
        material = UsdShade.MaterialBindingAPI(self.prim).ComputeBoundMaterial()[0]
        if not material:
            return None
        shaders = [
            UsdShade.Shader(child)
            for child in Usd.PrimRange(material.GetPrim())
            if child.IsA(UsdShade.Shader)
        ]
        for name in self._COLOR_INPUTS:
            for shader in shaders:
                attribute = shader.GetInput(name)
                value = attribute.Get() if attribute else None
                if value is not None:
                    return (float(value[0]), float(value[1]), float(value[2]))
        return None

    def _material_tissue(self) -> Optional[TissueLook]:
        """Return the look of the OmniSurface material bound to the prim, or ``None``.

        The weights that the exporters write are small and would look dark here, so
        only the ratio of scattered to reflected light is kept. Their
        ``subsurface_scale`` is taken as centimetres, whatever the unit of the
        stage: that gives the millimetres that light travels in tissue.
        """
        material = UsdShade.MaterialBindingAPI(self.prim).ComputeBoundMaterial()[0]
        shader = material.ComputeSurfaceSource("mdl")[0] if material else None
        if not shader:
            return None
        inputs = {item.GetBaseName(): item.Get() for item in shader.GetInputs()}
        if any(inputs.get(name) is None for name in self._TISSUE_INPUTS):
            return None
        reflected, scattered, color, scale, ratios, specular, roughness = (
            inputs[name] for name in self._TISSUE_INPUTS
        )
        if inputs.get("enable_diffuse_transmission") is False:
            scattered = 0.0
        total = reflected * (1.0 - scattered) + scattered
        if total <= 0.0:
            return None
        return TissueLook(
            scattering=scattered / total,
            scattering_color=(float(color[0]), float(color[1]), float(color[2])),
            depth_m=0.01 * scale,
            depth_ratios=(float(ratios[0]), float(ratios[1]), float(ratios[2])),
            specular=specular,
            roughness=roughness,
        )

    def _value_counts(self, time: Usd.TimeCode) -> dict[str, int]:
        """The number of values of a primvar, by its interpolation."""
        return {
            UsdGeom.Tokens.vertex: self.point_count,
            UsdGeom.Tokens.varying: self.point_count,
            UsdGeom.Tokens.uniform: self.face_count,
        }

    def described(self, field: str) -> dict[str, Any]:
        """What the file says about a field; see ``PhysioFieldAPI``."""
        return read_attributes(self.prim, "PhysioFieldAPI", instance=field)

    def _find_fields(self, time: Usd.TimeCode) -> dict[str, _Field]:
        """Numeric per-point and per-face primvars, by name without the prefix.

        They are recognized by their number of values at ``time``.

        A vector primvar gives its magnitude under its name and, with three
        components, ``name x``, ``name y`` and ``name z``. A per-point primvar
        wins over a per-face one of the same name. Tetrahedral meshes offer
        per-point primvars only.
        """
        self.point_count = len(self.points.Get(time))
        counts = self._value_counts(time)
        fields: dict[str, _Field] = {}
        primvars = UsdGeom.PrimvarsAPI(self.prim).GetPrimvars()
        # Per-point first, so they win a name shared with a per-face primvar.
        primvars.sort(key=lambda p: p.GetInterpolation() == UsdGeom.Tokens.uniform)
        for primvar in primvars:
            name = primvar.GetPrimvarName()
            count = counts.get(primvar.GetInterpolation(), 0)
            if (
                not count
                or name == "st"
                or any(skipped in name for skipped in self.SKIPPED)
            ):
                continue
            value = primvar.ComputeFlattened(time)
            array: NDArray[Any] = np.asarray([] if value is None else value)
            if array.dtype.kind not in "fiu" or array.ndim > 2 or len(array) != count:
                continue
            name = name.removeprefix(FIELD_PREFIX)
            per_face = primvar.GetInterpolation() == UsdGeom.Tokens.uniform
            fields.setdefault(name, _Field(primvar, None, per_face))
            if array.ndim == 2 and array.shape[1] == 3:
                for column, axis in enumerate("xyz"):
                    fields.setdefault(
                        f"{name} {axis}", _Field(primvar, column, per_face)
                    )
        return fields


class _TubePoints:
    """The points of tubes around linear curves, read like a points attribute."""

    #: Points around a tube.
    SIDES = 16

    def __init__(self, curves: UsdGeom.BasisCurves) -> None:
        self._curves = curves
        self._sampled = (curves.GetPointsAttr(), curves.GetWidthsAttr())

    def GetTimeSamples(self) -> list[float]:
        """The times at which the points or the widths are given."""
        return sorted({t for a in self._sampled for t in a.GetTimeSamples()})

    def Get(self, time: Usd.TimeCode) -> NDArray[np.float32]:
        """``SIDES`` points around each curve point, in the space of the prim."""
        centers = np.asarray(self._sampled[0].Get(time), dtype=np.float64)
        if not len(centers):
            return np.empty((0, 3), dtype=np.float32)
        counts = self._curves.GetCurveVertexCountsAttr().Get(time)
        widths = np.asarray(self._sampled[1].Get(time), dtype=np.float64)
        if self._curves.GetWidthsInterpolation() == UsdGeom.Tokens.uniform:
            widths = np.repeat(widths, counts)
        radii = 0.5 * np.broadcast_to(widths, len(centers))
        angles = 2.0 * np.pi * np.arange(self.SIDES) / self.SIDES
        rings: list[NDArray[np.float64]] = []
        start = 0
        for count in counts:
            curve = centers[start : start + count]
            tangents = np.gradient(curve, axis=0) if count > 1 else np.zeros((count, 3))
            # Points at one place have no direction, and their ring is flat.
            lengths = np.linalg.norm(tangents, axis=1, keepdims=True)
            tangents /= np.where(lengths > 0, lengths, 1.0)
            # A normal carried along the curve, so that the tube is not twisted.
            normal = np.zeros(3)
            for center, tangent, radius in zip(curve, tangents, radii[start:]):
                normal = normal - (normal @ tangent) * tangent
                if np.linalg.norm(normal) < 1e-6:
                    axis = np.eye(3)[np.argmin(np.abs(tangent))]
                    normal = axis - (axis @ tangent) * tangent
                normal /= np.linalg.norm(normal)
                rings.append(
                    center
                    + radius
                    * (
                        np.cos(angles)[:, None] * normal
                        + np.sin(angles)[:, None] * np.cross(tangent, normal)
                    )
                )
            start += count
        return np.concatenate(rings).astype(np.float32)


class _CurveField(_Field):
    """A per-point primvar of curves, with its value at every point of a ring."""

    def values(self, time: Usd.TimeCode) -> NDArray[np.float32]:
        """Values at a time, one per point of the tubes."""
        return np.repeat(super().values(time), _TubePoints.SIDES)


class _Curves(_Mesh):
    """Linear curves, drawn as tubes with the widths of the file."""

    @staticmethod
    def is_drawn(prim: Usd.Prim) -> bool:
        """Whether a prim is open linear curves with points and widths."""
        curves = UsdGeom.BasisCurves(prim)
        return bool(
            curves
            and curves.GetTypeAttr().Get() == UsdGeom.Tokens.linear
            and curves.GetWrapAttr().Get() != UsdGeom.Tokens.periodic
            and all(
                attribute.HasAuthoredValue()
                for attribute in (
                    curves.GetPointsAttr(),
                    curves.GetCurveVertexCountsAttr(),
                    curves.GetWidthsAttr(),
                )
            )
        )

    def _points(self) -> _TubePoints:
        return _TubePoints(UsdGeom.BasisCurves(self.prim))

    def _topology(self) -> tuple[Usd.Attribute, ...]:
        return (UsdGeom.BasisCurves(self.prim).GetCurveVertexCountsAttr(),)

    def _read_triangles(self, time: Usd.TimeCode) -> None:
        sides = _TubePoints.SIDES
        around = np.arange(sides)
        quads = np.stack(
            [around, (around + 1) % sides, (around + 1) % sides + sides, around + sides]
        ).T
        counts = np.asarray(self.topology[0].Get(time), dtype=np.int64)
        ends = np.cumsum(counts)
        # Each curve point but the last of its curve starts a segment.
        rings = np.setdiff1d(np.arange(counts.sum()), ends - 1)
        corners = (sides * rings[:, None, None] + quads).reshape(-1, 4)
        self.triangles = corners[:, [0, 1, 2, 0, 2, 3]].astype(np.int32).reshape(-1)

    def _find_fields(self, time: Usd.TimeCode) -> dict[str, _Field]:
        """The per-point values of the curves; see :meth:`_Mesh._find_fields`."""
        fields = super()._find_fields(time)
        return {
            name: _CurveField(field.primvar, field.component, field.per_face)
            for name, field in fields.items()
        }

    def _value_counts(self, time: Usd.TimeCode) -> dict[str, int]:
        count = len(UsdGeom.PointBased(self.prim).GetPointsAttr().Get(time))
        return {UsdGeom.Tokens.vertex: count, UsdGeom.Tokens.varying: count}


def _triangulate(
    counts: NDArray[np.int64], indices: NDArray[np.int32]
) -> tuple[NDArray[np.int32], NDArray[np.int64]]:
    """Fan-triangulate polygons; triangles pass through unchanged.

    Returns:
        The flat triangle indices, and for each triangle the index of the
        polygon it came from.
    """
    if np.all(counts == 3):
        return indices, np.arange(len(counts), dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    triangles: list[int] = []
    faces: list[int] = []
    for face, (start, count) in enumerate(zip(starts, counts)):
        for k in range(1, count - 1):
            triangles.extend(
                (indices[start], indices[start + k], indices[start + k + 1])
            )
            faces.append(face)
    return np.asarray(triangles, dtype=np.int32), np.asarray(faces, dtype=np.int64)


def _tetrahedra_surface(mesh: UsdGeom.TetMesh, time: Usd.TimeCode) -> NDArray[np.int32]:
    """Flat triangle indices of the boundary of a tetrahedral mesh at a time."""
    faces = mesh.GetSurfaceFaceVertexIndicesAttr().Get(time)
    if faces is None or not len(faces):
        faces = UsdGeom.TetMesh.ComputeSurfaceFaces(mesh, time)
    return np.asarray(faces, dtype=np.int32).reshape(-1)


class VisualizeUSD(VisualizeBase):
    """Play the meshes and cameras of a time-sampled USD stage."""

    #: How the color range of a field is chosen; see :meth:`set_range`.
    RANGE_MODES = ("all frames", "current frame", "percentile", "manual")
    #: The field that shows a surface in its USD color.
    USD_COLOR = SurfaceLook.USD_COLOR
    #: Color and opacity of the ghost of the reference frame, and the arrow color.
    _GHOST_COLOR, _GHOST_OPACITY = (0.85, 0.85, 0.85), 0.25
    _ARROW_COLOR = (1.0, 1.0, 1.0)
    #: Arrow shaft radius as a fraction of the size of the scene.
    _ARROW_RADIUS = 0.001
    #: Derived values whose extremes come from a few badly shaped triangles;
    #: their default range is a percentile one, or those triangles flatten the
    #: colors.
    _ROBUST = (*ProcessSurfaceFields.STRAINS, _Mesh.CURVATURE)
    #: Derived values are kept for the frames they were last computed for: at
    #: most this many frames, and fewer for a mesh so large that they would
    #: cover more than this many points together (but at least two).
    _KEPT_FRAMES, _KEPT_POINTS = 64, 8_000_000

    def __init__(self, path: Path, *, loop: bool = True) -> None:
        """Open the stage and index its meshes, fields, cameras and time samples.

        Args:
            path: A ``.usd``, ``.usda`` or ``.usdc`` file.
            loop: Wrap around after the last frame while playing.
        """
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.stage = Usd.Stage.Open(str(path))
        if self.stage is None:
            raise ValueError(f"Cannot open USD stage: {path}")
        self.path = Path(path)
        self.meshes = [
            _Curves(prim) if prim.IsA(UsdGeom.BasisCurves) else _Mesh(prim)
            for prim in self.drawn_prims(self.stage)
        ]
        if not self.meshes:
            raise ValueError(f"No meshes in {path}")
        # The frames of the points, of faces that change and of the values
        # that can color them (a primvar counts the samples of its indices).
        samples = sorted(
            {
                time
                for mesh in self.meshes
                for sampled in (
                    mesh.points,
                    *mesh.topology,
                    *(field.primvar for field in mesh.fields.values()),
                )
                for time in sampled.GetTimeSamples()
            }
        )
        self.timecodes: list[float] = samples or [self.stage.GetStartTimeCode()]
        rate = self.stage.GetTimeCodesPerSecond() or 24.0
        super().__init__(np.asarray(self.timecodes, dtype=np.float64) / rate, loop=loop)
        self.up_axis = UsdGeom.GetStageUpAxis(self.stage)
        self.scale = UsdGeom.GetStageMetersPerUnit(self.stage) or 1.0
        self.fields = {self.USD_COLOR: ("USD color", "")}
        for mesh in self.meshes:
            for name in mesh.fields:
                self.fields.setdefault(name, (name, ""))
        for name, (label, _) in _Mesh.DERIVED.items():
            if any(mesh.has(name) for mesh in self.meshes):
                self.fields.setdefault(name, (label, ""))
        self.field = self.USD_COLOR
        #: Frame that displacement and strain are measured from.
        self.reference_frame = 0
        self.ghost_visible = False
        self.arrows_visible = False
        self.arrow_count = 500
        self.amplification = 1.0
        self._limits: dict[tuple[object, ...], tuple[float, float]] = {}
        self._add_cameras()
        lower, upper = self.bounds()
        self._size = float(np.linalg.norm(upper - lower))
        #: The probed surface, its point and the triangle that was hit.
        self.probe: Optional[tuple[str, int, int]] = None
        self._probe_shown = False
        self._retired = False
        self._probe_curve: tuple[tuple[object, ...], NDArray[np.float32]] = (
            (),
            np.empty(0, np.float32),
        )
        for mesh in self.meshes:
            view = read_attributes(mesh.prim, "PhysioSurfaceDisplayAPI")
            if mesh.has(view.get("color_by", "")):
                self.set_field(view["color_by"], mesh.name)

    @staticmethod
    def drawn_prims(stage: Usd.Stage) -> list[Usd.Prim]:
        """The surfaces, tetrahedral meshes and curves of a stage that are drawn."""
        return [
            prim
            for prim in stage.Traverse()
            if (
                prim.IsA(UsdGeom.Mesh)
                or prim.IsA(UsdGeom.TetMesh)
                or _Curves.is_drawn(prim)
            )
            and UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.default_
        ]

    def _to_world(self, vectors: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert stage vectors to metres, Z up."""
        scaled = vectors * self.scale
        if self.up_axis == UsdGeom.Tokens.y:
            return np.stack([scaled[:, 0], -scaled[:, 2], scaled[:, 1]], axis=1)
        return scaled

    def _add_cameras(self) -> None:
        """Offer every USD camera, as placed at the first frame.

        A file without cameras gets a ``front`` view framing the meshes at
        the first frame that has points. The mouse rotates about the center of the meshes.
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
        """Lower and upper corners [m] of the meshes at the first frame that
        has points."""
        for index in range(self.frame_count):
            stacked = np.concatenate(list(self._frame_points(index).values()))
            if len(stacked):
                return stacked.min(axis=0), stacked.max(axis=0)
        raise ValueError(f"No mesh in {self.path} has points")

    def _mesh_points(
        self, mesh: _Mesh, index: int, cache: Optional[UsdGeom.XformCache] = None
    ) -> NDArray[np.float64]:
        """World points [m], Z up, of one mesh at a frame."""
        time = Usd.TimeCode(self.timecodes[index])
        points = np.asarray(mesh.points.Get(time), dtype=np.float64)
        cache = cache or UsdGeom.XformCache(time)
        matrix = np.array(cache.GetLocalToWorldTransform(mesh.prim))
        if not np.allclose(matrix, np.array(Gf.Matrix4d(1.0))):
            points = points @ matrix[:3, :3] + matrix[3, :3]
        return self._to_world(points)

    def _frame_points(self, index: int) -> dict[str, NDArray[np.float64]]:
        """World points [m], Z up, of every mesh at a frame."""
        cache = UsdGeom.XformCache(Usd.TimeCode(self.timecodes[index]))
        return {
            mesh.name: self._mesh_points(mesh, index, cache) for mesh in self.meshes
        }

    def surfaces(self, field: Optional[str] = None) -> list[str]:
        """Names (prim paths) of the surfaces, or of those that carry a field."""
        return [mesh.name for mesh in self.meshes if field is None or mesh.has(field)]

    def _named(self, surface: Optional[str]) -> list[_Mesh]:
        """The mesh of a surface name, or every mesh for ``None``."""
        if surface is None:
            return self.meshes
        meshes = [mesh for mesh in self.meshes if mesh.name == surface]
        if not meshes:
            raise ValueError(f"Unknown surface: {surface}")
        return meshes

    def _first(self, surface: Optional[str]) -> _Mesh:
        """The mesh of a surface name; for ``None`` the first mesh colored by
        a value, else the first mesh."""
        if surface is not None:
            return self._named(surface)[0]
        colored = [mesh for mesh in self.meshes if mesh.look.field != self.USD_COLOR]
        return (colored or self.meshes)[0]

    def look(self, surface: Optional[str] = None) -> SurfaceLook:
        """How a surface is drawn. When none is named: the first surface that
        is colored by a value, else the first surface."""
        return self._first(surface).look

    def set_visible(self, visible: bool, surface: Optional[str] = None) -> None:
        """Show or hide one surface, or every surface when none is named."""
        for mesh in self._named(surface):
            mesh.look.visible = bool(visible)

    def is_visible(self, surface: Optional[str] = None) -> bool:
        """Whether a surface is shown, or any surface when none is named."""
        return any(mesh.look.visible for mesh in self._named(surface))

    def shown_opacity(self, surface: Optional[str] = None) -> float:
        """The opacity a surface is drawn with (of the first surface when
        none is named): the chosen one, else that of the USD file, else 1."""
        opacity = self._opacity(self._named(surface)[0])
        return 1.0 if opacity is None else opacity

    @staticmethod
    def _opacity(mesh: _Mesh) -> Optional[float]:
        """The chosen opacity of a mesh, else its USD opacity (``None`` if none)."""
        return mesh.opacity if mesh.look.opacity is None else mesh.look.opacity

    def _shown(self, mesh: _Mesh) -> bool:
        """Whether a mesh is drawn: visible and not fully transparent."""
        opacity = self._opacity(mesh)
        return mesh.look.visible and (opacity is None or opacity > 0.0)

    def colored_surfaces(self) -> list[str]:
        """Names of the drawn surfaces that are colored by a value."""
        return [
            mesh.name
            for mesh in self.meshes
            if mesh.look.field != self.USD_COLOR and self._shown(mesh)
        ]

    def adopt(self, other: VisualizeUSD) -> None:
        """Draw as another file was drawn, for a file that replaces it.

        A surface takes the look of the other file's surface of the same
        name, unless it lacks the value that one was colored by. The ghost,
        arrows, amplification, reference frame and drawing name are taken
        over too.
        """
        self.drawing_name = other.drawing_name
        looks = {mesh.name: mesh.look for mesh in other.meshes}
        for mesh in self.meshes:
            look = looks.get(mesh.name)
            if look is not None and (
                look.field == self.USD_COLOR or mesh.has(look.field)
            ):
                mesh.look = replace(look)
        self.reference_frame = min(other.reference_frame, self.frame_count - 1)
        self.ghost_visible, self.arrows_visible = (
            other.ghost_visible,
            other.arrows_visible,
        )
        self.arrow_count, self.amplification = other.arrow_count, other.amplification

    def retire(self) -> None:
        """Hide everything this file drew, at its next :meth:`draw`.

        The file is not read again: it may have been rewritten since.
        """
        self._retired = True

    def _hide(self, target: DrawTarget) -> None:
        """Hide what was drawn, without reading the file."""
        point = wp.zeros(1, dtype=wp.vec3)
        corners = wp.zeros(3, dtype=wp.vec3)
        triangle = wp.array([0, 1, 2], dtype=wp.int32)
        if self._probe_shown:
            target.log_points("probe", point, 0.0, self.PROBE_COLOR, hidden=True)
        for mesh in self.meshes:
            names = [mesh.name]
            if mesh.face_arrays is not None:
                names.append(f"faces{mesh.name}")
            if mesh.ghost_shown:
                names.append(f"ghost{mesh.name}")
            for name in names:
                target.log_mesh(name, corners, triangle, dynamic=True, hidden=True)
            if mesh.arrows_shown:
                target.log_arrows(
                    f"arrows{mesh.name}", point, point, self._ARROW_COLOR, hidden=True
                )

    def set_reference_frame(self, index: int) -> None:
        """Measure displacement and strain from this frame (the first by default)."""
        if not 0 <= index < self.frame_count:
            raise ValueError(f"reference frame must be in 0..{self.frame_count - 1}")
        self.reference_frame = int(index)

    def moves(self) -> bool:
        """Whether any surface has time-sampled points."""
        return any(mesh.moving for mesh in self.meshes)

    def set_ghost(self, visible: bool) -> None:
        """Show each moving surface also at the reference frame, translucent."""
        self.ghost_visible = bool(visible)

    def set_displacement_arrows(self, visible: bool, count: int = 500) -> None:
        """Show arrows from the reference frame to the current position.

        Args:
            visible: Show the arrows.
            count: Most arrows per surface, at points spread evenly through
                its point list.
        """
        if count < 1:
            raise ValueError("count must be positive")
        self.arrows_visible = bool(visible)
        self.arrow_count = int(count)

    def set_amplification(self, factor: float) -> None:
        """Draw the displacement from the reference frame times ``factor``.

        1 shows the true motion and 0 freezes the reference frame. Only the
        drawing changes; fields are always computed from the true points.
        """
        if factor < 0:
            raise ValueError("amplification must not be negative")
        self.amplification = float(factor)

    def set_opacity(
        self, opacity: Optional[float], surface: Optional[str] = None
    ) -> None:
        """Draw a surface with this opacity (0 to 1), for example to see a
        flow inside; 0 hides it and ``None`` returns to the opacity of the USD
        file. Every surface is changed when none is named."""
        if opacity is not None and not 0.0 <= opacity <= 1.0:
            raise ValueError("opacity must be between 0 and 1")
        for mesh in self._named(surface):
            mesh.look.opacity = opacity

    def see_through(self, opacity: float) -> None:
        """Draw every surface with at most this opacity, to show what is inside.

        A surface that the USD file makes more transparent keeps its opacity.
        """
        for mesh in self.meshes:
            own = 1.0 if mesh.opacity is None else mesh.opacity
            mesh.look.opacity = min(own, opacity)

    def _reference_points(self, mesh: _Mesh) -> NDArray[np.float64]:
        """World points [m] of a mesh at the reference frame."""
        if mesh.reference[0] != self.reference_frame:
            mesh.reference = (
                self.reference_frame,
                self._mesh_points(mesh, self.reference_frame),
            )
        return mesh.reference[1]

    def _amplified(
        self, mesh: _Mesh, positions: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Points of a mesh as drawn: its displacement times the amplification."""
        if not mesh.moving:
            return positions
        reference = self._reference_points(mesh).astype(np.float32)
        return reference + np.float32(self.amplification) * (positions - reference)

    def pick(
        self,
        origin: NDArray[np.float64],
        direction: NDArray[np.float64],
        start: float = 0.0,
        reach: float = float(np.inf),
        both_sides: bool = False,
    ) -> Optional[float]:
        """Probe the surface point that a ray hits first, as drawn now.

        Args:
            origin: Start of the ray [m], Z up.
            direction: Unit direction of the ray.
            start: Distance [m] along the ray before which hits are ignored.
            reach: Distance [m] along the ray after which hits are ignored.
            both_sides: Whether every surface is drawn from both sides, as
                with a cutting plane; else a surface that is not double-sided
                is hit from its front only, as it is drawn.

        Returns:
            The distance [m] of the hit, or ``None`` when no drawn surface
            was hit. A hit sets ``probe`` to the surface, the corner of the
            hit triangle nearest the hit, and the triangle; a miss leaves it
            unchanged. A surface whose faces change over time is passed
            through.
        """
        best = float(reach)
        hit = None
        for mesh in self.meshes:
            if mesh.varying or not self._shown(mesh):
                continue
            points = self._amplified(
                mesh, self._mesh_points(mesh, self.index).astype(np.float32)
            ).astype(np.float64)
            corners = points[mesh.triangles.reshape(-1, 3)]
            found = ray_triangles(
                origin,
                direction,
                corners,
                start,
                best,
                front_only=not (both_sides or mesh.double_sided),
            )
            if found is not None:
                best, triangle, nearest = found
                corner = mesh.triangles[3 * triangle + nearest]
                hit = (mesh.name, int(corner), triangle)
        if hit is None:
            return None
        self.probe = hit
        return best

    def clear_probe(self) -> None:
        """Remove the probe and its marker."""
        self.probe = None

    def probe_values(self) -> Optional[NDArray[np.float32]]:
        """The value that colors the probed surface, at the probe, for every
        frame and in the shown unit.

        ``None`` without a probe, or when the probed surface has its USD
        color. A per-face value is that of the hit face.
        """
        if self.probe is None:
            return None
        name, point, triangle = self.probe
        mesh = self._named(name)[0]
        chosen = mesh.look.field
        if chosen == self.USD_COLOR:
            return None
        key = (chosen, self.probe, self.reference_frame)
        if self._probe_curve[0] != key:
            field = mesh.fields.get(chosen)
            where = point
            if field is not None and field.per_face:
                assert mesh.faces is not None
                where = int(mesh.faces[triangle])
            values = [
                self._field_values(mesh, chosen, frame)[where]
                for frame in range(self.frame_count)
            ]
            self._probe_curve = (key, np.asarray(values, dtype=np.float32))
        return self._probe_curve[1]

    def _draw_motion(
        self, target: DrawTarget, mesh: _Mesh, positions: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Draw the ghost and arrows of a moving mesh; return its amplified points."""
        reference = self._reference_points(mesh).astype(np.float32)
        positions = self._amplified(mesh, positions)
        if self.ghost_visible or mesh.ghost_shown:
            mesh.ghost_shown = True
            target.log_mesh(
                f"ghost{mesh.name}",
                wp.array(reference, dtype=wp.vec3),
                mesh.indices,
                color=self._GHOST_COLOR,
                opacity=self._GHOST_OPACITY,
                dynamic=True,
                hidden=not (self.ghost_visible and mesh.look.visible),
                backface_culling=not mesh.double_sided,
            )
        if self.arrows_visible or mesh.arrows_shown:
            mesh.arrows_shown = True
            count = min(self.arrow_count, len(reference))
            picks = np.linspace(0, len(reference) - 1, count).astype(int)
            target.log_arrows(
                f"arrows{mesh.name}",
                wp.array(reference[picks], dtype=wp.vec3),
                wp.array(positions[picks], dtype=wp.vec3),
                self._ARROW_COLOR,
                width=self._ARROW_RADIUS * self._size,
                hidden=not (self.arrows_visible and mesh.look.visible),
            )
        return positions

    def _field_values(self, mesh: _Mesh, field: str, index: int) -> NDArray[np.float32]:
        """Values of a field on a mesh at a frame, in the shown unit.

        Derived values are kept for the frames last asked for, so that a
        cycle that plays again is not computed again and shows exactly the
        same values (the GPU sums of strain and curvature differ in their
        last digits from run to run).
        """
        if field in mesh.fields:
            return mesh.fields[field].values(Usd.TimeCode(self.timecodes[index]))
        key = (index, self.reference_frame)
        if key not in mesh.derived:
            limit = min(
                self._KEPT_FRAMES, self._KEPT_POINTS // max(mesh.point_count, 1)
            )
            while len(mesh.derived) >= max(limit, 2):
                del mesh.derived[next(iter(mesh.derived))]
            mesh.derived[key] = {}
        values = mesh.derived[key]
        if field not in values:
            values.update(self._derive(mesh, field, index))
        return values[field] * np.float32(_Mesh.DERIVED[field][1])

    def _derive(
        self, mesh: _Mesh, field: str, index: int
    ) -> dict[str, NDArray[np.float32]]:
        """Compute a derived field (and those that come with it), in metres and seconds."""
        points = self._mesh_points(mesh, index)
        if field == "displacement":
            moved = np.linalg.norm(points - self._reference_points(mesh), axis=1)
            return {field: moved.astype(np.float32)}
        if field == "speed":
            # Central difference of the neighboring frames; one-sided at the ends.
            before = max(index - 1, 0)
            after = min(index + 1, self.frame_count - 1)
            travel = self._mesh_points(mesh, after) - self._mesh_points(mesh, before)
            elapsed = self.times[after] - self.times[before]
            speed = np.linalg.norm(travel, axis=1) / elapsed
            return {field: speed.astype(np.float32)}
        if mesh.surface_fields is None:
            mesh.surface_fields = ProcessSurfaceFields(mesh.triangles)
        if field == _Mesh.CURVATURE:
            return {field: mesh.surface_fields.mean_curvature(points)}
        return mesh.surface_fields.strains(self._reference_points(mesh), points)

    def set_field(self, field: str, surface: Optional[str] = None) -> None:
        """Color surfaces by a field, or by their USD color with ``USD_COLOR``.

        A surface whose field changes also gets the field's default range
        mode: ``"percentile"`` for the derived strains and curvature, whose
        extremes come from a few badly shaped triangles, ``"manual"`` with the
        first range that the file gives for the field, and ``"all frames"``
        otherwise.

        Args:
            field: A name in ``fields``.
            surface: Prim path of the one surface to color; the others keep
                what they show. When omitted, every surface that carries the
                field is colored by it and the others get their USD color.
        """
        super().set_field(field)
        meshes = self._named(surface)
        if surface is not None and field != self.USD_COLOR and not meshes[0].has(field):
            raise ValueError(f"Surface {surface} has no field {field}")
        for mesh in meshes:
            chosen = field if mesh.has(field) else self.USD_COLOR
            if chosen != mesh.look.field:
                mesh.look.field = chosen
                robust = chosen in self._ROBUST and chosen not in mesh.fields
                mesh.look.range_mode = "percentile" if robust else "all frames"
                low, high = mesh.described(chosen).get("display_range", (0.0, 0.0))
                if low < high:
                    mesh.look.range_mode = "manual"
                    mesh.look.manual_limits = (low, high)

    def set_colormap(
        self, colormap: Optional[str], surface: Optional[str] = None
    ) -> None:
        """Pick a matplotlib colormap, or ``None`` for the default of the
        range, for one surface or for every surface when none is named."""
        from matplotlib import colormaps

        if colormap is not None and colormap not in colormaps:
            raise ValueError(f"Unknown colormap: {colormap}")
        for mesh in self._named(surface):
            mesh.look.colormap = colormap

    def set_range(
        self,
        mode: str,
        low: Optional[float] = None,
        high: Optional[float] = None,
        percentile: Optional[float] = None,
        surface: Optional[str] = None,
    ) -> None:
        """Choose how the color range of a surface's field is set.

        Args:
            mode: ``"all frames"`` spans the values of every frame, so colors
                mean the same throughout playback; ``"current frame"`` spans
                the shown frame; ``"percentile"`` spans the lower to the upper
                percentile of every frame, which ignores outliers;
                ``"manual"`` uses ``low`` and ``high``. Except with
                ``"manual"``, the values are those of every surface colored
                by the same field, so the same color means the same value on
                all of them.
            low: Lower limit for ``"manual"``.
            high: Upper limit for ``"manual"``; above ``low``.
            percentile: Upper percentile (above 50, at most 100) for
                ``"percentile"``; the lower one mirrors it.
            surface: Prim path of the surface; every surface when omitted.
        """
        if mode not in self.RANGE_MODES:
            raise ValueError(f"Unknown range mode: {mode}")
        if mode == "manual" and (low is None or high is None or not low < high):
            raise ValueError("manual range needs low < high")
        if percentile is not None and not 50.0 < percentile <= 100.0:
            raise ValueError("percentile must be above 50 and at most 100")
        for mesh in self._named(surface):
            if mode == "manual":
                assert low is not None and high is not None
                mesh.look.manual_limits = (float(low), float(high))
            if percentile is not None:
                mesh.look.range_percentile = float(percentile)
            mesh.look.range_mode = mode

    def _colored(self, field: str) -> list[_Mesh]:
        """Meshes colored by a field."""
        return [mesh for mesh in self.meshes if mesh.look.field == field]

    def _values(self, field: str, frames: NDArray[np.int64]) -> NDArray[np.float32]:
        """Every value of a field on the surfaces colored by it over some frames."""
        return np.concatenate(
            [
                self._field_values(mesh, field, int(frame))
                for frame in frames
                for mesh in self._colored(field)
            ]
        )

    def field_limits(
        self, field: str, frames: NDArray[np.int64]
    ) -> tuple[float, float]:
        """Smallest and largest value of a field, on the surfaces colored by
        it, over the given frames."""
        values = self._values(field, frames)
        return float(values.min()), float(values.max())

    def display_limits(self, surface: Optional[str] = None) -> tuple[float, float]:
        """Color range of a surface's field under its range mode.

        Except with ``"manual"``, a range that spans zero is made symmetric
        about it, so a diverging colormap has its middle color at zero.

        Args:
            surface: Prim path of the surface; when omitted, the first surface
                that is colored by a value.
        """
        look = self._first(surface).look
        if look.field == self.USD_COLOR:
            return 0.0, 1.0
        if look.range_mode == "manual":
            return look.manual_limits
        frames = np.arange(self.frame_count)
        key: tuple[object, ...] = (
            look.field,
            tuple(mesh.name for mesh in self._colored(look.field)),
            look.range_mode,
            self.reference_frame,
        )
        # A frame whose surfaces have no faces has no values: the range of
        # all frames stands in.
        shown = np.empty(0, np.float32)
        if look.range_mode == "current frame":
            shown = self._values(look.field, np.array([self.index]))
        if shown.size:
            low, high = float(shown.min()), float(shown.max())
        elif look.range_mode == "percentile":
            key = (*key, look.range_percentile)
            if key not in self._limits:
                upper = look.range_percentile
                low, high = np.percentile(
                    self._values(look.field, frames), [100.0 - upper, upper]
                )
                self._limits[key] = (float(low), float(high))
            low, high = self._limits[key]
        else:
            if key not in self._limits:
                self._limits[key] = self.field_limits(look.field, frames)
            low, high = self._limits[key]
        if low < 0.0 < high:
            high = max(-low, high)
            low = -high
        if low == high:
            low, high = low - 1e-6, high + 1e-6
        return low, high

    def colormap_name(self, surface: Optional[str] = None) -> str:
        """The colormap chosen for a surface (the first colored one when none
        is named), else the one that the file gives for the field, else
        ``coolwarm`` for a range spanning zero and ``viridis`` otherwise."""
        from matplotlib import colormaps

        mesh = self._first(surface)
        described = mesh.described(mesh.look.field).get("colormap")
        chosen = mesh.look.colormap or described
        if chosen in colormaps:
            return str(chosen)
        low, high = self.display_limits(surface)
        return "coolwarm" if low < 0.0 < high else "viridis"

    def draw(self, target: DrawTarget) -> None:
        """Send every mesh at the current frame, colored by its field or USD color."""
        if self._retired:
            self._hide(target)
            return
        points = self._frame_points(self.index)
        # The marker is hidden with the surface it is on.
        marked = self.probe is not None and self._shown(self._named(self.probe[0])[0])
        if not marked and self._probe_shown:
            self._probe_shown = False
            target.log_points(
                "probe", wp.zeros(1, dtype=wp.vec3), 0.0, self.PROBE_COLOR, hidden=True
            )
        for mesh in self.meshes:
            if mesh.varying:
                mesh.set_topology(Usd.TimeCode(self.timecodes[self.index]))
            positions = points[mesh.name].astype(np.float32)
            if mesh.moving:
                positions = self._draw_motion(target, mesh, positions)
            if marked and self.probe is not None and self.probe[0] == mesh.name:
                self._probe_shown = True
                marker = positions[self.probe[1] : self.probe[1] + 1]
                target.log_points(
                    "probe",
                    wp.array(marker, dtype=wp.vec3),
                    self.PROBE_RADIUS * self._size,
                    self.PROBE_COLOR,
                )
            opacity = self._opacity(mesh)
            shown = self._shown(mesh)
            scalars = colormap = None
            chosen = mesh.look.field
            if chosen != self.USD_COLOR and shown:
                low, high = self.display_limits(mesh.name)
                colormap = self.colormap_name(mesh.name)
                values = self._field_values(mesh, chosen, self.index)
                # Not clipped to [0, 1] here: a cutting plane interpolates
                # the values first, and the viewer clips them when it colors.
                scalars = (values - low) / (high - low)
            field = mesh.fields.get(chosen)
            per_face = scalars is not None and field is not None and field.per_face
            if per_face:
                assert mesh.faces is not None and scalars is not None
                # One value per face: give every triangle its own three points.
                mesh.face_arrays = (
                    wp.array(positions[mesh.triangles], dtype=wp.vec3),
                    wp.array(np.arange(len(mesh.triangles)), dtype=wp.int32),
                )
                scalars = np.repeat(scalars[mesh.faces], 3)
            if mesh.face_arrays is not None:
                face_points, face_indices = mesh.face_arrays
                target.log_mesh(
                    f"faces{mesh.name}",
                    face_points,
                    face_indices,
                    scalars=wp.array(scalars, dtype=wp.float32) if per_face else None,
                    colormap=colormap if per_face else None,
                    opacity=opacity,
                    dynamic=True,
                    hidden=not (per_face and shown),
                    backface_culling=not mesh.double_sided,
                )
            by_point = scalars is not None and not per_face
            target.log_mesh(
                mesh.name,
                wp.array(positions, dtype=wp.vec3),
                mesh.indices,
                scalars=wp.array(scalars, dtype=wp.float32) if by_point else None,
                colormap=colormap if by_point else None,
                color=mesh.color,
                tissue=mesh.tissue,
                opacity=opacity,
                dynamic=True,
                hidden=per_face or not shown,
                backface_culling=not mesh.double_sided,
            )
