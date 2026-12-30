"""A cutting plane that removes one side of the meshes a viewer draws.

:class:`ProcessCuttingPlane` holds an adjustable plane and clips triangle meshes
against it on the GPU with Warp, like the section tool of an Omniverse Kit
application: everything on the plane's normal side disappears, the triangles it
crosses are cut exactly, and per-vertex scalars are interpolated onto the cut.
The cut is open (not capped); the cut face of
:class:`~monai_physio.view.VisualizeFlowUSD` shows a field on it. :class:`CuttingTarget` applies the plane to every
mesh a visualizer sends to a viewer, so it works on any
:class:`~monai_physio.view.visualize_base.VisualizeBase` layer.

Clipped meshes keep a constant size (the original vertices plus three edge
slots per triangle, and six indices per triangle with unused ones degenerate),
so a viewer can update them in place while the plane moves.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional

import numpy as np
import warp as wp
from numpy.typing import NDArray

from ..monai_physio_base import MONAIPhysioBase


@wp.kernel
def _clip_triangles_kernel(
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    indices: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    scalars: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    has_scalars: wp.int32,
    origin: wp.vec3,
    normal: wp.vec3,
    vertex_count: wp.int32,
    out_points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    out_scalars: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    out_indices: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
) -> None:
    t = wp.tid()
    v0 = indices[3 * t]
    v1 = indices[3 * t + 1]  # type: ignore[operator]
    v2 = indices[3 * t + 2]  # type: ignore[operator]
    p0 = points[v0]
    p1 = points[v1]
    p2 = points[v2]
    d0 = wp.dot(normal, p0 - origin)
    d1 = wp.dot(normal, p1 - origin)
    d2 = wp.dot(normal, p2 - origin)

    # Edge e joins corner e to corner e + 1; its slot holds the cut point when the
    # corners are on opposite sides, and a copy of corner e otherwise.
    e01 = vertex_count + 3 * t
    e12 = e01 + 1
    e20 = e01 + 2
    s = wp.float32(0.0)
    if (d0 <= 0.0) != (d1 <= 0.0):
        s = d0 / (d0 - d1)
    out_points[e01] = p0 + s * (p1 - p0)
    s = wp.float32(0.0)
    if (d1 <= 0.0) != (d2 <= 0.0):
        s = d1 / (d1 - d2)
    out_points[e12] = p1 + s * (p2 - p1)
    s = wp.float32(0.0)
    if (d2 <= 0.0) != (d0 <= 0.0):
        s = d2 / (d2 - d0)
    out_points[e20] = p2 + s * (p0 - p2)
    if has_scalars == 1:
        a0 = scalars[v0]
        a1 = scalars[v1]
        a2 = scalars[v2]
        s01 = wp.float32(0.0)
        if (d0 <= 0.0) != (d1 <= 0.0):
            s01 = d0 / (d0 - d1)
        s12 = wp.float32(0.0)
        if (d1 <= 0.0) != (d2 <= 0.0):
            s12 = d1 / (d1 - d2)
        s20 = wp.float32(0.0)
        if (d2 <= 0.0) != (d0 <= 0.0):
            s20 = d2 / (d2 - d0)
        out_scalars[e01] = a0 + s01 * (a1 - a0)
        out_scalars[e12] = a1 + s12 * (a2 - a1)
        out_scalars[e20] = a2 + s20 * (a0 - a2)

    # Corners at or behind the plane stay. Bit k of ``code`` is set for corner k.
    code = wp.int32(0)
    if d0 <= 0.0:
        code = code | 1  # type: ignore[operator, assignment]
    if d1 <= 0.0:
        code = code | 2  # type: ignore[operator, assignment]
    if d2 <= 0.0:
        code = code | 4  # type: ignore[operator, assignment]
    # Up to two triangles per input triangle; the rest are degenerate (0, 0, 0).
    a = wp.int32(0)
    b = wp.int32(0)
    c = wp.int32(0)
    d = wp.int32(0)
    e = wp.int32(0)
    f = wp.int32(0)
    if code == 7:
        a = v0
        b = v1
        c = v2
    elif code == 1:
        a = v0
        b = e01
        c = e20
    elif code == 2:
        a = v1
        b = e12
        c = e01
    elif code == 4:
        a = v2
        b = e20
        c = e12
    elif code == 3:
        a = v0
        b = v1
        c = e12
        d = v0
        e = e12
        f = e20
    elif code == 6:
        a = v1
        b = v2
        c = e20
        d = v1
        e = e20
        f = e01
    elif code == 5:
        a = v2
        b = v0
        c = e01
        d = v2
        e = e01
        f = e12
    out_indices[6 * t] = a
    out_indices[6 * t + 1] = b  # type: ignore[operator]
    out_indices[6 * t + 2] = c  # type: ignore[operator]
    out_indices[6 * t + 3] = d  # type: ignore[operator]
    out_indices[6 * t + 4] = e  # type: ignore[operator]
    out_indices[6 * t + 5] = f  # type: ignore[operator]


class ProcessCuttingPlane(MONAIPhysioBase):
    """An adjustable plane that clips meshes on the GPU.

    The plane's unit normal comes from ``azimuth`` and ``elevation`` (degrees,
    Z up) and ``flipped``. It passes through the center of the meshes seen so
    far, moved ``offset`` metres along the unflipped normal. Meshes are kept on
    the side the normal points away from.
    """

    #: Azimuth and elevation of the normal along each axis.
    _AXES: ClassVar[dict[str, tuple[float, float]]] = {
        "x": (0.0, 0.0),
        "y": (90.0, 0.0),
        "z": (0.0, 90.0),
    }
    #: Size of the rectangle that marks the plane, as a multiple of the scene's box.
    _QUAD_MARGIN = 1.1

    def __init__(self) -> None:
        """Start disabled, facing +X through the origin."""
        super().__init__(class_name=self.__class__.__name__)
        self.enabled = False
        #: Opacity of the rectangle that marks the plane: 0 hides it, 1 is opaque.
        self.opacity = 0.5
        self.flipped = False
        self.azimuth = 0.0
        self.elevation = 0.0
        self.offset = 0.0
        #: The point [m] that :meth:`set_plane` put the plane through, until the
        #: meshes of another scene are seen.
        self._through: Optional[NDArray[np.float64]] = None
        self._lower = np.full(3, np.inf)
        self._upper = np.full(3, -np.inf)
        self._seen: set[str] = set()
        self._buffers: dict[str, tuple[Any, Any, Any]] = {}
        self._unused: Any = None  # stands in for scalars a mesh does not have

    @property
    def center(self) -> NDArray[np.float64]:
        """Center [m] of the box around every mesh seen, or the origin."""
        if not np.all(np.isfinite(self._lower)):
            return np.zeros(3)
        return (self._lower + self._upper) / 2.0  # type: ignore[no-any-return]

    @property
    def radius(self) -> float:
        """Half the diagonal [m] of the box around every mesh seen, or 1."""
        if not np.all(np.isfinite(self._lower)):
            return 1.0
        return max(0.5 * float(np.linalg.norm(self._upper - self._lower)), 1e-6)

    @property
    def direction(self) -> NDArray[np.float64]:
        """Unit normal before flipping."""
        azimuth, elevation = np.radians(self.azimuth), np.radians(self.elevation)
        # Rounded, because cos(90 degrees) is not exactly 0: a plane along an
        # axis would cut a flat mesh that lies on it.
        return np.round(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ],
            12,
        )

    @property
    def normal(self) -> NDArray[np.float64]:
        """Unit normal, pointing to the side that is removed."""
        return -self.direction if self.flipped else self.direction

    @property
    def origin(self) -> NDArray[np.float64]:
        """A point [m] on the plane."""
        return self.center + self.offset * self.direction

    def kept_span(
        self, origin: NDArray[np.float64], direction: NDArray[np.float64]
    ) -> Optional[tuple[float, float]]:
        """The part of a ray that lies on the side the plane keeps.

        Args:
            origin: Start of the ray [m].
            direction: Unit direction of the ray.

        Returns:
            Distances [m] along the ray where the kept part starts and ends
            (the end may be infinite), or ``None`` if the plane removes the
            whole ray. A disabled plane keeps all of it.
        """
        if not self.enabled:
            return 0.0, float(np.inf)
        height = float(np.dot(self.normal, origin - self.origin))
        slope = float(np.dot(self.normal, direction))
        if slope == 0.0:
            return (0.0, float(np.inf)) if height <= 0.0 else None
        crossing = -height / slope
        if slope > 0.0:
            # Heading into the removed side: kept up to the crossing.
            return (0.0, crossing) if crossing >= 0.0 else None
        return max(crossing, 0.0), float(np.inf)

    def set_axis(self, axis: str) -> None:
        """Face the plane along ``"x"``, ``"y"`` or ``"z"`` through the center."""
        if axis not in self._AXES:
            raise ValueError(f"axis must be one of {tuple(self._AXES)}")
        self.azimuth, self.elevation = self._AXES[axis]
        self.offset = 0.0
        self._through = None

    def set_plane(
        self, origin: NDArray[np.float64], normal: NDArray[np.float64]
    ) -> None:
        """Put the plane through a point [m], with a normal to the removed side."""
        x, y, z = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
        self.azimuth = float(np.degrees(np.arctan2(y, x)))
        self.elevation = float(np.degrees(np.arcsin(z)))
        self.flipped = False
        self._through = np.asarray(origin, dtype=np.float64)
        self._keep_through()

    def _keep_through(self) -> None:
        """Keep the plane through its point when the center of the meshes moves."""
        if self._through is not None:
            self.offset = float((self._through - self.center) @ self.direction)

    def forget(self) -> None:
        """Start the box of seen meshes anew, for a scene that was replaced."""
        self._lower = np.full(3, np.inf)
        self._upper = np.full(3, -np.inf)
        self._seen.clear()
        self._through = None
        # The meshes of the scene before may never be clipped again.
        self._buffers.clear()

    @property
    def sized(self) -> bool:
        """Whether a mesh was seen, so the plane has a center and a size."""
        return bool(self._seen)

    def observe(self, name: str, points: Any) -> None:
        """Grow the box of seen meshes by a mesh, the first time its name is seen.

        A mesh without points is not seen yet: it may have points later.
        """
        if name in self._seen or points.shape[0] == 0:
            return
        self._seen.add(name)
        array = points.numpy()
        self._lower = np.minimum(self._lower, array.min(axis=0))
        self._upper = np.maximum(self._upper, array.max(axis=0))
        self._keep_through()

    def clip(
        self, name: str, points: Any, indices: Any, scalars: Optional[Any] = None
    ) -> tuple[Any, Any, Optional[Any]]:
        """Return a mesh with the removed side cut away.

        Args:
            name: Mesh name; output buffers are kept per name and reused.
            points: Warp ``vec3`` vertices [m].
            indices: Flat Warp ``int32`` triangle indices.
            scalars: Optional Warp ``float32`` per-vertex values to interpolate.

        Returns:
            Points, indices and scalars of the clipped mesh, which have the
            same sizes every call for a mesh of the same size. A mesh without
            points is returned as it is: it has nothing to cut, and its scalars
            may still have the size of an earlier frame.
        """
        vertices, triangles = points.shape[0], indices.shape[0] // 3
        if vertices == 0:
            return points, indices, scalars
        buffers = self._buffers.get(name)
        if (
            buffers is None
            or buffers[0].shape[0] != vertices + 3 * triangles
            or buffers[1].shape[0] != 6 * triangles
        ):
            buffers = (
                wp.empty(vertices + 3 * triangles, dtype=wp.vec3, device=points.device),
                wp.empty(6 * triangles, dtype=wp.int32, device=points.device),
                wp.empty(
                    vertices + 3 * triangles, dtype=wp.float32, device=points.device
                ),
            )
            self._buffers[name] = buffers
        out_points, out_indices, out_scalars = buffers
        wp.copy(out_points, points, count=vertices)
        if scalars is not None:
            wp.copy(out_scalars, scalars, count=vertices)
        if self._unused is None or self._unused.device != points.device:
            self._unused = wp.zeros(1, dtype=wp.float32, device=points.device)
        origin, normal = self.origin, self.normal
        wp.launch(
            _clip_triangles_kernel,
            dim=triangles,
            inputs=[
                points,
                indices,
                scalars if scalars is not None else self._unused,
                1 if scalars is not None else 0,
                wp.vec3(*origin),
                wp.vec3(*normal),
                vertices,
            ],
            outputs=[out_points, out_scalars, out_indices],
            device=points.device,
        )
        return out_points, out_indices, out_scalars if scalars is not None else None

    def release(self, name: str) -> None:
        """Free the output buffers of a mesh, which may never be clipped again."""
        self._buffers.pop(name, None)

    def quad(self) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
        """Return a rectangle [m] on the plane, as points and triangle indices.

        The rectangle spans the box around every mesh seen, measured along its
        two sides, plus a margin; it is 2 m wide before any mesh is seen.
        """
        normal = self.direction
        helper = (
            np.array([0.0, 0.0, 1.0])
            if abs(normal[2]) < 0.9
            else np.array([1.0, 0.0, 0.0])
        )
        u = np.cross(normal, helper)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        if np.all(np.isfinite(self._lower)):
            box = self._QUAD_MARGIN * (self._upper - self._lower) / 2.0
            u, v = u * (np.abs(u) @ box), v * (np.abs(v) @ box)
        origin = self.origin
        corners = [-u - v, u - v, u + v, -u + v]
        points = np.array([origin + corner for corner in corners], np.float32)
        return points, np.array([0, 1, 2, 0, 2, 3], np.int32)


class CuttingTarget:
    """A draw target that clips meshes by a plane before passing them on.

    Points, lines and images are passed through unclipped. The plane's own rectangle is
    drawn translucent when the plane is enabled or seeds a flow field.
    """

    def __init__(self, inner: Any, plane: ProcessCuttingPlane) -> None:
        """Wrap ``inner``, a draw target such as the Newton viewer's."""
        self.inner = inner
        self.plane = plane
        self._device: Any = None

    def log_mesh(
        self,
        name: str,
        points: Any,
        indices: Any,
        *,
        scalars: Optional[Any] = None,
        on_plane: bool = False,
        **options: Any,
    ) -> None:
        """Draw a mesh, cut by the plane when it is enabled.

        The cut opens the surface, so the inside is seen through it: both sides
        of every triangle are drawn while the plane is enabled. A hidden mesh
        is not cut and keeps no buffers. A mesh ``on_plane`` is drawn as it is.
        """
        self._device = points.device
        if not on_plane:
            self.plane.observe(name, points)
        if options.get("hidden", False):
            self.plane.release(name)
        elif self.plane.enabled and not on_plane:
            points, indices, scalars = self.plane.clip(name, points, indices, scalars)
            options["backface_culling"] = False
        if scalars is None:
            self.inner.log_mesh(name, points, indices, **options)
        else:
            self.inner.log_mesh(name, points, indices, scalars=scalars, **options)

    def remove_mesh(self, name: str) -> None:
        """Remove a mesh, with its output buffers."""
        self.plane.release(name)
        self.inner.remove_mesh(name)

    def log_points(self, *args: Any, **kwargs: Any) -> None:
        """Draw points, unclipped."""
        self.inner.log_points(*args, **kwargs)

    def log_lines(self, *args: Any, **kwargs: Any) -> None:
        """Draw lines, unclipped."""
        self.inner.log_lines(*args, **kwargs)

    def log_arrows(self, *args: Any, **kwargs: Any) -> None:
        """Draw arrows, unclipped."""
        self.inner.log_arrows(*args, **kwargs)

    def log_image(self, *args: Any, **kwargs: Any) -> None:
        """Draw an image, unclipped."""
        self.inner.log_image(*args, **kwargs)

    def draw_plane(self, seeding: bool = False, covered: bool = False) -> None:
        """Draw the plane's rectangle, hidden when its opacity is 0.

        Args:
            seeding: Whether a flow field is seeded on the plane, which shows
                the rectangle of a plane that is not enabled.
            covered: Whether a mesh is drawn on the plane, which marks it in place
                of the rectangle.
        """
        points, indices = self.plane.quad()
        device = self._device if self._device is not None else wp.get_device()
        self.inner.log_mesh(
            "cutting_plane",
            wp.array(points, dtype=wp.vec3, device=device),
            wp.array(indices, dtype=wp.int32, device=device),
            color=(0.25, 0.6, 1.0),
            opacity=self.plane.opacity,
            dynamic=True,
            hidden=covered
            or self.plane.opacity <= 0.0
            or not (self.plane.enabled or seeding),
            backface_culling=False,
        )
