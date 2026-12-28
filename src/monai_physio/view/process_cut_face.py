"""The face where a plane cuts a tetrahedral mesh, colored by a field.

:class:`ProcessCutFace` finds the triangles on the GPU with Warp. The value at
each of their corners is interpolated along the edge of the tetrahedron that the
plane crosses, so the face shows the linear field of the mesh exactly.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from numpy.typing import NDArray

#: The corners of a tetrahedron in the order of their sides, and a count.
_Corners = wp.types.vector(length=5, dtype=wp.int32)


@wp.func
def _corners_by_side(
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    tetrahedra: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    tet: int,
    origin: wp.vec3,
    normal: wp.vec3,
) -> _Corners:  # type: ignore[valid-type]
    """The corners at or below the plane, then those above, and how many are below."""
    sorted_corners = _Corners()
    below = wp.int32(0)
    above = wp.int32(3)
    for k in range(4):
        corner = tetrahedra[tet, k]
        if wp.dot(normal, points[corner] - origin) <= 0.0:
            sorted_corners[below] = corner
            below += 1
        else:
            sorted_corners[above] = corner
            above -= 1
    sorted_corners[4] = below
    return sorted_corners  # type: ignore[no-any-return]


@wp.kernel
def _count_kernel(
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    tetrahedra: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    origin: wp.vec3,
    normal: wp.vec3,
    counts: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
) -> None:
    """Number of triangles in which the plane cuts each tetrahedron."""
    tet = wp.tid()
    corners = _corners_by_side(points, tetrahedra, tet, origin, normal)  # type: ignore[arg-type]
    below = corners[4]
    counts[tet] = wp.min(below, 4 - below)


@wp.func
def _write_corner(
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    values: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    scalar: wp.bool,
    a: wp.int32,
    b: wp.int32,
    origin: wp.vec3,
    normal: wp.vec3,
    slot: wp.int32,
    out_points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    out_values: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    """Write the point where the plane crosses the edge between two corners."""
    height_a = wp.dot(normal, points[a] - origin)
    height_b = wp.dot(normal, points[b] - origin)
    along = height_a / (height_a - height_b)
    out_points[slot] = wp.lerp(points[a], points[b], along)
    value = wp.lerp(values[a], values[b], along)
    out_values[slot] = wp.where(scalar, value[0], wp.length(value))


@wp.kernel
def _cut_kernel(
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    values: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    scalar: wp.bool,
    tetrahedra: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    origin: wp.vec3,
    normal: wp.vec3,
    starts: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    out_points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    out_values: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    """Write the triangles in which the plane cuts a tetrahedron."""
    tet = wp.tid()
    c = _corners_by_side(points, tetrahedra, tet, origin, normal)  # type: ignore[arg-type]
    slot = 3 * starts[tet]
    if c[4] == 2:
        # The four crossed edges, in order around the cut.
        firsts = wp.vec4i(c[0], c[0], c[1], c[1])
        seconds = wp.vec4i(c[2], c[3], c[3], c[2])
        for k in range(3):
            _write_corner(
                points, values, scalar,
                firsts[k], seconds[k],  # type: ignore[index]
                origin, normal, slot + k, out_points, out_values,
            )  # fmt: skip
            other = wp.where(k == 0, 0, k + 1)
            _write_corner(
                points, values, scalar,
                firsts[other], seconds[other],  # type: ignore[index]
                origin, normal, slot + 3 + k, out_points, out_values,
            )  # fmt: skip
    elif c[4] == 1 or c[4] == 3:
        alone = wp.where(c[4] == 1, c[0], c[3])
        for k in range(3):
            other = wp.where(c[4] == 1, c[k + 1], c[k])
            _write_corner(
                points, values, scalar, alone, other, origin,
                normal, slot + k, out_points, out_values,
            )  # fmt: skip


class ProcessCutFace:
    """Cut a tetrahedral mesh by a plane."""

    @staticmethod
    def cut(
        points: wp.array,
        values: wp.array,
        scalar: bool,
        tetrahedra: wp.array,
        origin: NDArray[np.float64],
        normal: NDArray[np.float64],
    ) -> tuple[wp.array, wp.array]:
        """Return the triangles of the cut.

        Args:
            points: Vertices of the mesh, a Warp ``vec3`` array.
            values: Field at the vertices, a Warp ``vec3`` array.
            scalar: Whether the field is the first component of ``values`` only.
            tetrahedra: Vertex indices of shape (m, 4), a Warp ``int32`` array.
            origin: A point on the plane.
            normal: Unit normal of the plane.

        Returns:
            Three points per triangle, and the field at each: the value of a
            scalar field, and the length of the interpolated vector otherwise.
            Both are empty when the plane does not cross the mesh.
        """
        device = points.device
        count = tetrahedra.shape[0]
        if not count:
            return (
                wp.empty(0, dtype=wp.vec3, device=device),
                wp.empty(0, dtype=wp.float32, device=device),
            )
        plane = [wp.vec3(*origin), wp.vec3(*normal)]
        triangles = wp.empty(count, dtype=wp.int32, device=device)
        wp.launch(
            _count_kernel,
            dim=count,
            inputs=[points, tetrahedra, *plane],
            outputs=[triangles],
            device=device,
        )
        ends = wp.empty_like(triangles)
        wp.utils.array_scan(triangles, ends, inclusive=True)
        total = int(ends[-1:].numpy()[0])
        out_points = wp.empty(3 * total, dtype=wp.vec3, device=device)
        out_values = wp.empty(3 * total, dtype=wp.float32, device=device)
        if total:
            starts = wp.empty_like(triangles)
            wp.utils.array_scan(triangles, starts, inclusive=False)
            wp.launch(
                _cut_kernel,
                dim=count,
                inputs=[points, values, scalar, tetrahedra, *plane, starts],
                outputs=[out_points, out_values],
                device=device,
            )
        return out_points, out_values
