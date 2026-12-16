"""Strain and curvature of a moving triangle surface, computed on the GPU.

:class:`ProcessSurfaceFields` derives per-point values from the points of a
surface alone, so a viewer can color a moving surface without the file
carrying those values:

- **Strain** compares the surface with a reference frame. For each triangle
  the in-plane right Cauchy-Green tensor ``C`` follows from its reference and
  current edges, and the Green-Lagrange strain is ``E = (C - I) / 2``. The
  **principal strains** are the two eigenvalues of ``E`` (largest and smallest
  stretch directions in the surface) and the **area strain** is
  ``sqrt(det C) - 1``, the relative change of area. A rigid motion gives zero.
- **Mean curvature** ``H`` follows from the cotangent Laplacian of the points,
  ``sum_j (cot a_ij + cot b_ij) (x_i - x_j) / (2 A_i) = 2 H n``, with ``A_i``
  the mixed Voronoi area of point ``i`` (Meyer, Desbrun, Schroder and Barr,
  "Discrete differential-geometry operators for triangulated 2-manifolds",
  2003): the Voronoi area in triangles without an obtuse angle, and half of
  an obtuse triangle's area at its obtuse corner, a quarter at the other two.
  It is positive where
  the surface bulges toward its outward normal (a sphere of radius ``r`` with
  outward-facing triangles has ``H = 1 / r``).

Triangle values are averaged to the points with the triangle areas as weights
(reference areas for strain). These are surface (membrane) strains: they say
nothing about strain through the thickness of a wall, and they are not stress.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import warp as wp
from numpy.typing import NDArray

from ..monai_physio_base import MONAIPhysioBase


@wp.kernel
def _strain_kernel(
    reference: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    indices: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    weight: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    area_strain: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    max_strain: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    min_strain: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    t = wp.tid()
    i = indices[3 * t]
    j = indices[3 * t + 1]  # type: ignore[operator]
    k = indices[3 * t + 2]  # type: ignore[operator]
    edge1 = reference[j] - reference[i]
    edge2 = reference[k] - reference[i]
    normal = wp.cross(edge1, edge2)
    double_area = wp.length(normal)
    length1 = wp.length(edge1)
    if double_area <= 0.0 or length1 <= 0.0:
        return
    # Reference edges in an orthonormal basis (u, v) of the triangle's plane:
    # edge1 = (a, 0), edge2 = (b, c).
    u = edge1 / length1
    v = wp.cross(normal / double_area, u)
    a = length1
    b = wp.dot(edge2, u)
    c = wp.dot(edge2, v)
    # M maps the basis to reference edge coordinates: [[p, q], [0, r]].
    p = 1.0 / a
    q = -b / (a * c)
    r = 1.0 / c
    # Metric of the current edges, then C = M^T G M.
    current1 = points[j] - points[i]
    current2 = points[k] - points[i]
    g11 = wp.dot(current1, current1)
    g12 = wp.dot(current1, current2)
    g22 = wp.dot(current2, current2)
    c11 = p * p * g11
    c12 = p * (q * g11 + r * g12)
    c22 = q * q * g11 + 2.0 * q * r * g12 + r * r * g22
    e11 = 0.5 * (c11 - 1.0)
    e22 = 0.5 * (c22 - 1.0)
    e12 = 0.5 * c12
    mean = 0.5 * (e11 + e22)
    radius = wp.sqrt(0.25 * (e11 - e22) * (e11 - e22) + e12 * e12)
    stretch = wp.sqrt(wp.max(c11 * c22 - c12 * c12, 0.0)) - 1.0
    area = 0.5 * double_area
    for corner in range(3):
        vertex = indices[3 * t + corner]  # type: ignore[operator]
        wp.atomic_add(weight, vertex, area)
        wp.atomic_add(area_strain, vertex, area * stretch)
        wp.atomic_add(max_strain, vertex, area * (mean + radius))
        wp.atomic_add(min_strain, vertex, area * (mean - radius))


@wp.kernel
def _divide_kernel(
    weight: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    values: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    vertex = wp.tid()
    if weight[vertex] > 0.0:
        values[vertex] = values[vertex] / weight[vertex]


@wp.kernel
def _laplacian_kernel(
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    indices: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    laplacian: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    normal: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    area: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    t = wp.tid()
    face_normal = wp.cross(
        points[indices[3 * t + 1]] - points[indices[3 * t]],  # type: ignore[operator]
        points[indices[3 * t + 2]] - points[indices[3 * t]],  # type: ignore[operator]
    )
    double_area = wp.length(face_normal)
    if double_area <= 0.0:
        return
    # Cotangent of the angle at each corner; a negative one marks an obtuse angle.
    cotangents = wp.vec3(0.0, 0.0, 0.0)
    obtuse = wp.int32(-1)
    for corner in range(3):
        k = indices[3 * t + corner]  # type: ignore[operator]
        i = indices[3 * t + (corner + 1) % 3]  # type: ignore[operator]
        j = indices[3 * t + (corner + 2) % 3]  # type: ignore[operator]
        cotangents[corner] = (
            wp.dot(points[i] - points[k], points[j] - points[k]) / double_area
        )
        if cotangents[corner] < 0.0:
            obtuse = corner  # type: ignore[assignment]
    for corner in range(3):
        k = indices[3 * t + corner]  # type: ignore[operator]
        i = indices[3 * t + (corner + 1) % 3]  # type: ignore[operator]
        j = indices[3 * t + (corner + 2) % 3]  # type: ignore[operator]
        # The angle at k is opposite the edge from i to j.
        edge = points[i] - points[j]
        wp.atomic_add(laplacian, i, 0.5 * cotangents[corner] * edge)
        wp.atomic_add(laplacian, j, -0.5 * cotangents[corner] * edge)
        wp.atomic_add(normal, k, face_normal)
        if obtuse < 0:
            # Voronoi area: this edge's share goes to both of its points.
            share = wp.dot(edge, edge) * cotangents[corner] / 8.0
            wp.atomic_add(area, i, share)
            wp.atomic_add(area, j, share)
        elif corner == obtuse:
            wp.atomic_add(area, k, double_area / 4.0)
        else:
            wp.atomic_add(area, k, double_area / 8.0)


@wp.kernel
def _curvature_kernel(
    laplacian: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    normal: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    area: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    curvature: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    vertex = wp.tid()
    if area[vertex] > 0.0:
        size = wp.length(laplacian[vertex]) / (2.0 * area[vertex])
        if wp.dot(laplacian[vertex], normal[vertex]) < 0.0:
            size = -size
        curvature[vertex] = size


class ProcessSurfaceFields(MONAIPhysioBase):
    """Strain and mean curvature at the points of one triangle surface."""

    #: The values :meth:`strains` returns.
    STRAINS = ("area strain", "max principal strain", "min principal strain")

    def __init__(
        self, triangles: NDArray[np.int32], *, device: Optional[str] = None
    ) -> None:
        """Keep the triangles of the surface; its points may then move.

        Args:
            triangles: Point indices of the triangles, flat or of shape (n, 3).
            device: Warp device; the default CUDA device when omitted.
        """
        super().__init__(class_name=self.__class__.__name__)
        flat = np.ascontiguousarray(triangles, dtype=np.int32).reshape(-1)
        if len(flat) == 0 or len(flat) % 3:
            raise ValueError("triangles must hold three point indices each")
        wp.init()
        self.device = device
        self.triangle_count = len(flat) // 3
        self.point_count = int(flat.max()) + 1
        self.indices = wp.array(flat, dtype=wp.int32, device=device)

    def _upload(
        self, points: NDArray[np.float64], origin: NDArray[np.float64]
    ) -> wp.array:
        """Points relative to ``origin`` on the GPU.

        Subtracting a nearby origin first keeps the single-precision edge
        vectors of small triangles far from the world origin accurate.
        """
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (n, 3)")
        if len(points) < self.point_count:
            raise ValueError("triangles refer to points that are missing")
        return wp.array(  # type: ignore[no-any-return]
            (points - origin).astype(np.float32), dtype=wp.vec3, device=self.device
        )

    def strains(
        self, reference: NDArray[np.float64], points: NDArray[np.float64]
    ) -> dict[str, NDArray[np.float32]]:
        """Surface strains of ``points`` relative to ``reference``, per point.

        Args:
            reference: Points of the reference frame, shape (n, 3).
            points: Points of the same surface at another time, same shape.

        Returns:
            ``"area strain"``, ``"max principal strain"`` and
            ``"min principal strain"`` (dimensionless), each of length ``n``.
            Points of no triangle, or only of triangles without area in the
            reference frame, get zero.
        """
        if np.shape(reference) != np.shape(points):
            raise ValueError("reference and points must have the same shape")
        origin = np.asarray(reference, dtype=np.float64).mean(axis=0)
        count = len(points)
        weight = wp.zeros(count, dtype=wp.float32, device=self.device)
        sums = [wp.zeros(count, dtype=wp.float32, device=self.device) for _ in range(3)]
        wp.launch(
            _strain_kernel,
            dim=self.triangle_count,
            inputs=[
                self._upload(reference, origin),
                self._upload(points, origin),
                self.indices,
                weight,
                *sums,
            ],
            device=self.device,
        )
        for values in sums:
            wp.launch(
                _divide_kernel, dim=count, inputs=[weight, values], device=self.device
            )
        return {name: values.numpy() for name, values in zip(self.STRAINS, sums)}

    def mean_curvature(self, points: NDArray[np.float64]) -> NDArray[np.float32]:
        """Mean curvature at every point, in one over the unit of ``points``.

        Positive where the surface bulges toward the outward normal of its
        triangles. Points of no triangle get zero.

        Args:
            points: Points of the surface, shape (n, 3).
        """
        origin = np.asarray(points, dtype=np.float64).mean(axis=0)
        count = len(points)
        laplacian = wp.zeros(count, dtype=wp.vec3, device=self.device)
        normal = wp.zeros(count, dtype=wp.vec3, device=self.device)
        area = wp.zeros(count, dtype=wp.float32, device=self.device)
        curvature = wp.zeros(count, dtype=wp.float32, device=self.device)
        wp.launch(
            _laplacian_kernel,
            dim=self.triangle_count,
            inputs=[
                self._upload(points, origin),
                self.indices,
                laplacian,
                normal,
                area,
            ],
            device=self.device,
        )
        wp.launch(
            _curvature_kernel,
            dim=count,
            inputs=[laplacian, normal, area, curvature],
            device=self.device,
        )
        return curvature.numpy()  # type: ignore[no-any-return]
