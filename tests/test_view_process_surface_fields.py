"""Tests of ProcessSurfaceFields on surfaces with known strain and curvature."""

from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from numpy.typing import NDArray

from monai_physio.view.process_surface_fields import ProcessSurfaceFields

pytestmark = pytest.mark.requires_gpu

_RADIUS = 0.05
#: Far from the origin compared with the triangles, as anatomy in scanner space is.
_CENTER = np.array([0.4, -0.3, 1.2])


def _sphere() -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Points and triangles of a sphere of radius 5 cm, triangles facing outward."""
    sphere = pv.Icosphere(radius=_RADIUS, nsub=4)
    triangles = sphere.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    return np.asarray(sphere.points, dtype=np.float64) + _CENTER, triangles


def _sheet() -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """A flat 1 cm sheet of irregular triangles in the plane z = 0."""
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(np.arange(6.0), np.arange(6.0)), axis=-1).reshape(-1, 2)
    grid += rng.uniform(-0.2, 0.2, grid.shape)
    points = np.c_[grid * 0.002, np.zeros(len(grid))]
    quads = [(r * 6 + c, r * 6 + c + 1, r * 6 + c + 7, r * 6 + c + 6)
             for r in range(5) for c in range(5)]  # fmt: skip
    triangles = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    return points + _CENTER, np.asarray(triangles, dtype=np.int32)


def test_a_sphere_has_mean_curvature_one_over_its_radius() -> None:
    """Positive for outward-facing triangles, negative when they face inward."""
    points, triangles = _sphere()
    curvature = ProcessSurfaceFields(triangles).mean_curvature(points)
    np.testing.assert_allclose(curvature, 1.0 / _RADIUS, rtol=0.02)
    inward = ProcessSurfaceFields(triangles[:, ::-1]).mean_curvature(points)
    np.testing.assert_allclose(inward, -1.0 / _RADIUS, rtol=0.02)


def test_a_flat_sheet_has_no_curvature_inside() -> None:
    """Interior points of a plane have zero mean curvature; the rim is not a surface."""
    points, triangles = _sheet()
    curvature = ProcessSurfaceFields(triangles).mean_curvature(points)
    interior = [r * 6 + c for r in range(1, 5) for c in range(1, 5)]
    np.testing.assert_allclose(curvature[interior], 0.0, atol=1e-2)


def test_a_uniform_stretch_gives_its_exact_strains() -> None:
    """Stretching x by 1.2 and y by 0.9: E = diag(0.22, -0.095), area change 8%."""
    points, triangles = _sheet()
    stretched = (points - _CENTER) * [1.2, 0.9, 1.0] + _CENTER
    strains = ProcessSurfaceFields(triangles).strains(points, stretched)
    np.testing.assert_allclose(strains["area strain"], 0.08, atol=1e-4)
    np.testing.assert_allclose(strains["max principal strain"], 0.22, atol=1e-4)
    np.testing.assert_allclose(strains["min principal strain"], -0.095, atol=1e-4)


def test_a_rigid_motion_gives_no_strain() -> None:
    """A rotation about a tilted axis and a translation leave every strain at zero."""
    points, triangles = _sphere()
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    angle = 0.7
    cross = np.cross(np.eye(3), axis)
    rotation = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
    moved = (points - _CENTER) @ rotation.T + _CENTER + [0.01, -0.02, 0.03]
    strains = ProcessSurfaceFields(triangles).strains(points, moved)
    for values in strains.values():
        np.testing.assert_allclose(values, 0.0, atol=2e-4)


def test_an_inflated_sphere_stretches_equally_in_every_direction() -> None:
    """Radius times 1.1: area strain 0.21 and both principal strains 0.105."""
    points, triangles = _sphere()
    inflated = (points - _CENTER) * 1.1 + _CENTER
    strains = ProcessSurfaceFields(triangles).strains(points, inflated)
    np.testing.assert_allclose(strains["area strain"], 0.21, atol=2e-4)
    np.testing.assert_allclose(strains["max principal strain"], 0.105, atol=2e-4)
    np.testing.assert_allclose(strains["min principal strain"], 0.105, atol=2e-4)


def test_inputs_are_validated() -> None:
    points, triangles = _sheet()
    fields = ProcessSurfaceFields(triangles)
    with pytest.raises(ValueError, match="three point indices"):
        ProcessSurfaceFields(np.array([0, 1], dtype=np.int32))
    with pytest.raises(ValueError, match="same shape"):
        fields.strains(points, points[:-1])
    with pytest.raises(ValueError, match="missing"):
        fields.mean_curvature(points[:10])
    with pytest.raises(ValueError, match=r"shape \(n, 3\)"):
        fields.mean_curvature(points[:, :2])
