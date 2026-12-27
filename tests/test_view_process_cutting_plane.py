"""Tests of the GPU cutting plane on small meshes with known areas."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pytest
import warp as wp

from monai_physio.view.process_cutting_plane import CuttingTarget, ProcessCuttingPlane

pytestmark = pytest.mark.requires_gpu


def _mesh(points: Any, triangles: Any) -> tuple[Any, Any]:
    return (
        wp.array(np.asarray(points, np.float32), dtype=wp.vec3),
        wp.array(np.asarray(triangles, np.int32).ravel(), dtype=wp.int32),
    )


def _kept(points: Any, indices: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return vertex positions and the non-degenerate triangles of a clipped mesh."""
    vertices = points.numpy()
    triangles = indices.numpy().reshape(-1, 3)
    return vertices, triangles[~np.all(triangles == 0, axis=1)]


def _area(vertices: np.ndarray, triangles: np.ndarray) -> float:
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())


@pytest.fixture
def plane() -> ProcessCuttingPlane:
    """A plane through the origin facing +X that removes x > 0."""
    result = ProcessCuttingPlane()
    result.enabled = True
    return result


def test_the_removed_side_is_cut_exactly(plane: ProcessCuttingPlane) -> None:
    """A triangle of area 1 cut through its middle keeps area 0.5, inside x <= 0."""
    points, indices = _mesh([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    out_points, out_indices, _ = plane.clip("t", points, indices)
    vertices, triangles = _kept(out_points, out_indices)
    assert _area(vertices, triangles) == pytest.approx(0.5, abs=1e-6)
    assert vertices[np.unique(triangles)][:, 0].max() <= 1e-6


@pytest.mark.parametrize(
    ("corners", "area"),
    [
        ([[-3, 0, 0], [-1, 0, 0], [-2, 1, 0]], 1.0),  # all behind: kept whole
        ([[1, 0, 0], [3, 0, 0], [2, 1, 0]], 0.0),  # all in front: removed
        ([[-1, 0, 0], [-1, 1, 0], [1, 0, 0]], 0.75),  # one corner in front: 1 - 0.25
    ],
)
def test_triangles_wholly_on_one_side_or_with_one_corner_cut(
    plane: ProcessCuttingPlane, corners: list[list[float]], area: float
) -> None:
    """Kept areas for a triangle behind, in front of, and cut by the plane."""
    points, indices = _mesh(corners, [[0, 1, 2]])
    vertices, triangles = _kept(*plane.clip("t", points, indices)[:2])
    assert _area(vertices, triangles) == pytest.approx(area, abs=1e-6)


def test_every_corner_pattern_keeps_the_winding(plane: ProcessCuttingPlane) -> None:
    """Triangles cut in each of the six patterns still face the same way (+Z)."""
    base = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    for shift in (0.0, 0.5, -0.5, 1.5, -1.5):
        for roll in range(3):
            corners = np.roll(base, roll, axis=0) + [shift, 0.0, 0.0]
            points, indices = _mesh(corners, [[0, 1, 2]])
            vertices, triangles = _kept(
                *plane.clip(f"t{shift}{roll}", points, indices)[:2]
            )
            if not len(triangles):
                continue
            a, b, c = (vertices[triangles[:, k]] for k in range(3))
            assert np.all(
                np.cross(b - a, c - a)[:, 2] >= -1e-6
            )  # zero-area when a corner is on the plane


def test_scalars_are_interpolated_onto_the_cut(plane: ProcessCuttingPlane) -> None:
    """With the scalar equal to x, every kept vertex still has scalar equal to x."""
    pyvista = pytest.importorskip("pyvista")
    sphere = pyvista.Sphere(
        radius=1.0, theta_resolution=24, phi_resolution=24
    ).triangulate()
    vertices = np.asarray(sphere.points, np.float32)
    points, indices = _mesh(vertices, np.asarray(sphere.faces).reshape(-1, 4)[:, 1:])
    scalars = wp.array(vertices[:, 0].copy(), dtype=wp.float32)
    plane.offset = 0.25
    out_points, out_indices, out_scalars = plane.clip("s", points, indices, scalars)
    assert out_scalars is not None
    kept_vertices, triangles = _kept(out_points, out_indices)
    used = np.unique(triangles)
    np.testing.assert_allclose(
        out_scalars.numpy()[used], kept_vertices[used][:, 0], atol=1e-5
    )
    assert kept_vertices[used][:, 0].max() <= plane.origin[0] + 1e-5


def test_scalars_are_returned_only_when_given(plane: ProcessCuttingPlane) -> None:
    """A mesh can be cut without scalars, then with them, then without again."""
    points, indices = _mesh(
        np.array([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), np.array([[0, 1, 2]])
    )
    scalars = wp.array([0.0, 1.0, 2.0], dtype=wp.float32)
    assert plane.clip("m", points, indices)[2] is None
    cut = plane.clip("m", points, indices, scalars)[2]
    assert cut is not None
    np.testing.assert_allclose(cut.numpy()[:3], [0.0, 1.0, 2.0])
    assert plane.clip("m", points, indices)[2] is None


def test_buffers_follow_the_triangle_count_of_a_mesh(
    plane: ProcessCuttingPlane,
) -> None:
    """Two meshes of one name whose points plus three times their triangles
    are equal still get index buffers of their own size."""
    square = _mesh(
        [[-1, 0, 0], [1, 0, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]]
    )
    spare = np.zeros((4, 3), np.float32)
    triangle = _mesh(
        np.concatenate([[[-1, 0, 0], [1, 0, 0], [0, 1, 0]], spare]), [[0, 1, 2]]
    )
    assert plane.clip("m", *square)[1].shape[0] == 12
    assert plane.clip("m", *triangle)[1].shape[0] == 6
    assert _area(*_kept(*plane.clip("m", *triangle)[:2])) == pytest.approx(0.5)
    # A replaced scene gives up the buffers of its meshes.
    before = plane.clip("m", *triangle)[1]
    assert plane.clip("m", *triangle)[1] is before
    plane.forget()
    assert plane.clip("m", *triangle)[1] is not before


def test_flip_keeps_the_other_side_and_sizes_stay_constant(
    plane: ProcessCuttingPlane,
) -> None:
    """Flipping removes x < 0 instead; output sizes do not change as the plane moves."""
    pyvista = pytest.importorskip("pyvista")
    sphere = pyvista.Sphere(
        radius=1.0, theta_resolution=24, phi_resolution=24
    ).triangulate()
    points, indices = _mesh(
        sphere.points, np.asarray(sphere.faces).reshape(-1, 4)[:, 1:]
    )
    first = plane.clip("m", points, indices)
    kept_behind = _area(*_kept(*first[:2]))
    plane.flipped = True
    plane.offset = 0.3
    second = plane.clip("m", points, indices)
    assert second[0].shape == first[0].shape and second[1].shape == first[1].shape
    vertices, triangles = _kept(*second[:2])
    assert vertices[np.unique(triangles)][:, 0].min() >= plane.origin[0] - 1e-5
    # Half a sphere each way, less the 0.3 m the plane moved toward the removed side.
    assert _area(vertices, triangles) < kept_behind


def test_plane_geometry_and_axes() -> None:
    """Axis presets give unit normals; flipping reverses them; bad axes raise."""
    plane = ProcessCuttingPlane()
    for axis, expected in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
        plane.set_axis(axis)
        np.testing.assert_allclose(plane.normal, expected, atol=1e-12)
    plane.flipped = True
    np.testing.assert_allclose(plane.normal, [0, 0, -1], atol=1e-12)
    with pytest.raises(ValueError, match="axis"):
        plane.set_axis("w")
    quad, triangles = plane.quad()
    assert quad.shape == (4, 3) and triangles.tolist() == [0, 1, 2, 0, 2, 3]
    np.testing.assert_allclose((quad - plane.origin) @ plane.direction, 0.0, atol=1e-5)


def test_a_plane_through_a_point_stays_there_as_the_scene_grows() -> None:
    """The plane is set before the meshes are seen, and holds its place."""
    plane = ProcessCuttingPlane()
    origin, normal = np.array([0.2, -0.1, 0.3]), np.array([1.0, 2.0, -2.0]) / 3.0
    plane.set_plane(origin, 5.0 * normal)
    for name, center in (("a", (0.0, 0.0, 0.0)), ("b", (4.0, 1.0, -2.0))):
        points, _ = _mesh(np.add(center, np.eye(3)), [0, 1, 2])
        plane.observe(name, points)
        np.testing.assert_allclose(plane.normal, normal, atol=1e-9)
        assert (origin - plane.origin) @ normal == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_a_flat_mesh_on_the_plane_is_kept_whole(axis: str, flipped: bool) -> None:
    plane = ProcessCuttingPlane()
    plane.set_axis(axis)
    plane.flipped = flipped
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    points, indices = _mesh(
        np.insert(square, "xyz".index(axis), 0, axis=1), [[0, 1, 2], [0, 2, 3]]
    )
    plane.observe("t", points)
    vertices, triangles = _kept(*plane.clip("t", points, indices)[:2])
    assert _area(vertices, triangles) == pytest.approx(4.0)


class _Recorder:
    def __init__(self) -> None:
        self.meshes: dict[str, dict[str, Any]] = {}

    def log_mesh(
        self,
        name: str,
        points: Any,
        indices: Any,
        *,
        scalars: Optional[Any] = None,
        **options: Any,
    ) -> None:
        self.meshes[name] = {
            "points": points,
            "indices": indices,
            "scalars": scalars,
            **options,
        }


def test_the_rectangle_spans_the_box_of_the_scene() -> None:
    """Facing +X it covers the y and z extent of the meshes, plus a tenth."""
    plane = ProcessCuttingPlane()
    np.testing.assert_allclose(np.ptp(plane.quad()[0], axis=0), [0.0, 2.0, 2.0])
    points, _ = _mesh([[0, -1, 0], [3, 1, 0], [0, 0, 4]], [[0, 1, 2]])
    plane.observe("t", points)
    corners, _ = plane.quad()
    np.testing.assert_allclose(corners.mean(axis=0), [1.5, 0.0, 2.0], atol=1e-6)
    np.testing.assert_allclose(np.ptp(corners, axis=0), [0.0, 2.2, 4.4], atol=1e-6)
    plane.set_axis("z")
    np.testing.assert_allclose(
        np.ptp(plane.quad()[0], axis=0), [3.3, 2.2, 0.0], atol=1e-6
    )


def test_a_mesh_without_points_is_not_seen() -> None:
    """It gives the box nothing, and counts once it has points."""
    plane = ProcessCuttingPlane()
    plane.observe("t", wp.empty(0, dtype=wp.vec3))
    assert not plane.sized
    points, _ = _mesh([[0, -1, 0], [3, 1, 0], [0, 0, 4]], [[0, 1, 2]])
    plane.observe("t", points)
    assert plane.sized


def test_target_passes_meshes_through_until_enabled() -> None:
    """Disabled: the mesh is untouched and the plane square is hidden; enabled: clipped."""
    recorder = _Recorder()
    plane = ProcessCuttingPlane()
    target = CuttingTarget(recorder, plane)
    points, indices = _mesh([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    target.log_mesh("t", points, indices, color=(1.0, 0.0, 0.0))
    target.draw_plane()
    assert recorder.meshes["t"]["points"] is points
    assert "backface_culling" not in recorder.meshes["t"]
    assert recorder.meshes["cutting_plane"]["hidden"]
    # A flow field seeded on the plane shows its rectangle, unless its opacity is 0.
    target.draw_plane(seeding=True)
    assert not recorder.meshes["cutting_plane"]["hidden"]
    plane.opacity = 0.0
    target.draw_plane(seeding=True)
    assert recorder.meshes["cutting_plane"]["hidden"]
    plane.opacity = 0.5
    plane.enabled = True
    target.log_mesh("t", points, indices, color=(1.0, 0.0, 0.0))
    target.draw_plane()
    assert recorder.meshes["t"]["points"] is not points
    assert recorder.meshes["t"]["backface_culling"] is False
    assert recorder.meshes["t"]["color"] == (1.0, 0.0, 0.0)
    assert recorder.meshes["cutting_plane"]["hidden"] is False


def test_a_hidden_mesh_is_not_cut_and_keeps_no_buffers() -> None:
    """It may stay hidden, or never be drawn again."""
    recorder = _Recorder()
    plane = ProcessCuttingPlane()
    plane.enabled = True
    target = CuttingTarget(recorder, plane)
    points, indices = _mesh([[-1, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    target.log_mesh("t", points, indices, hidden=False)
    assert list(plane._buffers) == ["t"]
    target.log_mesh("t", points, indices, hidden=True)
    assert plane._buffers == {}
    assert recorder.meshes["t"]["points"] is points
    assert recorder.meshes["t"]["hidden"]


def test_kept_span_is_the_part_of_a_ray_the_plane_does_not_remove() -> None:
    """A plane facing +x through the origin removes x > 0."""
    plane = ProcessCuttingPlane()
    along = np.array([1.0, 0.0, 0.0])
    left, right = np.array([-2.0, 0.0, 0.0]), np.array([3.0, 0.0, 0.0])
    assert plane.kept_span(right, along) == (0.0, np.inf)  # Disabled: all kept.
    plane.set_axis("x")
    plane.enabled = True
    assert plane.kept_span(left, along) == pytest.approx((0.0, 2.0))
    assert plane.kept_span(right, -along) == pytest.approx((3.0, np.inf))
    assert plane.kept_span(right, along) is None
    upward = np.array([0.0, 0.0, 1.0])
    assert plane.kept_span(left, upward) == (0.0, np.inf)
    assert plane.kept_span(right, upward) is None
