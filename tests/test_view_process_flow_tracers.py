"""Tests of the GPU flow tracers on analytic velocity fields."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from numpy.typing import NDArray

from monai_physio.view.process_flow_tracers import ProcessFlowTracers

pytestmark = pytest.mark.requires_gpu

#: A 41 point grid at 0.05 m, centred on the origin (a 2 m cube).
SPACING = 0.05
N = 41
ORIGIN = (-1.0, -1.0, -1.0)


def _grid() -> NDArray[np.float32]:
    """Grid point positions of shape (N, N, N, 3)."""
    axis = (ORIGIN[0] + SPACING * np.arange(N)).astype(np.float32)
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)


def _tracers(velocity: NDArray[np.float32], radius: float = 10.0) -> ProcessFlowTracers:
    """Tracers over a field whose lumen is the sphere of the given radius."""
    xyz = _grid()
    mask = (np.linalg.norm(xyz, axis=-1) < radius).astype(np.float32)
    tracers = ProcessFlowTracers(ORIGIN, SPACING)
    tracers.load_field(velocity, mask)
    return tracers


def test_uniform_flow_translates_particles_exactly() -> None:
    """A constant velocity moves a particle by velocity x dt."""
    velocity = np.zeros((N, N, N, 3), np.float32)
    velocity[..., 0] = 0.5
    tracers = _tracers(velocity)
    seeds = tracers.seeds(np.array([[-0.5, 0.0, 0.0]], np.float32))
    positions = wp.clone(seeds)
    for _ in range(10):
        tracers.advect(positions, seeds, 0.1)
    np.testing.assert_allclose(positions.numpy()[0], [-0.0, 0.0, 0.0], atol=1e-5)


def test_streamline_in_rigid_rotation_keeps_its_radius() -> None:
    """A streamline of v = (-y, x, 0) stays on its circle."""
    xyz = _grid()
    velocity = np.stack([-xyz[..., 1], xyz[..., 0], np.zeros_like(xyz[..., 0])], -1)
    tracers = _tracers(velocity)
    seeds = tracers.seeds(np.array([[0.6, 0.0, 0.1]], np.float32))
    starts, ends = tracers.streamlines(seeds, steps=60, step_m=0.02)
    path = np.concatenate([starts.numpy(), ends.numpy()[-1:]])
    radius = np.linalg.norm(path[:, :2], axis=1)
    assert np.ptp(radius) < 5e-3
    assert np.allclose(path[:, 2], 0.1, atol=1e-5)
    assert np.linalg.norm(ends.numpy() - starts.numpy(), axis=1).min() > 0.019


def test_streamline_stops_outside_the_lumen() -> None:
    """Segments past the lumen wall have zero length."""
    velocity = np.zeros((N, N, N, 3), np.float32)
    velocity[..., 0] = 1.0
    tracers = _tracers(velocity, radius=0.5)
    seeds = tracers.seeds(np.array([[-0.4, 0.0, 0.0]], np.float32))
    starts, ends = tracers.streamlines(seeds, steps=20, step_m=0.1)
    lengths = np.linalg.norm(ends.numpy() - starts.numpy(), axis=1)
    assert lengths[0] == pytest.approx(0.1, abs=1e-5)
    assert lengths[-1] == 0.0
    assert ends.numpy()[:, 0].max() < 0.5


def test_particles_leaving_the_lumen_reenter_at_a_seed() -> None:
    """A particle pushed out of the lumen restarts at the only seed."""
    velocity = np.zeros((N, N, N, 3), np.float32)
    velocity[..., 0] = 10.0
    tracers = _tracers(velocity, radius=0.5)
    seeds = tracers.seeds(np.array([[-0.4, 0.1, 0.0]], np.float32))
    positions = tracers.seeds(np.array([[0.4, 0.1, 0.0]] * 8, np.float32))
    tracers.advect(positions, seeds, 0.1)
    np.testing.assert_allclose(positions.numpy(), [[-0.4, 0.1, 0.0]] * 8)


def test_invalid_inputs_are_rejected() -> None:
    """Bad grids, fields and seeds raise before launching."""
    with pytest.raises(ValueError, match="spacing"):
        ProcessFlowTracers(ORIGIN, 0.0)
    tracers = ProcessFlowTracers(ORIGIN, SPACING)
    with pytest.raises(RuntimeError, match="load_field"):
        tracers.streamlines(tracers.seeds(np.zeros((1, 3), np.float32)), 2, 0.1)
    with pytest.raises(ValueError, match="mask"):
        tracers.load_field(
            np.zeros((3, 3, 3, 3), np.float32), np.zeros((2, 2, 2), np.float32)
        )
    with pytest.raises(ValueError, match="seed points"):
        tracers.seeds(np.zeros((0, 3), np.float32))


def _cube() -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """The cube [-0.5, 0.5]^3 as six tetrahedra around its diagonal."""
    corners = np.array(
        [[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)],
        np.float32,
    )
    tetrahedra = np.array(
        [
            [0, 1, 3, 7],
            [0, 1, 5, 7],
            [0, 2, 3, 7],
            [0, 2, 6, 7],
            [0, 4, 5, 7],
            [0, 4, 6, 7],
        ],
        np.int32,
    )
    return corners, tetrahedra


def test_tetrahedra_are_sampled_as_their_linear_interpolant() -> None:
    """A linear velocity is exact at grid points in the cube; outside is empty."""
    corners, tetrahedra = _cube()
    gradient = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0], [0.5, 0.0, 1.0]])
    offset = np.array([0.2, -0.1, 0.3])
    tracers = ProcessFlowTracers(ORIGIN, SPACING)
    tracers.load_tetrahedra(
        corners,
        wp.array(tetrahedra, dtype=wp.int32),
        (corners @ gradient.T + offset).astype(np.float32),
        (N, N, N),
    )
    assert tracers.velocity is not None and tracers.mask is not None
    xyz = _grid()
    inside = np.all(np.abs(xyz) <= 0.5 + 1e-6, axis=-1)
    np.testing.assert_array_equal(tracers.mask.numpy() > 0.5, inside)  # type: ignore[attr-defined]
    velocity = tracers.velocity.numpy()  # type: ignore[attr-defined]
    np.testing.assert_allclose(
        velocity[inside], xyz[inside] @ gradient.T + offset, atol=2e-5
    )
    assert not velocity[~inside].any()


def _oblique_grid() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Indices of a 9 x 8 x 7 grid, and its matrix to positions [m].

    It is turned about every axis, has other spacings along each, and lies inside
    the cube of the tracers.
    """
    a, b = np.deg2rad(25.0), np.deg2rad(40.0)
    about_z = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    about_x = [[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]
    to_world = np.eye(4)
    to_world[:3, :3] = (
        np.array(about_z) @ np.array(about_x) @ np.diag([0.1, 0.13, 0.15])
    )
    to_world[:3, 3] = -to_world[:3, :3] @ [4.0, 3.5, 3.0]
    index = np.stack(np.meshgrid(*map(np.arange, (9, 8, 7)), indexing="ij"), axis=-1)
    return index.astype(np.float64), to_world


def test_an_oblique_grid_is_sampled_as_its_trilinear_interpolant() -> None:
    """A linear velocity is exact in the grid; there is none outside of it."""
    gradient = np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 3.0], [0.5, 0.0, 1.0]])
    offset = np.array([5.0, -6.0, 7.0])
    index, to_world = _oblique_grid()
    points = index @ to_world[:3, :3].T + to_world[:3, 3]
    values = (points @ gradient.T + offset).astype(np.float32)
    to_index = np.asarray(np.linalg.inv(to_world), dtype=np.float64)
    tracers = ProcessFlowTracers(ORIGIN, SPACING)
    tracers.load_grid(values, to_index, (N, N, N))
    assert tracers.velocity is not None and tracers.mask is not None
    velocity = tracers.velocity.numpy()  # type: ignore[attr-defined]
    mask = tracers.mask.numpy() > 0.5  # type: ignore[attr-defined]

    xyz = _grid()
    where = xyz @ to_index[:3, :3].T + to_index[:3, 3]
    last = np.array(index.shape[:3]) - 1
    # How far a point is outside the outermost points of the grid, in spacings.
    beyond = np.maximum(-where, where - last).max(axis=-1)
    inside = beyond < -1e-3
    assert inside.sum() > 5000
    np.testing.assert_allclose(
        velocity[inside], xyz[inside] @ gradient.T + offset, atol=2e-5
    )
    np.testing.assert_array_equal(
        mask[np.abs(beyond - 0.5) > 1e-3], (beyond < 0.5)[np.abs(beyond - 0.5) > 1e-3]
    )
    assert not velocity[~mask].any()

    # A point without a velocity is outside the lumen, and so is what is near it.
    hole = np.array([4, 3, 3])
    values[tuple(hole)] = 0.0
    tracers.load_grid(values, to_index, (N, N, N))
    near = (np.abs(where - hole) < 0.499).all(axis=-1)
    away = (np.abs(where - hole) > 0.501).any(axis=-1)
    assert near.any()
    emptied = tracers.mask.numpy() > 0.5  # type: ignore[attr-defined]
    assert not emptied[near].any()
    np.testing.assert_array_equal(emptied[away], mask[away])


def test_the_edge_of_a_field_on_a_grid_keeps_its_values() -> None:
    """Zero vectors are outside the field, and are not blended into it."""
    index, to_world = _oblique_grid()
    values = np.zeros((*index.shape[:3], 3), np.float32)
    values[3:, :5] = [1.0, -2.0, 3.0]
    # Its square is zero in single precision.
    values[0, 0, 0] = [0.0, 1e-30, 0.0]
    tracers = ProcessFlowTracers(ORIGIN, SPACING)
    to_index = np.asarray(np.linalg.inv(to_world), dtype=np.float64)
    tracers.load_grid(values, to_index, (N, N, N))
    assert tracers.velocity is not None and tracers.mask is not None
    velocity = tracers.velocity.numpy()  # type: ignore[attr-defined]
    mask = tracers.mask.numpy() > 0.5  # type: ignore[attr-defined]
    where = _grid() @ to_index[:3, :3].T + to_index[:3, 3]
    small = (np.abs(where) < 0.499).all(axis=-1)
    assert small.any() and mask[small].all()
    np.testing.assert_allclose(velocity[small][:, 1], 1e-30)
    large = mask & (where[..., 0] > 1.0)
    assert (where[large][:, 0] < 3.0).any()
    np.testing.assert_allclose(
        velocity[large], [[1.0, -2.0, 3.0]] * int(large.sum()), rtol=1e-6
    )


def test_the_last_grid_point_has_its_own_value() -> None:
    velocity = np.zeros((N, N, N, 3), np.float32)
    velocity[-1, -1, -1] = [0.0, 0.0, 1000.0]
    tracers = _tracers(velocity)
    corner = tracers.seeds(np.array([[1.0, 1.0, 1.0]], np.float32))
    np.testing.assert_allclose(
        tracers.arrows(corner, 1.0).numpy() - corner.numpy(),
        [[0, 0, 1000.0]],
        rtol=1e-6,
    )


def test_a_grid_of_another_shape_is_rejected() -> None:
    tracers = ProcessFlowTracers(ORIGIN, SPACING)
    good = np.ones((2, 2, 2, 3), np.float32)
    for values in (good[..., 0], good[..., :2], good[:1]):
        with pytest.raises(ValueError, match="values must have shape"):
            tracers.load_grid(values, np.eye(4), (N, N, N))
    with pytest.raises(ValueError, match="dimensions"):
        tracers.load_grid(good, np.eye(4), (N, 1, N))


def test_colors_and_arrows_follow_the_speed() -> None:
    """The speed picks the lookup color; an arrow is the velocity times the scale."""
    velocity = np.zeros((N, N, N, 3), np.float32)
    velocity[..., 0] = 0.5 * (_grid()[..., 2] + 1.0)  # 0 at z = -1, 1 at z = 1.
    tracers = _tracers(velocity)
    points = tracers.seeds(
        np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], np.float32)
    )
    lookup = tracers.lookup("gray", 3)
    np.testing.assert_allclose(lookup.numpy()[:, 0], [0.0, 0.5, 1.0], atol=0.01)
    colors = tracers.colors(points, lookup, (0.0, 1.0)).numpy()
    np.testing.assert_allclose(colors[:, 0], [0.0, 0.5, 1.0], atol=0.01)
    # Speeds beyond the limits take the end colors.
    colors = tracers.colors(points, lookup, (0.4, 0.6)).numpy()
    np.testing.assert_allclose(colors[:, 0], [0.0, 0.5, 1.0], atol=0.01)
    ends = tracers.arrows(points, 0.2).numpy()
    np.testing.assert_allclose(
        ends - points.numpy(),
        np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]]),
        atol=1e-6,
    )


def test_a_trail_keeps_its_length_and_restarts_at_a_seed() -> None:
    """The trail holds the last positions; leaving the lumen starts a new one."""
    velocity = np.zeros((N, N, N, 3), np.float32)
    velocity[..., 0] = 0.5
    tracers = _tracers(velocity, radius=0.5)
    seeds = tracers.seeds(np.array([[-0.3, 0.0, 0.0]], np.float32))
    positions = wp.clone(seeds)
    trail = tracers.trail(positions, 4)
    lookup = tracers.lookup("gray")
    head = 0
    for step in range(1, 7):
        head = (head + 1) % 4
        tracers.advect(positions, seeds, 0.2, step, trail=trail, head=head)
        starts, ends, colors = (
            array.numpy()
            for array in tracers.trail_segments(trail, head, lookup, (0.0, 1.0))
        )
        assert len(starts) == 3
        np.testing.assert_allclose(starts[0], positions.numpy()[0], atol=1e-6)
        # Each step is 0.1 m; the trail grows to three segments and stays there.
        np.testing.assert_allclose(
            np.linalg.norm(starts - ends, axis=1).sum(), 0.1 * min(step, 3), atol=1e-5
        )
    np.testing.assert_allclose(positions.numpy()[0], [0.3, 0.0, 0.0], atol=1e-5)
    # Newest segment has the full color of speed 0.5; the oldest is darkest.
    np.testing.assert_allclose(colors[:, 0], [0.5, 1 / 3, 1 / 6], atol=0.01)
    # The second next step leaves the sphere: back to the seed, with an empty trail.
    for step in (7, 8):
        head = (head + 1) % 4
        tracers.advect(positions, seeds, 0.2, step, trail=trail, head=head)
    np.testing.assert_allclose(trail.numpy()[0], np.tile([-0.3, 0.0, 0.0], (4, 1)))


def test_respawn_returns_particles_to_the_seeds() -> None:
    """With respawn probability one every particle re-enters at a seed."""
    velocity = np.zeros((N, N, N, 3), np.float32)
    velocity[..., 0] = 0.5
    tracers = _tracers(velocity)
    seeds = tracers.seeds(np.array([[-0.5, 0.0, 0.0]], np.float32))
    positions = tracers.seeds(np.zeros((8, 3), np.float32))
    tracers.advect(positions, seeds, 0.1, respawn=1.0)
    np.testing.assert_allclose(positions.numpy(), np.tile([-0.5, 0.0, 0.0], (8, 1)))
