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
