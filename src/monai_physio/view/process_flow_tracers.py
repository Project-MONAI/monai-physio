"""GPU streamlines and particle advection through a sampled velocity field.

:class:`ProcessFlowTracers` holds one velocity frame resampled onto a regular
grid, with a mask of the lumen, and traces it with Warp kernels: streamlines
from seed points, and persistent particles that move a step each call and
re-enter at the seeds when they leave the lumen. Positions stay Warp arrays,
so a viewer draws them without a copy to the CPU. The kernels stay at module
scope, where Warp builds them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
import warp as wp
from numpy.typing import NDArray

from ..monai_physio_base import MONAIPhysioBase


@wp.func
def _grid_coordinate(
    point: wp.vec3, origin: wp.vec3, inverse_spacing: wp.float32
) -> wp.vec3:
    return (point - origin) * inverse_spacing  # type: ignore[no-any-return]


@wp.func
def _in_lumen(
    point: wp.vec3,
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    mask: wp.array3d(dtype=wp.float32),  # type: ignore[valid-type]
) -> bool:
    g = _grid_coordinate(point, origin, inverse_spacing)
    i = int(wp.floor(g[0] + 0.5))
    j = int(wp.floor(g[1] + 0.5))
    k = int(wp.floor(g[2] + 0.5))
    if i < 0 or j < 0 or k < 0:
        return False
    if i >= mask.shape[0] or j >= mask.shape[1] or k >= mask.shape[2]:
        return False
    return mask[i, j, k] > 0.5  # type: ignore[no-any-return]


@wp.func
def _velocity_at(
    point: wp.vec3,
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
) -> wp.vec3:
    """Trilinear velocity, with the grid clamped at its faces."""
    g = _grid_coordinate(point, origin, inverse_spacing)
    gx = wp.clamp(g[0], 0.0, float(velocity.shape[0] - 1) - 1.0e-4)
    gy = wp.clamp(g[1], 0.0, float(velocity.shape[1] - 1) - 1.0e-4)
    gz = wp.clamp(g[2], 0.0, float(velocity.shape[2] - 1) - 1.0e-4)
    i = int(wp.floor(gx))
    j = int(wp.floor(gy))
    k = int(wp.floor(gz))
    fx = gx - float(i)
    fy = gy - float(j)
    fz = gz - float(k)
    c00 = velocity[i, j, k] * (1.0 - fx) + velocity[i + 1, j, k] * fx
    c10 = velocity[i, j + 1, k] * (1.0 - fx) + velocity[i + 1, j + 1, k] * fx
    c01 = velocity[i, j, k + 1] * (1.0 - fx) + velocity[i + 1, j, k + 1] * fx
    c11 = velocity[i, j + 1, k + 1] * (1.0 - fx) + velocity[i + 1, j + 1, k + 1] * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz  # type: ignore[no-any-return]


@wp.kernel
def _advect_kernel(
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    mask: wp.array3d(dtype=wp.float32),  # type: ignore[valid-type]
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    seeds: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    dt: wp.float32,
    rng_seed: wp.int32,
    positions: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    index = wp.tid()
    p = positions[index]
    half = p + 0.5 * dt * _velocity_at(p, origin, inverse_spacing, velocity)
    moved = p + dt * _velocity_at(half, origin, inverse_spacing, velocity)
    if _in_lumen(moved, origin, inverse_spacing, mask):
        positions[index] = moved
    else:
        state = wp.rand_init(rng_seed, index)  # type: ignore[arg-type]
        positions[index] = seeds[wp.randi(state, 0, seeds.shape[0])]


@wp.kernel
def _streamline_kernel(
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    mask: wp.array3d(dtype=wp.float32),  # type: ignore[valid-type]
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    seeds: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    step: wp.float32,
    steps: wp.int32,
    starts: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    ends: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    seed = wp.tid()
    p = seeds[seed]
    alive = wp.int32(1)
    for s in range(steps):
        q = p
        if alive == 1:
            v = _velocity_at(p, origin, inverse_spacing, velocity)
            speed = wp.length(v)
            if speed < 1.0e-9:
                alive = wp.int32(0)
            else:
                direction = v / speed
                half = p + 0.5 * step * direction
                vh = _velocity_at(half, origin, inverse_spacing, velocity)
                speed_h = wp.length(vh)
                if speed_h < 1.0e-9:
                    alive = wp.int32(0)
                else:
                    q = p + step * vh / speed_h
                    if not _in_lumen(q, origin, inverse_spacing, mask):
                        q = p
                        alive = wp.int32(0)
        starts[seed * steps + s] = p  # type: ignore[operator]
        ends[seed * steps + s] = q  # type: ignore[operator]
        p = q


class ProcessFlowTracers(MONAIPhysioBase):
    """Trace a gridded velocity frame with streamlines and particles."""

    def __init__(
        self, origin: Sequence[float], spacing: float, *, device: Optional[str] = None
    ) -> None:
        """Describe the grid that fields are sampled on.

        Args:
            origin: Position [m] of grid point (0, 0, 0).
            spacing: Equal spacing [m] of grid points along every axis.
            device: Warp device; the default CUDA device when omitted.
        """
        super().__init__(class_name=self.__class__.__name__)
        if len(origin) != 3:
            raise ValueError("origin must have three components")
        if spacing <= 0:
            raise ValueError("spacing must be positive")
        wp.init()
        self.origin = wp.vec3(*(float(c) for c in origin))
        self.spacing = float(spacing)
        self.device = device
        self.velocity: Optional[wp.array3d] = None
        self.mask: Optional[wp.array3d] = None

    def load_field(
        self, velocity: NDArray[np.float32], mask: NDArray[np.float32]
    ) -> None:
        """Upload one velocity frame and the lumen mask.

        Args:
            velocity: Velocity [m/s] of shape (nx, ny, nz, 3).
            mask: One inside the lumen and zero outside, shape (nx, ny, nz).
        """
        if velocity.ndim != 4 or velocity.shape[3] != 3 or min(velocity.shape) < 2:
            raise ValueError("velocity must have shape (nx, ny, nz, 3), each n >= 2")
        if mask.shape != velocity.shape[:3]:
            raise ValueError("mask must match the velocity grid")
        self.velocity = wp.array(
            np.ascontiguousarray(velocity, dtype=np.float32),
            dtype=wp.vec3,
            device=self.device,
        )
        self.mask = wp.array(
            np.ascontiguousarray(mask, dtype=np.float32),
            dtype=wp.float32,
            device=self.device,
        )

    def _require_field(self) -> None:
        if self.velocity is None or self.mask is None:
            raise RuntimeError("load_field must be called first")

    def seeds(self, points: NDArray[np.float32]) -> wp.array:
        """Upload seed positions [m] of shape (n, 3) as a Warp array."""
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError("seed points must have shape (n, 3), n > 0")
        return wp.array(  # type: ignore[no-any-return]
            np.ascontiguousarray(points, dtype=np.float32),
            dtype=wp.vec3,
            device=self.device,
        )

    def advect(
        self,
        positions: wp.array,
        seeds: wp.array,
        dt: float,
        rng_seed: int = 0,
    ) -> None:
        """Move particles one midpoint step through the current field.

        A particle that would leave the lumen re-enters at a random seed.

        Args:
            positions: Particle positions [m], updated in place.
            seeds: Re-entry positions from :meth:`seeds`.
            dt: Time step [s].
            rng_seed: Changing it between calls varies the re-entry choice.
        """
        self._require_field()
        wp.launch(
            _advect_kernel,
            dim=positions.shape[0],
            inputs=[
                self.velocity,
                self.mask,
                self.origin,
                1.0 / self.spacing,
                seeds,
                float(dt),
                int(rng_seed),
                positions,
            ],
            device=positions.device,
        )

    def streamlines(
        self,
        seeds: wp.array,
        steps: int,
        step_m: float,
    ) -> tuple[wp.array, wp.array]:
        """Integrate one streamline per seed with fixed-length midpoint steps.

        A line stops where the velocity vanishes or it leaves the lumen; its
        remaining segments have zero length.

        Args:
            seeds: Start positions from :meth:`seeds`.
            steps: Segments per streamline.
            step_m: Segment length [m].

        Returns:
            Segment start and end positions, ``seeds.shape[0] * steps`` each,
            ordered seed by seed; they can be passed to a viewer's line
            drawing.
        """
        self._require_field()
        if steps < 1 or step_m <= 0:
            raise ValueError("steps and step_m must be positive")
        count = seeds.shape[0] * steps
        starts = wp.empty(count, dtype=wp.vec3, device=seeds.device)
        ends = wp.empty(count, dtype=wp.vec3, device=seeds.device)
        wp.launch(
            _streamline_kernel,
            dim=seeds.shape[0],
            inputs=[
                self.velocity,
                self.mask,
                self.origin,
                1.0 / self.spacing,
                seeds,
                float(step_m),
                int(steps),
                starts,
                ends,
            ],
            device=seeds.device,
        )
        return starts, ends
