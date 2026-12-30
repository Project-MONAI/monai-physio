"""GPU streamlines and particle advection through a sampled velocity field.

:class:`ProcessFlowTracers` holds one velocity frame resampled onto a regular
grid, with a mask of the lumen, and traces it with Warp kernels: streamlines
from seed points, arrows, and persistent particles that move a step each call
and re-enter at the seeds when they leave the lumen, optionally with a trail
of their past positions. The grid is given, or filled on the GPU from the
vertex velocity of linear tetrahedra or from a grid that lies in any direction.
Positions and colors stay Warp arrays,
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
    gx = wp.clamp(g[0], 0.0, float(velocity.shape[0] - 1))
    gy = wp.clamp(g[1], 0.0, float(velocity.shape[1] - 1))
    gz = wp.clamp(g[2], 0.0, float(velocity.shape[2] - 1))
    i = wp.min(int(wp.floor(gx)), velocity.shape[0] - 2)
    j = wp.min(int(wp.floor(gy)), velocity.shape[1] - 2)
    k = wp.min(int(wp.floor(gz)), velocity.shape[2] - 2)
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


@wp.func
def _speed_color(
    speed: wp.float32,
    low: wp.float32,
    high: wp.float32,
    lookup: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> wp.vec3:
    """Color of a speed in a lookup table that spans ``low`` to ``high``."""
    fraction = wp.clamp((speed - low) / (high - low), 0.0, 1.0)
    return lookup[int(fraction * float(lookup.shape[0] - 1) + 0.5)]  # type: ignore[no-any-return]


@wp.kernel
def _rasterize_kernel(
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    values: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    tetrahedra: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    mask: wp.array3d(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    """Write the linear interpolant of one tetrahedron at the grid points in it.

    A grid point on a shared face is written by each tetrahedron that holds
    it, with values that agree to rounding.
    """
    tet = wp.tid()
    a = points[tetrahedra[tet, 0]]
    b = points[tetrahedra[tet, 1]]
    c = points[tetrahedra[tet, 2]]
    d = points[tetrahedra[tet, 3]]
    edges = wp.matrix_from_cols(b - a, c - a, d - a)
    if wp.abs(wp.determinant(edges)) < 1.0e-30:
        return
    to_weights = wp.inverse(edges)
    lower = _grid_coordinate(
        wp.min(wp.min(a, b), wp.min(c, d)), origin, inverse_spacing
    )
    upper = _grid_coordinate(
        wp.max(wp.max(a, b), wp.max(c, d)), origin, inverse_spacing
    )
    i0 = wp.max(int(wp.ceil(lower[0])), 0)
    j0 = wp.max(int(wp.ceil(lower[1])), 0)
    k0 = wp.max(int(wp.ceil(lower[2])), 0)
    i1 = wp.min(int(wp.floor(upper[0])), velocity.shape[0] - 1)
    j1 = wp.min(int(wp.floor(upper[1])), velocity.shape[1] - 1)
    k1 = wp.min(int(wp.floor(upper[2])), velocity.shape[2] - 1)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            for k in range(k0, k1 + 1):
                p = origin + wp.vec3(float(i), float(j), float(k)) / inverse_spacing
                w = to_weights * (p - a)
                w0 = 1.0 - w[0] - w[1] - w[2]
                if wp.min(wp.min(w0, w[0]), wp.min(w[1], w[2])) >= -1.0e-4:
                    velocity[i, j, k] = (
                        w0 * values[tetrahedra[tet, 0]]
                        + w[0] * values[tetrahedra[tet, 1]]
                        + w[1] * values[tetrahedra[tet, 2]]
                        + w[2] * values[tetrahedra[tet, 3]]
                    )
                    mask[i, j, k] = 1.0


@wp.func
def _index_at(point: wp.vec3, to_index: wp.mat44) -> wp.vec3:
    return wp.transform_point(to_index, point)  # type: ignore[return-value]


@wp.func
def _has_value(value: wp.vec3) -> bool:
    """Whether a point of a grid belongs to the field, which a zero one does not."""
    return value[0] != 0.0 or value[1] != 0.0 or value[2] != 0.0  # type: ignore[no-any-return]


@wp.kernel
def _resample_kernel(
    values: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    to_index: wp.mat44,
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    mask: wp.array3d(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    """Write the trilinear interpolant of another grid at one grid point.

    The point is in the lumen if the nearest point of the other grid has a value
    other than zero. Points that have none are left out of the interpolation, so
    that the values do not fall off at the edge of the field.
    """
    i, j, k = wp.tid()  # type: ignore[misc]
    p = origin + wp.vec3(float(i), float(j), float(k)) / inverse_spacing
    g = _index_at(p, to_index)
    near_i = int(wp.floor(g[0] + 0.5))
    near_j = int(wp.floor(g[1] + 0.5))
    near_k = int(wp.floor(g[2] + 0.5))
    if near_i < 0 or near_j < 0 or near_k < 0:
        return
    if (
        near_i >= values.shape[0]
        or near_j >= values.shape[1]
        or near_k >= values.shape[2]
    ):
        return
    if not _has_value(values[near_i, near_j, near_k]):
        return
    gx = wp.clamp(g[0], 0.0, float(values.shape[0] - 1))
    gy = wp.clamp(g[1], 0.0, float(values.shape[1] - 1))
    gz = wp.clamp(g[2], 0.0, float(values.shape[2] - 1))
    low_i = wp.min(int(wp.floor(gx)), values.shape[0] - 2)
    low_j = wp.min(int(wp.floor(gy)), values.shape[1] - 2)
    low_k = wp.min(int(wp.floor(gz)), values.shape[2] - 2)
    total = wp.vec3(0.0, 0.0, 0.0)
    weights = wp.float32(0.0)
    for corner in range(8):
        di = corner % 2
        dj = (corner // 2) % 2
        dk = corner // 4
        value = values[low_i + di, low_j + dj, low_k + dk]
        if _has_value(value):
            weight = (
                (1.0 - wp.abs(gx - float(low_i + di)))
                * (1.0 - wp.abs(gy - float(low_j + dj)))
                * (1.0 - wp.abs(gz - float(low_k + dk)))
            )
            total += weight * value
            weights += weight
    velocity[i, j, k] = total / weights
    mask[i, j, k] = 1.0


@wp.func
def _moved(
    p: wp.vec3,
    dt: wp.float32,
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
) -> wp.vec3:
    """One midpoint step from ``p``."""
    half = p + 0.5 * dt * _velocity_at(p, origin, inverse_spacing, velocity)
    return p + dt * _velocity_at(half, origin, inverse_spacing, velocity)  # type: ignore[no-any-return]


@wp.kernel
def _advect_kernel(
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    mask: wp.array3d(dtype=wp.float32),  # type: ignore[valid-type]
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    seeds: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    dt: wp.float32,
    rng_seed: wp.int32,
    respawn: wp.float32,
    positions: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    index = wp.tid()
    moved = _moved(positions[index], dt, origin, inverse_spacing, velocity)
    state = wp.rand_init(rng_seed, index)  # type: ignore[arg-type]
    if _in_lumen(moved, origin, inverse_spacing, mask) and wp.randf(state) >= respawn:
        positions[index] = moved
    else:
        positions[index] = seeds[wp.randi(state, 0, seeds.shape[0])]


@wp.kernel
def _advect_trail_kernel(
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    mask: wp.array3d(dtype=wp.float32),  # type: ignore[valid-type]
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    seeds: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    dt: wp.float32,
    rng_seed: wp.int32,
    respawn: wp.float32,
    head: wp.int32,
    positions: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    trail: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    """As ``_advect_kernel``, recording the new position at ``head`` of the trail.

    A particle that re-enters at a seed starts a new trail there.
    """
    index = wp.tid()
    moved = _moved(positions[index], dt, origin, inverse_spacing, velocity)
    state = wp.rand_init(rng_seed, index)  # type: ignore[arg-type]
    if _in_lumen(moved, origin, inverse_spacing, mask) and wp.randf(state) >= respawn:
        positions[index] = moved
        trail[index, head] = moved
    else:
        seed = seeds[wp.randi(state, 0, seeds.shape[0])]
        positions[index] = seed
        for slot in range(trail.shape[1]):
            trail[index, slot] = seed


@wp.kernel
def _trail_kernel(
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    trail: wp.array2d(dtype=wp.vec3),  # type: ignore[valid-type]
    head: wp.int32,
    low: wp.float32,
    high: wp.float32,
    lookup: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    starts: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    ends: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    colors: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    """Segment ``age`` of a trail joins the positions ``age`` and ``age + 1`` steps ago."""
    particle, age = wp.tid()  # type: ignore[misc]
    length = trail.shape[1]
    newer = trail[particle, (head - age + length) % length]
    segment = particle * (length - 1) + age
    starts[segment] = newer
    ends[segment] = trail[particle, (head - age - 1 + length) % length]
    speed = wp.length(_velocity_at(newer, origin, inverse_spacing, velocity))
    fade = 1.0 - float(age) / float(length - 1)
    colors[segment] = fade * _speed_color(speed, low, high, lookup)  # type: ignore[arg-type]


@wp.kernel
def _color_kernel(
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    low: wp.float32,
    high: wp.float32,
    lookup: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    colors: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    index = wp.tid()
    speed = wp.length(_velocity_at(points[index], origin, inverse_spacing, velocity))
    colors[index] = _speed_color(speed, low, high, lookup)  # type: ignore[arg-type]


@wp.kernel
def _arrow_kernel(
    velocity: wp.array3d(dtype=wp.vec3),  # type: ignore[valid-type]
    origin: wp.vec3,
    inverse_spacing: wp.float32,
    starts: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    scale: wp.float32,
    ends: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    index = wp.tid()
    start = starts[index]
    ends[index] = start + scale * _velocity_at(start, origin, inverse_spacing, velocity)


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

    def load_tetrahedra(
        self,
        points: NDArray[np.float32],
        tetrahedra: wp.array,
        velocity: NDArray[np.float32],
        dimensions: tuple[int, int, int],
    ) -> None:
        """Sample the vertex velocity of linear tetrahedra onto the grid.

        Each grid point inside a tetrahedron gets the linear interpolant of
        its four vertex velocities and belongs to the lumen; every other grid
        point has zero velocity and is outside.

        Args:
            points: Vertex positions [m] of shape (n, 3).
            tetrahedra: Vertex indices of shape (m, 4), a Warp ``int32`` array
                (uploaded once for a mesh whose points move).
            velocity: Velocity [m/s] at the vertices, shape (n, 3).
            dimensions: Number of grid points along x, y and z, each >= 2.
        """
        if points.shape != velocity.shape or points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points and velocity must both have shape (n, 3)")
        if len(dimensions) != 3 or min(dimensions) < 2:
            raise ValueError("dimensions must be three counts, each >= 2")
        self.velocity = wp.zeros(dimensions, dtype=wp.vec3, device=self.device)  # type: ignore[assignment]
        self.mask = wp.zeros(dimensions, dtype=wp.float32, device=self.device)  # type: ignore[assignment]
        wp.launch(
            _rasterize_kernel,
            dim=tetrahedra.shape[0],
            inputs=[
                self.seeds(points),
                self.seeds(velocity),
                tetrahedra,
                self.origin,
                1.0 / self.spacing,
                self.velocity,
                self.mask,
            ],
            device=self.device,
        )

    def load_grid(
        self,
        values: NDArray[np.float32],
        to_index: NDArray[np.float64],
        dimensions: tuple[int, int, int],
    ) -> None:
        """Sample the velocity on another grid onto the grid.

        The lumen is where the nearest point of the other grid, at most half of its
        spacing away along each of its axes, has a velocity other than zero. Grid
        points there get the trilinear interpolant of the values other than zero,
        and that at the nearest face beyond the outermost points; all others have
        zero velocity.

        Args:
            values: Velocity [m/s] at the points of the other grid, along the axes
                of this one, shape (ni, nj, nk, 3), each n >= 2.
            to_index: The 4 x 4 matrix from a position ``(x, y, z, 1)`` [m] to the
                index ``(i, j, k, 1)`` in the other grid.
            dimensions: Number of grid points along x, y and z, each >= 2.
        """
        if values.ndim != 4 or values.shape[3] != 3 or min(values.shape) < 2:
            raise ValueError("values must have shape (ni, nj, nk, 3), each n >= 2")
        if len(dimensions) != 3 or min(dimensions) < 2:
            raise ValueError("dimensions must be three counts, each >= 2")
        self.velocity = wp.zeros(dimensions, dtype=wp.vec3, device=self.device)  # type: ignore[assignment]
        self.mask = wp.zeros(dimensions, dtype=wp.float32, device=self.device)  # type: ignore[assignment]
        wp.launch(
            _resample_kernel,
            dim=dimensions,
            inputs=[
                wp.array(
                    np.ascontiguousarray(values, dtype=np.float32),
                    dtype=wp.vec3,
                    device=self.device,
                ),
                wp.mat44(to_index.astype(np.float32)),
                self.origin,
                1.0 / self.spacing,
                self.velocity,
                self.mask,
            ],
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
        *,
        respawn: float = 0.0,
        trail: Optional[wp.array] = None,
        head: int = 0,
    ) -> None:
        """Move particles one midpoint step through the current field.

        A particle that would leave the lumen re-enters at a random seed.

        Args:
            positions: Particle positions [m], updated in place.
            seeds: Re-entry positions from :meth:`seeds`.
            dt: Time step [s].
            rng_seed: Changing it between calls varies the re-entry choice.
            respawn: Probability that a particle re-enters at a seed in this
                step although it is still in the lumen, which keeps particles
                from collecting where the flow is slow.
            trail: Past positions [m] of shape (particles, length) from
                :meth:`trail`, updated in place: the new position is written
                to column ``head``.
            head: Column of ``trail`` to write; advance it by one, modulo the
                trail length, between calls.
        """
        self._require_field()
        field = [self.velocity, self.mask, self.origin, 1.0 / self.spacing]
        step = [seeds, float(dt), int(rng_seed), float(respawn)]
        if trail is None:
            wp.launch(
                _advect_kernel,
                dim=positions.shape[0],
                inputs=[*field, *step, positions],
                device=positions.device,
            )
        else:
            wp.launch(
                _advect_trail_kernel,
                dim=positions.shape[0],
                inputs=[*field, *step, int(head), positions, trail],
                device=positions.device,
            )

    def trail(self, positions: wp.array, length: int) -> wp.array:
        """Return a trail of ``length`` past positions that starts at each particle."""
        if length < 2:
            raise ValueError("a trail holds at least two positions")
        repeated = np.repeat(positions.numpy()[:, None, :], length, axis=1)
        return wp.array(  # type: ignore[no-any-return]
            repeated, dtype=wp.vec3, ndim=2, device=positions.device
        )

    def trail_segments(
        self,
        trail: wp.array,
        head: int,
        lookup: wp.array,
        limits: tuple[float, float],
    ) -> tuple[wp.array, wp.array, wp.array]:
        """Line segments of the trails, newest first, colored by speed.

        Args:
            trail: Past positions from :meth:`trail` and :meth:`advect`.
            head: The column :meth:`advect` wrote last.
            lookup: Colors from :meth:`lookup`.
            limits: Speeds [m/s] at the ends of the lookup table.

        Returns:
            Segment starts, ends and colors, ``length - 1`` per particle. The
            color is that of the speed at the newer end, fading to black
            toward the oldest segment.
        """
        self._require_field()
        count, length = trail.shape
        size = count * (length - 1)
        starts = wp.empty(size, dtype=wp.vec3, device=trail.device)
        ends = wp.empty(size, dtype=wp.vec3, device=trail.device)
        colors = wp.empty(size, dtype=wp.vec3, device=trail.device)
        wp.launch(
            _trail_kernel,
            dim=(count, length - 1),
            inputs=[
                self.velocity,
                self.origin,
                1.0 / self.spacing,
                trail,
                int(head),
                float(limits[0]),
                float(limits[1]),
                lookup,
                starts,
                ends,
                colors,
            ],
            device=trail.device,
        )
        return starts, ends, colors

    def lookup(self, colormap: str, size: int = 256) -> wp.array:
        """Upload ``size`` colors of a matplotlib colormap, lowest value first."""
        from matplotlib import colormaps

        colors = colormaps[colormap](np.linspace(0.0, 1.0, size))[:, :3]
        return self.seeds(colors.astype(np.float32))

    def colors(
        self, points: wp.array, lookup: wp.array, limits: tuple[float, float]
    ) -> wp.array:
        """Colors of the speed at points.

        Args:
            points: Positions [m].
            lookup: Colors from :meth:`lookup`.
            limits: Speeds [m/s] at the ends of the lookup table.

        Returns:
            One color per point.
        """
        self._require_field()
        colors = wp.empty(points.shape[0], dtype=wp.vec3, device=points.device)
        wp.launch(
            _color_kernel,
            dim=points.shape[0],
            inputs=[
                self.velocity,
                self.origin,
                1.0 / self.spacing,
                points,
                float(limits[0]),
                float(limits[1]),
                lookup,
                colors,
            ],
            device=points.device,
        )
        return colors

    def arrows(self, starts: wp.array, scale_s: float) -> wp.array:
        """Tips of arrows along the velocity at their starts.

        Args:
            starts: Arrow starts [m] from :meth:`seeds`.
            scale_s: Arrow length [m] per unit of speed [m/s].

        Returns:
            The arrow tips [m].
        """
        self._require_field()
        ends = wp.empty(starts.shape[0], dtype=wp.vec3, device=starts.device)
        wp.launch(
            _arrow_kernel,
            dim=starts.shape[0],
            inputs=[
                self.velocity,
                self.origin,
                1.0 / self.spacing,
                starts,
                float(scale_s),
                ends,
            ],
            device=starts.device,
        )
        return ends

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
