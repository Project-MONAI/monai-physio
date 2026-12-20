"""Surfaces and points given as arrays, replaceable while they are shown.

:class:`VisualizeArrays` draws what a program holds in memory, with no file:
the result of a simulation step, or geometry another program sends to a
running viewer (the ``surface`` and ``points`` commands of
``ViewerNewton.command``). Positions are metres in the viewer's world frame,
Z up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import warp as wp
from matplotlib import colormaps
from numpy.typing import ArrayLike, NDArray

from .visualize_base import Camera, DrawTarget, VisualizeBase

_DEFAULT_COLOR = (0.7, 0.7, 0.7)


@dataclass
class _Item:
    """One named surface or point cloud; ``points`` is frames x points x 3."""

    points: NDArray[np.float32]
    color: tuple[float, float, float]
    #: Triangle indices on the GPU; ``None`` makes this a point cloud.
    indices: Optional[wp.array] = None
    #: Surface: values in [0, 1], frames x points. Point cloud: RGB, points x 3.
    values: Optional[NDArray[np.float32]] = None
    colormap: str = ""
    opacity: Optional[float] = None
    radius: float = 0.0
    #: The frame last sent to the GPU, and its arrays.
    sent: tuple[int, Any, Any] = field(default=(-1, None, None), repr=False)

    def frame(self, index: int) -> tuple[Any, Any]:
        """Points and values on the GPU at a frame; the last frame after it."""
        index = min(index, len(self.points) - 1)
        if self.sent[0] != index:
            values = None
            if self.values is not None and self.indices is not None:
                values = wp.array(
                    self.values[min(index, len(self.values) - 1)], dtype=wp.float32
                )
            elif self.values is not None:
                values = wp.array(self.values, dtype=wp.vec3)
            self.sent = (index, wp.array(self.points[index], dtype=wp.vec3), values)
        return self.sent[1], self.sent[2]


def _frames(points: ArrayLike) -> NDArray[np.float32]:
    """Points as frames x points x 3; a single frame may omit the first axis."""
    array = np.asarray(points, dtype=np.float32)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3 or array.shape[2] != 3 or 0 in array.shape:
        raise ValueError("points must be (points, 3) or (frames, points, 3)")
    return array


class VisualizeArrays(VisualizeBase):
    """Draw named surfaces and point clouds held in memory."""

    def __init__(self, times: Optional[ArrayLike] = None, *, loop: bool = True) -> None:
        """Start empty.

        Args:
            times: Strictly increasing frame times [s]; one frame at time 0
                when omitted.
            loop: Wrap around after the last frame while playing.
        """
        super().__init__(
            np.asarray([0.0] if times is None else times, dtype=np.float64), loop=loop
        )
        self._items: dict[str, _Item] = {}
        self._removed: dict[str, _Item] = {}

    def set_times(self, times: ArrayLike) -> None:
        """Set the frame times [s] of the items that have several frames.

        An item with fewer frames than there are times shows its last frame
        after it; an item with one frame is still.
        """
        array = np.asarray(times, dtype=np.float64)
        if array.ndim != 1 or len(array) == 0 or np.any(np.diff(array) <= 0):
            raise ValueError("times must be a non-empty, strictly increasing 1D array")
        self.times = array
        self.set_time(self.index)

    def _add(self, name: str, item: _Item) -> None:
        before = self._items.get(name)
        if before is not None and (before.indices is None) != (item.indices is None):
            raise ValueError(
                f"{name} is already a {'surface' if item.indices is None else 'point cloud'}"
            )
        self._removed.pop(name, None)
        self._items[name] = item
        self.cameras.setdefault("front", Camera.framing(*self.bounds()))

    def set_surface(
        self,
        name: str,
        points: ArrayLike,
        triangles: ArrayLike,
        *,
        scalars: Optional[ArrayLike] = None,
        colormap: str = "viridis",
        limits: Optional[tuple[float, float]] = None,
        color: tuple[float, float, float] = _DEFAULT_COLOR,
        opacity: Optional[float] = None,
    ) -> None:
        """Add a triangle surface, or replace the one of this name.

        Args:
            name: Name of the surface, unique among surfaces and point clouds.
            points: Positions [m], ``(points, 3)``, or ``(frames, points, 3)``
                for a surface that moves over the frame times.
            triangles: Point indices, ``(triangles, 3)``.
            scalars: A value per point that colors the surface, ``(points,)``
                or ``(frames, points)``; the surface is drawn in ``color``
                without them.
            colormap: Matplotlib colormap name of the scalars.
            limits: Values at the ends of the colormap; the lowest and highest
                scalar when omitted.
            color: RGB color in [0, 1] of a surface without scalars.
            opacity: Opacity in [0, 1]; opaque when omitted.
        """
        frames = _frames(points)
        indices = np.asarray(triangles, dtype=np.int32)
        if indices.ndim != 2 or indices.shape[1] != 3 or len(indices) == 0:
            raise ValueError("triangles must be (triangles, 3)")
        if indices.min() < 0 or indices.max() >= frames.shape[1]:
            raise ValueError("triangles index points that do not exist")
        values = None
        if scalars is not None:
            if colormap not in colormaps:
                raise ValueError(f"Unknown colormap: {colormap}")
            values = np.atleast_2d(np.asarray(scalars, dtype=np.float32))
            if values.ndim != 2 or values.shape[1] != frames.shape[1]:
                raise ValueError("scalars must be (points,) or (frames, points)")
            low, high = limits or (float(values.min()), float(values.max()))
            if not low <= high:
                raise ValueError("limits must be (low, high)")
            values = np.clip((values - low) / max(high - low, 1e-30), 0.0, 1.0)
        self._add(
            name,
            _Item(
                frames,
                (float(color[0]), float(color[1]), float(color[2])),
                wp.array(indices.reshape(-1), dtype=wp.int32),
                values,
                colormap,
                opacity,
            ),
        )

    def set_points(
        self,
        name: str,
        points: ArrayLike,
        radius: float,
        *,
        colors: Optional[ArrayLike] = None,
        color: tuple[float, float, float] = _DEFAULT_COLOR,
    ) -> None:
        """Add a point cloud drawn as spheres, or replace the one of this name.

        Args:
            name: Name of the cloud, unique among surfaces and point clouds.
            points: Positions [m], ``(points, 3)``, or ``(frames, points, 3)``
                for points that move over the frame times.
            radius: Radius [m] of the spheres.
            colors: An RGB color in [0, 1] per point, ``(points, 3)``; every
                point has ``color`` without them.
            color: RGB color in [0, 1] of points without ``colors``.
        """
        frames = _frames(points)
        if radius <= 0:
            raise ValueError("radius must be positive")
        values = None
        if colors is not None:
            values = np.asarray(colors, dtype=np.float32)
            if values.shape != frames.shape[1:]:
                raise ValueError("colors must be (points, 3)")
        self._add(
            name,
            _Item(
                frames,
                (float(color[0]), float(color[1]), float(color[2])),
                values=values,
                radius=float(radius),
            ),
        )

    def remove(self, name: str) -> None:
        """Stop drawing a surface or point cloud."""
        if name not in self._items:
            raise ValueError(f"Unknown surface or point cloud: {name}")
        self._removed[name] = self._items.pop(name)

    def names(self) -> list[str]:
        """Names of the surfaces and point clouds."""
        return list(self._items)

    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Lower and upper corners [m] of everything, at its first frame."""
        if not self._items:
            raise ValueError("Nothing to bound")
        stacked = np.concatenate([item.points[0] for item in self._items.values()])
        return stacked.min(axis=0).astype(np.float64), stacked.max(axis=0).astype(
            np.float64
        )

    def draw(self, target: DrawTarget) -> None:
        """Send every surface and point cloud at the current frame."""
        removed, self._removed = self._removed, {}
        for hidden, items in ((True, removed), (False, self._items)):
            for name, item in items.items():
                points, values = item.frame(self.index)
                if item.indices is None:
                    target.log_points(
                        name,
                        points,
                        item.radius,
                        item.color if values is None else values,
                        hidden=hidden,
                    )
                    continue
                target.log_mesh(
                    name,
                    points,
                    item.indices,
                    scalars=values,
                    colormap=item.colormap if values is not None else None,
                    color=item.color,
                    opacity=item.opacity,
                    dynamic=True,
                    hidden=hidden,
                    backface_culling=False,
                )
