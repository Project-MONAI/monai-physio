"""Surfaces and points given as arrays, replaceable while they are shown.

:class:`VisualizeArrays` draws what a program holds in memory, with no file:
the result of a simulation step, or geometry another program sends to a
running viewer (the ``surface`` and ``points`` commands of
``ViewerNewton.command``). Positions are metres in the viewer's world frame,
Z up.

An item can carry a value per point, which colors it through a colormap
between two limits. :meth:`VisualizeArrays.pick` probes the point a ray hits,
and :meth:`VisualizeArrays.probe_values` gives the value there over all
frames.

Sending a name again replaces the data of that item. Its visibility, and an
opacity, colormap or limits changed through a setter (the viewer's panel uses
them), are kept, so that a simulation that sends every step does not undo
them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import warp as wp
from numpy.typing import ArrayLike, NDArray

from .visualize_base import (
    Camera,
    DrawTarget,
    VisualizeBase,
    ray_triangles,
)


@dataclass
class _Item:
    """One named surface or point cloud; ``points`` is frames x points x 3."""

    points: NDArray[np.float32]
    color: tuple[float, float, float]
    #: Point indices, triangles x 3, and the same on the GPU; ``None`` makes
    #: this a point cloud.
    triangles: Optional[NDArray[np.int32]] = None
    indices: Optional[wp.array] = None
    #: A value per point, frames x points, with its name, colormap and the
    #: values at the ends of the colormap.
    scalars: Optional[NDArray[np.float32]] = None
    label: str = ""
    colormap: str = "viridis"
    limits: tuple[float, float] = (0.0, 1.0)
    #: Point cloud without scalars: RGB per point, points x 3.
    colors: Optional[NDArray[np.float32]] = None
    opacity: Optional[float] = None
    radius: float = 0.0
    visible: bool = True
    #: The attributes changed through a setter, which outlast a replacement.
    kept: set[str] = field(default_factory=set)
    #: The frame last sent to the GPU, and its arrays.
    sent: tuple[int, Any, Any] = field(default=(-1, None, None), repr=False)

    def at(self, index: int) -> NDArray[np.float32]:
        """Points at a frame; those of the last frame after it."""
        return np.asarray(
            self.points[min(index, len(self.points) - 1)], dtype=np.float32
        )

    def frame(self, index: int) -> tuple[Any, Any]:
        """Points and colors on the GPU at a frame.

        The colors are values in [0, 1] for a surface with scalars, RGB per
        point for a point cloud with scalars or colors, else ``None``.
        """
        if self.sent[0] != index:
            values = None
            if self.scalars is not None:
                low, high = self.limits
                scalars = self.scalars[min(index, len(self.scalars) - 1)]
                unit = (scalars - low) / max(high - low, 1e-30)
                if self.indices is not None:
                    # Not clipped to [0, 1] here: a cutting plane interpolates
                    # the values first, and the viewer clips them when it colors.
                    values = wp.array(unit, dtype=wp.float32)
                else:
                    from matplotlib import colormaps

                    rgb = colormaps[self.colormap](np.clip(unit, 0.0, 1.0))[:, :3]
                    values = wp.array(rgb.astype(np.float32), dtype=wp.vec3)
            elif self.colors is not None:
                values = wp.array(self.colors, dtype=wp.vec3)
            self.sent = (index, wp.array(self.at(index), dtype=wp.vec3), values)
        return self.sent[1], self.sent[2]


def _frames(points: ArrayLike) -> NDArray[np.float32]:
    """Points as frames x points x 3; a single frame may omit the first axis."""
    array = np.asarray(points, dtype=np.float32)
    if array.ndim == 2:
        array = array[None]
    if array.ndim != 3 or array.shape[2] != 3 or 0 in array.shape:
        raise ValueError("points must be (points, 3) or (frames, points, 3)")
    return array


def _rgb(color: tuple[float, float, float]) -> tuple[float, float, float]:
    if len(color) != 3:
        raise ValueError("color must be (red, green, blue)")
    return (float(color[0]), float(color[1]), float(color[2]))


class VisualizeArrays(VisualizeBase):
    """Draw named surfaces and point clouds held in memory."""

    #: Color of an item that is given none.
    _DEFAULT_COLOR = (0.7, 0.7, 0.7)
    #: Name under which the probe marker is drawn.
    _PROBE_NAME = "sent data probe"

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
        #: The probed item and its point.
        self.probe: Optional[tuple[str, int]] = None
        self._probe_shown = False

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

    def _scalars(
        self,
        item: _Item,
        scalars: ArrayLike,
        label: Optional[str],
        colormap: str,
        limits: Optional[tuple[float, float]],
        name: str,
    ) -> None:
        """Give an item its value per point, checked."""
        from matplotlib import colormaps

        if colormap not in colormaps:
            raise ValueError(f"Unknown colormap: {colormap}")
        values = np.atleast_2d(np.asarray(scalars, dtype=np.float32))
        if (
            values.ndim != 2
            or len(values) == 0
            or values.shape[1] != item.points.shape[1]
        ):
            raise ValueError("scalars must be (points,) or (frames, points)")
        low, high = limits or (float(values.min()), float(values.max()))
        if not low <= high:
            raise ValueError("limits must be (low, high)")
        item.scalars, item.label = values, label or name
        item.colormap, item.limits = colormap, (float(low), float(high))

    def _add(self, name: str, item: _Item) -> None:
        before = self._items.get(name)
        if before is not None:
            if (before.indices is None) != (item.indices is None):
                kind = "surface" if item.indices is None else "point cloud"
                raise ValueError(f"{name} is already a {kind}")
            item.visible, item.kept = before.visible, before.kept
            for attribute in before.kept:
                setattr(item, attribute, getattr(before, attribute))
        if (
            self.probe is not None
            and self.probe[0] == name
            and (item.scalars is None or self.probe[1] >= item.points.shape[1])
        ):
            self.probe = None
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
        label: Optional[str] = None,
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
            label: What the scalars are, with their unit, for the color bar
                (for example ``"pressure (Pa)"``); ``name`` when omitted.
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
        item = _Item(
            frames,
            _rgb(color),
            indices,
            wp.array(indices.reshape(-1), dtype=wp.int32),
            opacity=opacity,
        )
        if scalars is not None:
            self._scalars(item, scalars, label, colormap, limits, name)
        self._add(name, item)

    def set_points(
        self,
        name: str,
        points: ArrayLike,
        radius: float,
        *,
        scalars: Optional[ArrayLike] = None,
        label: Optional[str] = None,
        colormap: str = "viridis",
        limits: Optional[tuple[float, float]] = None,
        colors: Optional[ArrayLike] = None,
        color: tuple[float, float, float] = _DEFAULT_COLOR,
    ) -> None:
        """Add a point cloud drawn as spheres, or replace the one of this name.

        Args:
            name: Name of the cloud, unique among surfaces and point clouds.
            points: Positions [m], ``(points, 3)``, or ``(frames, points, 3)``
                for points that move over the frame times.
            radius: Radius [m] of the spheres.
            scalars: A value per point that colors the points, ``(points,)``
                or ``(frames, points)``. Not together with ``colors``.
            label: What the scalars are, with their unit, for the color bar;
                ``name`` when omitted.
            colormap: Matplotlib colormap name of the scalars.
            limits: Values at the ends of the colormap; the lowest and highest
                scalar when omitted.
            colors: An RGB color in [0, 1] per point, ``(points, 3)``; every
                point has ``color`` without them and without ``scalars``.
            color: RGB color in [0, 1] of points without ``colors``.
        """
        frames = _frames(points)
        if radius <= 0:
            raise ValueError("radius must be positive")
        if scalars is not None and colors is not None:
            raise ValueError("give scalars or colors, not both")
        item = _Item(frames, _rgb(color), radius=float(radius))
        if scalars is not None:
            self._scalars(item, scalars, label, colormap, limits, name)
        elif colors is not None:
            item.colors = np.asarray(colors, dtype=np.float32)
            if item.colors.shape != frames.shape[1:]:
                raise ValueError("colors must be (points, 3)")
        self._add(name, item)

    def _named(self, name: str) -> _Item:
        item = self._items.get(name)
        if item is None:
            raise ValueError(f"Unknown surface or point cloud: {name}")
        return item

    def remove(self, name: str) -> None:
        """Stop drawing a surface or point cloud."""
        self._removed[name] = self._named(name)
        del self._items[name]
        if self.probe is not None and self.probe[0] == name:
            self.probe = None

    def names(self) -> list[str]:
        """Names of the surfaces and point clouds."""
        return list(self._items)

    def is_surface(self, name: str) -> bool:
        """Whether an item is a surface; a point cloud otherwise."""
        return self._named(name).indices is not None

    def is_visible(self, name: Optional[str] = None) -> bool:
        """Whether an item is drawn; without a name, whether any is."""
        if name is None:
            return any(item.visible for item in self._items.values())
        return self._named(name).visible

    def set_visible(self, visible: bool, name: Optional[str] = None) -> None:
        """Show or hide an item; without a name, every item."""
        for item in self._items.values() if name is None else [self._named(name)]:
            item.visible = visible

    def shown_opacity(self, name: str) -> float:
        """Opacity in [0, 1] of a surface."""
        opacity = self._named(name).opacity
        return 1.0 if opacity is None else opacity

    def set_opacity(self, opacity: float, name: str) -> None:
        """Set the opacity in [0, 1] of a surface."""
        item = self._named(name)
        item.opacity = float(np.clip(opacity, 0.0, 1.0))
        item.kept.add("opacity")

    def has_scalars(self, name: str) -> bool:
        """Whether an item is colored by a value per point."""
        return self._named(name).scalars is not None

    @staticmethod
    def _drawn(item: _Item) -> bool:
        """Whether an item is drawn: visible and not fully transparent."""
        return item.visible and (item.opacity is None or item.opacity > 0.0)

    def colored(self) -> list[str]:
        """Names of the drawn items that are colored by their scalars."""
        return [
            name
            for name, item in self._items.items()
            if self._drawn(item) and item.scalars is not None
        ]

    def label(self, name: str) -> str:
        """What the scalars of an item are."""
        return self._named(name).label

    def colormap_name(self, name: str) -> str:
        """Matplotlib colormap name of the scalars of an item."""
        return self._named(name).colormap

    def set_colormap(self, colormap: str, name: str) -> None:
        """Set the colormap of the scalars of an item."""
        from matplotlib import colormaps

        if colormap not in colormaps:
            raise ValueError(f"Unknown colormap: {colormap}")
        item = self._named(name)
        item.colormap, item.sent = colormap, (-1, None, None)
        item.kept.add("colormap")

    def display_limits(self, name: str) -> tuple[float, float]:
        """Values at the ends of the colormap of an item."""
        return self._named(name).limits

    def set_limits(self, low: float, high: float, name: str) -> None:
        """Set the values at the ends of the colormap of an item."""
        if not low < high:
            raise ValueError("limits must be (low, high) with low < high")
        item = self._named(name)
        item.limits, item.sent = (float(low), float(high)), (-1, None, None)
        item.kept.add("limits")

    def bounds(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Lower and upper corners [m] of everything, at its first frame."""
        if not self._items:
            raise ValueError("Nothing to bound")
        stacked = np.concatenate([item.points[0] for item in self._items.values()])
        return stacked.min(axis=0).astype(np.float64), stacked.max(axis=0).astype(
            np.float64
        )

    def pick(
        self,
        origin: NDArray[np.float64],
        direction: NDArray[np.float64],
        start: float = 0.0,
        reach: float = float(np.inf),
        kept: tuple[float, float] = (0.0, float(np.inf)),
    ) -> Optional[float]:
        """Probe the point of a drawn item that a ray hits first, as drawn now.

        Args:
            origin: Start of the ray [m], Z up.
            direction: Unit direction of the ray.
            start: Distance [m] along the ray before which hits are ignored.
            reach: Distance [m] along the ray after which hits are ignored.
            kept: Distances [m] along the ray between which a cutting plane
                keeps surfaces. Point clouds are not cut, so they are hit
                outside it too.

        Returns:
            The distance [m] of the hit, or ``None`` when nothing was hit. A
            hit sets ``probe`` to the item and, for a surface, the corner of
            the hit triangle nearest the hit, for a point cloud, the hit
            sphere; a miss leaves it unchanged.
        """
        best = float(reach)
        hit = None
        for name, item in self._items.items():
            if not self._drawn(item):
                continue
            points = item.at(self.index).astype(np.float64)
            if item.triangles is not None:
                found = ray_triangles(
                    origin,
                    direction,
                    points[item.triangles],
                    max(start, kept[0]),
                    min(best, kept[1]),
                )
                if found is not None:
                    best, triangle, nearest = found
                    hit = (name, int(item.triangles[triangle, nearest]))
                continue
            # Where the ray enters each sphere.
            offset = points - origin
            along = offset @ direction
            inside = item.radius**2 - (np.einsum("ij,ij->i", offset, offset) - along**2)
            distance = along - np.sqrt(np.maximum(inside, 0.0))
            reached = (inside >= 0) & (distance >= start) & (distance < best)
            if reached.any():
                point = int(np.argmin(np.where(reached, distance, np.inf)))
                best, hit = float(distance[point]), (name, point)
        if hit is None:
            return None
        self.probe = hit
        return best

    def clear_probe(self) -> None:
        """Remove the probe and its marker."""
        self.probe = None

    def probe_values(self) -> Optional[NDArray[np.float32]]:
        """The scalar of the probed item at the probe, for every frame.

        ``None`` without a probe, or when the probed item has no scalars.
        """
        if self.probe is None:
            return None
        item = self._items[self.probe[0]]
        if item.scalars is None:
            return None
        frames = np.minimum(np.arange(self.frame_count), len(item.scalars) - 1)
        return np.ascontiguousarray(item.scalars[frames, self.probe[1]])

    def draw(self, target: DrawTarget) -> None:
        """Send every surface and point cloud at the current frame."""
        for name, item in self._removed.items():
            if item.indices is None:
                point = wp.zeros(1, dtype=wp.vec3)
                target.log_points(name, point, 0.0, item.color, hidden=True)
            else:
                target.remove_mesh(name)
        self._removed.clear()
        for name, item in self._items.items():
            points, values = item.frame(self.index)
            if item.indices is None:
                target.log_points(
                    name,
                    points,
                    item.radius,
                    item.color if values is None else values,
                    hidden=not self._drawn(item),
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
                hidden=not self._drawn(item),
                backface_culling=False,
            )
        # The marker is hidden with the item it is on.
        marked = self.probe is not None and self._drawn(self._items[self.probe[0]])
        if marked:
            assert self.probe is not None
            item = self._items[self.probe[0]]
            lower, upper = self.bounds()
            radius = self.PROBE_RADIUS * float(np.linalg.norm(upper - lower))
            marker = item.at(self.index)[self.probe[1] : self.probe[1] + 1]
            target.log_points(
                self._PROBE_NAME,
                wp.array(marker, dtype=wp.vec3),
                max(radius, 1.5 * item.radius),
                self.PROBE_COLOR,
            )
        elif self._probe_shown:
            target.log_points(
                self._PROBE_NAME,
                wp.zeros(1, dtype=wp.vec3),
                0.0,
                self.PROBE_COLOR,
                hidden=True,
            )
        self._probe_shown = marked
