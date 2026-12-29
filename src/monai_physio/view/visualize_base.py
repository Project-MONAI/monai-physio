"""Renderer-agnostic base of the time-sampled visualizers.

A :class:`VisualizeBase` knows what to show and when: a time axis with
play, scrub and loop control, and named fields with display limits. It does
not render. :meth:`VisualizeBase.draw` hands the current frame to a
:class:`DrawTarget`, which a viewer such as ``ViewerNewton`` implements, so
one viewer can combine several visualizers (flow, perfusion, motion, saved
USD) on a shared clock.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import count
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol

import numpy as np
from numpy.typing import NDArray

from ..monai_physio_base import MONAIPhysioBase

if TYPE_CHECKING:
    import warp as wp


def ray_triangles(
    origin: NDArray[np.float64],
    direction: NDArray[np.float64],
    corners: NDArray[np.float64],
    start: float,
    reach: float,
    front_only: bool = False,
) -> Optional[tuple[float, int, int]]:
    """Find the triangle that a ray hits first.

    Args:
        origin: Start of the ray [m].
        direction: Unit direction of the ray.
        corners: Corner positions [m], ``(triangles, 3, 3)``.
        start: Distance [m] along the ray from which hits count.
        reach: Distance [m] along the ray before which hits count.
        front_only: Whether only triangles that face the ray's origin count,
            as a renderer that culls back faces draws them.

    Returns:
        The distance [m] of the hit, the triangle, and which of its three
        corners is nearest the hit; ``None`` when nothing is hit.
    """
    # Moller-Trumbore intersection of the ray with every triangle.
    edge1 = corners[:, 1] - corners[:, 0]
    edge2 = corners[:, 2] - corners[:, 0]
    across = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, across)
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = origin - corners[:, 0]
        u = np.einsum("ij,ij->i", offset, across) / determinant
        around = np.cross(offset, edge1)
        v = np.einsum("j,ij->i", direction, around) / determinant
        distance = np.einsum("ij,ij->i", edge2, around) / determinant
    inside = (u >= 0) & (v >= 0) & (u + v <= 1) & (distance >= start)
    inside &= distance < reach
    if front_only:
        # A triangle faces the ray's origin when its corners turn
        # counter-clockwise seen from there.
        inside &= determinant > 0
    if not inside.any():
        return None
    triangle = int(np.argmin(np.where(inside, distance, np.inf)))
    hit = origin + distance[triangle] * direction
    nearest = np.linalg.norm(corners[triangle] - hit, axis=1).argmin()
    return float(distance[triangle]), triangle, int(nearest)


@dataclass(frozen=True)
class Camera:
    """A viewpoint in the viewer's world frame (Z up).

    ``yaw`` and ``pitch`` are degrees; the view direction is
    ``(cos(yaw) cos(pitch), sin(yaw) cos(pitch), sin(pitch))``. ``target`` is
    the point the mouse rotates and zooms about; the viewer picks one along the
    view direction when it is ``None``.
    """

    #: Vertical field of view of Newton's viewer camera, and the framing margin.
    _FIELD_OF_VIEW_DEGREES: ClassVar[float] = 45.0
    _ZOOM: ClassVar[float] = 0.85

    position: tuple[float, float, float]
    yaw: float
    pitch: float
    target: Optional[tuple[float, float, float]] = None

    @classmethod
    def framing(
        cls,
        lower: NDArray[np.float64],
        upper: NDArray[np.float64],
        azimuth: float = 0.0,
        elevation: float = 0.0,
    ) -> Camera:
        """Look at the box between two corners from the patient's anterior side.

        The view then turns ``azimuth`` degrees about the vertical and tilts
        ``elevation`` degrees above the horizontal, keeping the box in view.
        """
        center = (lower + upper) / 2.0
        yaw, pitch = np.radians(90.0 + azimuth), np.radians(-elevation)
        direction = np.array(
            [np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)]
        )
        radius = 0.5 * float(np.linalg.norm(upper - lower))
        distance = radius / np.sin(np.radians(cls._FIELD_OF_VIEW_DEGREES) / 2.0)
        position = center - distance / cls._ZOOM * direction
        return cls(
            (float(position[0]), float(position[1]), float(position[2])),
            float(np.degrees(yaw)),
            float(np.degrees(pitch)),
            (float(center[0]), float(center[1]), float(center[2])),
        )


@dataclass(frozen=True)
class TissueLook:
    """How a surface scatters light under it and reflects some at it.

    Colors are as displayed (sRGB), like the ``color`` of a mesh.
    """

    #: Share [0-1] of the light that scatters under the surface before it leaves.
    scattering: float
    #: Color of that light.
    scattering_color: tuple[float, float, float]
    #: How far [m] it travels, times ``depth_ratios`` for red, green and blue.
    depth_m: float
    depth_ratios: tuple[float, float, float]
    #: Strength and roughness [0-1] of the highlight.
    specular: float
    roughness: float


class DrawTarget(Protocol):
    """The drawing calls a visualizer may make; Newton's viewers provide them.

    Arrays are Warp arrays already on the GPU. Names are unique per
    visualizer and stable across frames, so a viewer can update in place;
    :class:`LayerTarget` keeps those of different visualizers apart.
    """

    def log_mesh(
        self,
        name: str,
        points: wp.array[wp.vec3],
        indices: wp.array[wp.int32],
        *,
        scalars: Optional[wp.array[wp.float32]] = None,
        colormap: Optional[str] = None,
        color: Optional[tuple[float, float, float]] = None,
        tissue: Optional[TissueLook] = None,
        opacity: Optional[float] = None,
        dynamic: bool = False,
        hidden: bool = False,
        backface_culling: bool = True,
        on_plane: bool = False,
    ) -> None:
        """Draw a triangle mesh in a fixed ``color``, or colored by ``scalars``.

        ``scalars`` are per-vertex values in [0, 1], mapped through the named
        matplotlib ``colormap``. ViewerRTX draws an opaque mesh in a fixed color
        as the ``tissue`` it is given; ViewerGL ignores it. A hidden object stays
        known to the viewer, so a later call without ``hidden`` shows it again.
        Without ``backface_culling`` the mesh shows from both sides. A mesh
        ``on_plane`` lies on the cutting plane of the viewer, which does not cut
        it.
        """

    def remove_mesh(self, name: str) -> None:
        """Hide a mesh for good and free what is kept to draw it.

        A mesh may be drawn under the name again later.
        """

    def log_points(
        self,
        name: str,
        points: wp.array[wp.vec3],
        radii: wp.array[wp.float32] | float | None = None,
        colors: wp.array[wp.vec3] | tuple[float, float, float] | None = None,
        hidden: bool = False,
    ) -> None: ...

    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3],
        ends: wp.array[wp.vec3],
        colors: wp.array[wp.vec3] | tuple[float, float, float] | None,
        width: float = 0.01,
        hidden: bool = False,
    ) -> None: ...

    def log_arrows(
        self,
        name: str,
        starts: wp.array[wp.vec3],
        ends: wp.array[wp.vec3],
        colors: wp.array[wp.vec3] | tuple[float, float, float] | None,
        width: float = 0.01,
        hidden: bool = False,
    ) -> None:
        """Draw arrows from ``starts`` to their tips at ``ends``.

        ``width`` is the shaft radius [m] where the renderer draws arrows in
        world space (ViewerRTX); ViewerGL sizes them in screen pixels.
        """

    def log_image(
        self,
        name: str,
        corners: NDArray[np.float32],
        pixels: wp.array3d[wp.uint8],
        hidden: bool = False,
    ) -> None:
        """Draw a rectangle that shows the grays of an image, without lighting.

        ``corners`` are the positions [m] of the outer corners of the pixels at
        the first row and first column, first row and last column, last row and
        first column, and last row and last column. ``pixels`` is rows x
        columns x 2: the gray, and 255 where there is an image, else 0. A
        renderer may keep what it sent of an array object, so a changed image
        needs a new one. The rectangle shows from both sides.
        """


class LayerTarget:
    """A draw target that puts the name of a layer before every drawn name.

    Two layers may use the same names, as two USD files with the same prim
    paths do, and a renderer draws one object per name.
    """

    def __init__(self, inner: DrawTarget, layer: VisualizeBase) -> None:
        """Pass the drawing of ``layer`` on to ``inner``."""
        self.inner = inner
        self._prefix = f"{layer.drawing_name}/"

    def _name(self, name: str) -> str:
        return self._prefix + name.lstrip("/")

    def log_mesh(self, name: str, *args: Any, **kwargs: Any) -> None:
        """Draw a mesh of the layer."""
        self.inner.log_mesh(self._name(name), *args, **kwargs)

    def remove_mesh(self, name: str) -> None:
        """Remove a mesh of the layer."""
        self.inner.remove_mesh(self._name(name))

    def log_points(self, name: str, *args: Any, **kwargs: Any) -> None:
        """Draw a point cloud of the layer."""
        self.inner.log_points(self._name(name), *args, **kwargs)

    def log_lines(self, name: str, *args: Any, **kwargs: Any) -> None:
        """Draw line segments of the layer."""
        self.inner.log_lines(self._name(name), *args, **kwargs)

    def log_arrows(self, name: str, *args: Any, **kwargs: Any) -> None:
        """Draw arrows of the layer."""
        self.inner.log_arrows(self._name(name), *args, **kwargs)

    def log_image(self, name: str, *args: Any, **kwargs: Any) -> None:
        """Draw an image of the layer."""
        self.inner.log_image(self._name(name), *args, **kwargs)


class VisualizeBase(MONAIPhysioBase):
    """Frame clock and named fields shared by every visualizer.

    Subclasses implement :meth:`field_limits` and :meth:`draw`. Each saved
    frame is shown for one frame interval from its own time.
    """

    #: Field name -> (display label, colormap name).
    FIELDS: ClassVar[dict[str, tuple[str, str]]] = {}
    #: Color of the marker of a probed point, and its radius as a fraction of
    #: the scene size.
    PROBE_COLOR: ClassVar[tuple[float, float, float]] = (1.0, 0.0, 1.0)
    PROBE_RADIUS: ClassVar[float] = 0.01
    #: Whether the last frame shows before the first one, as in a repeating cycle.
    cyclic: bool = False
    #: Numbers the visualizers of this process, for their drawing names.
    _numbers: ClassVar[Iterator[int]] = count()

    def __init__(self, times: NDArray[np.float64], *, loop: bool = True) -> None:
        """Set the time axis.

        Args:
            times: Strictly increasing frame times [s].
            loop: Wrap around after the last frame while playing.
        """
        super().__init__(class_name=self.__class__.__name__)
        times = np.asarray(times, dtype=np.float64)
        if times.ndim != 1 or len(times) == 0 or np.any(np.diff(times) <= 0):
            raise ValueError("times must be a non-empty, strictly increasing 1D array")
        self.times: NDArray[np.float64] = times
        self.loop = bool(loop)
        self.fields = dict(self.FIELDS)
        self.field = next(iter(self.fields), "")
        self.index = 0
        self.playing = False
        #: Name that sets what this visualizer draws apart from the drawing
        #: of the others. One that replaces another takes over its name, so
        #: that the renderer updates the objects it has.
        self.drawing_name = f"layer{next(self._numbers)}"
        #: Named viewpoints this visualizer offers.
        self.cameras: dict[str, Camera] = {}

    @property
    def frame_count(self) -> int:
        """Number of frames."""
        return len(self.times)

    def set_time(self, index: int) -> None:
        """Show a frame, clipped to the saved range."""
        self.index = int(np.clip(index, 0, self.frame_count - 1))

    def set_field(self, field: str) -> None:
        """Select the displayed field."""
        if field not in self.fields:
            raise ValueError(f"Unknown field: {field}")
        self.field = field

    def set_loop(self, loop: bool) -> None:
        """Wrap around after the last frame while playing."""
        self.loop = bool(loop)

    def advance(self, elapsed: float) -> None:
        """Show the frame at ``elapsed`` seconds of playback, when playing.

        Frames are taken as evenly spaced between the first and last time.
        With looping off, playback stops on the last frame.
        """
        if not self.playing:
            return
        count = self.frame_count
        spacing = (self.times[-1] - self.times[0]) / max(count - 1, 1)
        offset = (elapsed - self.times[0]) / spacing if spacing > 0 else 0.0
        frame = int(np.floor(offset))
        if self.loop:
            frame %= count
        elif frame >= count - 1:
            frame = count - 1
            self.playing = False
        self.set_time(frame)

    def field_limits(
        self, field: str, frames: NDArray[np.int64]
    ) -> tuple[float, float]:
        """Fixed display limits of a field over the given frames."""
        raise NotImplementedError

    def scalar_bar(self) -> Optional[tuple[str, str, tuple[float, float]]]:
        """The legend a viewer window draws for this visualizer.

        Returns:
            The label, the matplotlib colormap name and the values at the
            ends of the colormap, or ``None`` for no legend.
        """
        return None

    def draw(self, target: DrawTarget) -> None:
        """Send the current frame to a viewer."""
        raise NotImplementedError
