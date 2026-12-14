"""Renderer-agnostic base of the time-sampled visualizers.

A :class:`VisualizeBase` knows what to show and when: a time axis with
play, scrub and loop control, and named fields with display limits. It does
not render. :meth:`VisualizeBase.draw` hands the current frame to a
:class:`DrawTarget`, which a viewer such as ``ViewerNewton`` implements, so
one viewer can combine several visualizers (flow, perfusion, motion, saved
USD) on a shared clock.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Optional, Protocol

import numpy as np
from numpy.typing import NDArray

from ..monai_physio_base import MONAIPhysioBase

if TYPE_CHECKING:
    import warp as wp


@dataclass(frozen=True)
class Camera:
    """A viewpoint in the viewer's world frame (Z up).

    ``yaw`` and ``pitch`` are degrees; the view direction is
    ``(cos(yaw) cos(pitch), sin(yaw) cos(pitch), sin(pitch))``.
    """

    position: tuple[float, float, float]
    yaw: float
    pitch: float


class DrawTarget(Protocol):
    """The drawing calls a visualizer may make; Newton's viewers provide them.

    Arrays are Warp arrays already on the GPU. Names are unique per
    visualizer and stable across frames, so a viewer can update in place.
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
        opacity: Optional[float] = None,
        dynamic: bool = False,
    ) -> None:
        """Draw a triangle mesh in a fixed ``color``, or colored by ``scalars``.

        ``scalars`` are per-vertex values in [0, 1], mapped through the named
        matplotlib ``colormap``.
        """

    def log_points(
        self,
        name: str,
        points: wp.array[wp.vec3],
        radii: wp.array[wp.float32] | float | None = None,
        colors: wp.array[wp.vec3] | tuple[float, float, float] | None = None,
    ) -> None: ...

    def log_lines(
        self,
        name: str,
        starts: wp.array[wp.vec3],
        ends: wp.array[wp.vec3],
        colors: wp.array[wp.vec3] | tuple[float, float, float] | None,
        width: float = 0.01,
    ) -> None: ...


class VisualizeBase(MONAIPhysioBase):
    """Frame clock and named fields shared by every visualizer.

    Subclasses implement :meth:`field_limits` and :meth:`draw`. Each saved
    frame is shown for one frame interval from its own time.
    """

    #: Field name -> (display label, colormap name).
    FIELDS: ClassVar[dict[str, tuple[str, str]]] = {}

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

    def draw(self, target: DrawTarget) -> None:
        """Send the current frame to a viewer."""
        raise NotImplementedError
