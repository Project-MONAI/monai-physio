"""Renderer-independent viewer: one clock over several visualizers.

:class:`ViewerBase` combines :class:`VisualizeBase` layers on a shared clock
in seconds. Each layer shows its last frame at or before the clock time, so
layers with different frame rates, such as saved USD motion and a flow
simulation, stay in step. A layer of one frame is shown at every time.
Subclasses connect the layers to a renderer.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..monai_physio_base import MONAIPhysioBase
from .visualize_base import Camera, DrawTarget, LayerTarget, VisualizeBase


class ViewerBase(MONAIPhysioBase):
    """Play, scrub and loop visualizer layers on a shared clock."""

    def __init__(self, layers: Sequence[VisualizeBase], *, loop: bool = True) -> None:
        """Combine layers; the clock spans the earliest to the latest frame.

        Args:
            layers: Visualizers to draw, in order.
            loop: Wrap around at the end of the clock while playing.
        """
        super().__init__(class_name=self.__class__.__name__)
        self.loop = bool(loop)
        self.playing = False
        #: Seconds of the clock per second of real time while playing.
        self.rate = 1.0
        self.time_s = float("-inf")
        self.end_s = float("-inf")
        #: Seconds a playing loop has shown its last frame; see :meth:`step`.
        self._held_s = 0.0
        self.set_layers(layers)

    def set_layers(self, layers: Sequence[VisualizeBase]) -> None:
        """Draw these layers from now on; the clock keeps its time if it can.

        The clock spans the earliest to the latest frame of the layers that
        have more than one, and its time is clipped to that span.
        """
        if not layers:
            raise ValueError("At least one layer is required")
        self.layers = list(layers)
        ended_s = self.end_s
        times = self.frame_times()
        self.start_s, self.end_s = float(times[0]), float(times[-1])
        #: Seconds the last frame is shown before a loop wraps to the first:
        #: the time between the last two frames.
        self.tail_s = float(times[-1] - times[-2]) if len(times) > 1 else 0.0
        # Not a seek: a loop that shows its last frame goes on doing so.
        held_s = self._held_s
        self.set_time(self.time_s)
        if self.end_s == ended_s:
            self._held_s = min(held_s, self.tail_s)

    def frame_times(self) -> NDArray[np.float64]:
        """Times [s] of the frames of all layers that have more than one.

        A layer of one frame, such as a 3D image, does not set the clock unless
        no layer has more.
        """
        moving = [layer for layer in self.layers if layer.frame_count > 1]
        return np.unique(
            np.concatenate([layer.times for layer in moving or self.layers])
        )

    @property
    def cameras(self) -> dict[str, Camera]:
        """Viewpoints of all layers; the first layer wins a repeated name."""
        cameras: dict[str, Camera] = {}
        for layer in self.layers:
            for name, camera in layer.cameras.items():
                cameras.setdefault(name, camera)
        return cameras

    def set_time(self, time_s: float) -> None:
        """Move the clock, clipped to the layers' span, and update the layers."""
        self.time_s = float(np.clip(time_s, self.start_s, self.end_s))
        self._held_s = 0.0
        for layer in self.layers:
            frame = int(np.searchsorted(layer.times, self.time_s + 1e-9, "right")) - 1
            if frame < 0:
                frame = layer.frame_count - 1 if layer.cyclic else 0
            layer.set_time(frame)

    def scrub(self, fraction: float) -> None:
        """Move the clock to a fraction (0 to 1) of its span."""
        self.set_time(self.start_s + float(fraction) * (self.end_s - self.start_s))

    def set_playing(self, playing: bool) -> None:
        """Start or pause playback."""
        self.playing = bool(playing)

    def set_loop(self, loop: bool) -> None:
        """Wrap around at the end of the clock while playing."""
        self.loop = bool(loop)

    def set_rate(self, rate: float) -> None:
        """Play ``rate`` times as fast as the saved motion (1 by default)."""
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.rate = float(rate)

    def step_frame(self, count: int) -> None:
        """Pause and move ``count`` frames from the shown one (negative: back).

        The frames are those of all layers together; the clock stays within
        its span.
        """
        times = self.frame_times()
        shown = int(np.searchsorted(times, self.time_s + 1e-9, "right")) - 1
        self.playing = False
        self.set_time(float(times[np.clip(shown + count, 0, len(times) - 1)]))

    def step(self, elapsed_s: float) -> None:
        """Advance the clock by ``rate * elapsed_s`` seconds when playing.

        At the end the clock shows the last frame for ``tail_s`` and wraps to
        the start, or, with looping off, stops there and pauses.
        """
        if not self.playing:
            return
        span = self.end_s - self.start_s
        time_s = self.time_s + self._held_s + self.rate * elapsed_s
        held_s = 0.0
        if time_s > self.end_s:
            if self.loop and span > 0:
                phase = (time_s - self.start_s) % (span + self.tail_s)
                held_s = max(phase - span, 0.0)
                time_s = self.start_s + min(phase, span)
            else:
                time_s = self.end_s
                self.playing = False
        self.set_time(time_s)
        self._held_s = held_s

    def draw(self, target: DrawTarget) -> None:
        """Draw every layer at the current clock time, under its own name."""
        for layer in self.layers:
            layer.draw(LayerTarget(target, layer))
