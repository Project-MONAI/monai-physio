"""Renderer-independent viewer: one clock over several visualizers.

:class:`ViewerBase` combines :class:`VisualizeBase` layers on a shared clock
in seconds. Each layer shows its last frame at or before the clock time, so
layers with different frame rates, such as saved USD motion and a flow
simulation, stay in step. Subclasses connect the layers to a renderer.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..monai_physio_base import MONAIPhysioBase
from .visualize_base import Camera, DrawTarget, VisualizeBase


class ViewerBase(MONAIPhysioBase):
    """Play, scrub and loop visualizer layers on a shared clock."""

    def __init__(self, layers: Sequence[VisualizeBase], *, loop: bool = True) -> None:
        """Combine layers; the clock spans the earliest to the latest frame.

        Args:
            layers: Visualizers to draw, in order.
            loop: Wrap around at the end of the clock while playing.
        """
        super().__init__(class_name=self.__class__.__name__)
        if not layers:
            raise ValueError("At least one layer is required")
        self.layers = list(layers)
        self.start_s = min(float(layer.times[0]) for layer in self.layers)
        self.end_s = max(float(layer.times[-1]) for layer in self.layers)
        self.loop = bool(loop)
        self.playing = False
        self.time_s = self.start_s
        self.set_time(self.start_s)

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
        for layer in self.layers:
            frame = int(np.searchsorted(layer.times, self.time_s + 1e-9, "right")) - 1
            layer.set_time(max(frame, 0))

    def scrub(self, fraction: float) -> None:
        """Move the clock to a fraction (0 to 1) of its span."""
        self.set_time(self.start_s + float(fraction) * (self.end_s - self.start_s))

    def set_playing(self, playing: bool) -> None:
        """Start or pause playback."""
        self.playing = bool(playing)

    def set_loop(self, loop: bool) -> None:
        """Wrap around at the end of the clock while playing."""
        self.loop = bool(loop)

    def step(self, elapsed_s: float) -> None:
        """Advance the clock by ``elapsed_s`` seconds when playing.

        At the end the clock wraps to the start, or, with looping off, stops
        there and pauses.
        """
        if not self.playing:
            return
        span = self.end_s - self.start_s
        time_s = self.time_s + elapsed_s
        if time_s > self.end_s:
            if self.loop and span > 0:
                time_s = self.start_s + (time_s - self.start_s) % span
            else:
                time_s = self.end_s
                self.playing = False
        self.set_time(time_s)

    def draw(self, target: DrawTarget) -> None:
        """Draw every layer at the current clock time."""
        for layer in self.layers:
            layer.draw(target)
