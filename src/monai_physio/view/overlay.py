"""Legend, caption and inflow chart composited onto a rendered frame.

Newton's viewers draw no text, so screenshots and movie frames of a visualizer
get their scalar bar, time caption and inflow curve here, with Pillow, after
the frame is rendered.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from matplotlib import colormaps
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont


class FrameOverlay:
    """Draws the legend, caption and inflow chart onto one rendered frame."""

    _WHITE = (255, 255, 255, 255)
    _CAPTION = (210, 223, 236, 255)
    _CURVE = (111, 211, 214, 255)
    _MARKER = (255, 206, 114, 255)
    _PANEL = (16, 28, 43, 200)
    #: Tick count of the scalar bar.
    _TICKS = 5

    def __init__(self, pixels: NDArray[np.uint8]) -> None:
        """Copy a rendered frame, to draw on."""
        self._image = Image.fromarray(pixels).convert("RGBA")
        self._draw = ImageDraw.Draw(self._image)
        self._font = ImageFont.load_default(size=max(12, self._image.height // 50))

    def compose(
        self,
        *,
        header: str,
        caption: str,
        title: str = "",
        colormap: Optional[str] = None,
        limits: tuple[float, float] = (0.0, 1.0),
        label_format: str = "%.2f",
        inflow: Optional[tuple[NDArray[np.float64], NDArray[np.float64], int]] = None,
    ) -> NDArray[np.uint8]:
        """Return the frame with a time header, caption, scalar bar and inflow chart.

        Args:
            header: Text at the upper left.
            caption: Text at the lower left.
            title: Scalar bar title.
            colormap: Matplotlib colormap name of the scalar bar; no bar is drawn
                without one.
            limits: Values at the bottom and top of the scalar bar.
            label_format: ``%`` format of the scalar bar's tick labels.
            inflow: Optional ``(times_s, flow_m3_s, index)`` of an inflow curve
                to chart, with a marker at sample ``index``.
        """
        draw, font = self._draw, self._font
        draw.multiline_text((12, 10), header, fill=self._WHITE, font=font)
        box = draw.multiline_textbbox((0, 0), caption, font=font)
        draw.multiline_text(
            (12, self._image.height - 10 - box[3]),
            caption,
            fill=self._CAPTION,
            font=font,
        )
        if colormap is not None:
            self._scalar_bar(title, colormap, limits, label_format)
        if inflow is not None:
            self._inflow_chart(*inflow)
        return np.asarray(self._image.convert("RGB"), dtype=np.uint8)

    def _scalar_bar(
        self,
        title: str,
        colormap: str,
        limits: tuple[float, float],
        label_format: str,
    ) -> None:
        """Draw a vertical color strip with tick labels and a title."""
        width, height = self._image.size
        left, top = int(0.84 * width), int(0.28 * height)
        bar_width, bar_height = int(0.03 * width), int(0.5 * height)
        ramp = colormaps[colormap](np.linspace(1.0, 0.0, bar_height))[:, :3]
        strip = np.repeat((ramp[:, None] * 255).astype(np.uint8), bar_width, axis=1)
        self._image.paste(Image.fromarray(strip), (left, top))
        for tick in range(self._TICKS):
            fraction = tick / (self._TICKS - 1)
            value = limits[0] + fraction * (limits[1] - limits[0])
            y = top + bar_height - fraction * bar_height
            self._draw.text(
                (left + bar_width + 6, y),
                label_format % value,
                fill=self._WHITE,
                font=self._font,
                anchor="lm",
            )
        title_width = self._draw.textlength(title, font=self._font)
        self._draw.text(
            (min(left, width - 8 - title_width), top - 24),
            title,
            fill=self._WHITE,
            font=self._font,
            anchor="ls",
        )

    def _inflow_chart(
        self, times: NDArray[np.float64], flow: NDArray[np.float64], index: int
    ) -> None:
        """Draw the inflow in mL/s against time with a marker at one sample."""
        draw, font = self._draw, self._font
        width, height = self._image.size
        left, top = int(0.02 * width), int(0.2 * height)
        right, bottom = int(0.36 * width), int(0.44 * height)
        plot = (left + 64, top + 24, right - 14, bottom - 34)
        if plot[0] >= plot[2] or plot[1] >= plot[3]:
            return  # The picture is too small for a chart.
        draw.rectangle((left, top, right, bottom), fill=self._PANEL)
        flow_ml = flow * 1e6
        x_low, x_high = float(times[0]), float(times[-1])
        y_low, y_high = min(0.0, float(flow_ml.min())), float(flow_ml.max())

        def to_pixel(t: float, q: float) -> tuple[float, float]:
            x = plot[0] + (t - x_low) / max(x_high - x_low, 1e-12) * (plot[2] - plot[0])
            y = plot[3] - (q - y_low) / max(y_high - y_low, 1e-12) * (plot[3] - plot[1])
            return x, y

        curve = [to_pixel(t, q) for t, q in zip(times, flow_ml)]
        draw.line(curve, fill=self._CURVE, width=2)
        x, y = to_pixel(float(times[index]), float(flow_ml[index]))
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=self._MARKER)
        draw.rectangle(plot, outline=self._CAPTION)
        white = self._WHITE
        draw.text(
            (plot[0], bottom - 6),
            f"Time (s)  {x_low:.2f} - {x_high:.2f}",
            fill=white,
            font=font,
            anchor="ls",
        )
        draw.text((left + 6, top + 4), "Inflow (mL/s)", fill=white, font=font)
        draw.text(
            (plot[0] - 4, plot[1]), f"{y_high:.0f}", fill=white, font=font, anchor="rm"
        )
        draw.text(
            (plot[0] - 4, plot[3]), f"{y_low:.0f}", fill=white, font=font, anchor="rm"
        )
