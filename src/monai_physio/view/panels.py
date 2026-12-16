"""Settings panels and the scalar bar of the Newton viewer window.

Each function draws with the Dear ImGui module the viewer passes to its UI
callbacks and changes a visualizer only through its setters, so the
visualizers stay independent of the window.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib import colormaps

from .visualize_usd import USD_COLOR, VisualizeUSD

#: Colormaps offered by the panels: perceptually uniform ones, two diverging
#: ones for signed values, and grey and jet for comparison with older figures.
COLORMAPS = (
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "turbo",
    "coolwarm",
    "RdBu_r",
    "gray",
    "jet",
)

#: Scalar bar: color steps, width and height [pixels], distance from the view's right edge.
_BAR_STEPS, _BAR_WIDTH, _BAR_HEIGHT, _BAR_MARGIN = 64, 18.0, 240.0, 90.0


def motion_panel(
    imgui: Any, layer: VisualizeUSD, title: str = "Motion settings"
) -> None:
    """Choose what colors the surfaces of a USD layer, and how motion is shown.

    Offers the layer's fields (its USD color first), and for a field the
    surface to color, the colormap and the range mode with its values. For a
    layer with moving surfaces it also offers the ghost of the reference
    frame, displacement arrows and the amplification of the motion.
    """
    if not imgui.collapsing_header(title):
        return
    imgui.push_id(title)
    try:
        _color_controls(imgui, layer)
        if layer.moves():
            _motion_controls(imgui, layer)
    finally:
        imgui.pop_id()


def _motion_controls(imgui: Any, layer: VisualizeUSD) -> None:
    imgui.separator()
    changed, frame = imgui.slider_int(
        "reference frame", layer.reference_frame, 0, layer.frame_count - 1
    )
    if changed:
        layer.set_reference_frame(frame)
    changed, visible = imgui.checkbox("reference ghost", layer.ghost_visible)
    if changed:
        layer.set_ghost(visible)
    changed, visible = imgui.checkbox("displacement arrows", layer.arrows_visible)
    if changed:
        layer.set_displacement_arrows(visible, layer.arrow_count)
    if layer.arrows_visible:
        changed, count = imgui.slider_int("arrows", layer.arrow_count, 10, 5000)
        if changed:
            layer.set_displacement_arrows(True, count)
    changed, factor = imgui.slider_float("amplification", layer.amplification, 0.0, 5.0)
    if changed:
        layer.set_amplification(factor)


def _color_controls(imgui: Any, layer: VisualizeUSD) -> None:
    names = list(layer.fields)
    changed, picked = imgui.combo(
        "color by", names.index(layer.field), [layer.fields[name][0] for name in names]
    )
    if changed:
        layer.set_field(names[picked])
    if layer.field == USD_COLOR:
        return
    surfaces = layer.surfaces(layer.field)
    if len(surfaces) > 1:
        current = 0 if layer.surface is None else surfaces.index(layer.surface) + 1
        changed, picked = imgui.combo("surface", current, ["all surfaces", *surfaces])
        if changed:
            layer.set_field(layer.field, surfaces[picked - 1] if picked else None)
    maps = ["default", *COLORMAPS]
    if layer.colormap is not None and layer.colormap not in maps:
        maps.append(layer.colormap)
    current = 0 if layer.colormap is None else maps.index(layer.colormap)
    changed, picked = imgui.combo("colormap", current, maps)
    if changed:
        layer.set_colormap(maps[picked] if picked else None)
    modes = list(layer.RANGE_MODES)
    low, high = layer.display_limits()
    changed, picked = imgui.combo("range", modes.index(layer.range_mode), modes)
    if changed:
        # A manual range starts from the one shown.
        layer.set_range(modes[picked], low, high)
    if layer.range_mode == "percentile":
        changed, percentile = imgui.slider_float(
            "percentile", layer.range_percentile, 90.0, 100.0
        )
        if changed and percentile > 50.0:
            layer.set_range("percentile", percentile=percentile)
    elif layer.range_mode == "manual":
        low_changed, new_low = imgui.input_float("low", low)
        high_changed, new_high = imgui.input_float("high", high)
        if (low_changed or high_changed) and new_low < new_high:
            layer.set_range("manual", new_low, new_high)
    else:
        imgui.text(f"{low:.4g} to {high:.4g}")
    _probe_curve(imgui, layer, (low, high))


def _probe_curve(imgui: Any, layer: VisualizeUSD, limits: tuple[float, float]) -> None:
    """Plot the field at the probed point over all frames, marking the shown one."""
    values = layer.probe_values()
    if values is None:
        imgui.text("Ctrl+click a colored surface to plot its value over time")
        return
    imgui.text(f"{layer.probe[0]} point {layer.probe[1]}")  # type: ignore[index]
    imgui.plot_lines(
        "##probe",
        np.ascontiguousarray(values),
        overlay_text=f"{values[layer.index]:.4g}",
        scale_min=min(limits[0], float(values.min())),
        scale_max=max(limits[1], float(values.max())),
        graph_size=imgui.ImVec2(0.0, 90.0),
    )
    if len(values) > 1:
        lower, upper = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        x = lower.x + (upper.x - lower.x) * layer.index / (len(values) - 1)
        imgui.get_window_draw_list().add_line(
            imgui.ImVec2(x, lower.y),
            imgui.ImVec2(x, upper.y),
            imgui.color_convert_float4_to_u32(imgui.ImVec4(1.0, 0.0, 1.0, 1.0)),
        )
    if imgui.button("clear probe"):
        layer.clear_probe()


def scalar_bar(
    imgui: Any,
    label: str,
    colormap: str,
    limits: tuple[float, float],
    viewport: tuple[float, float, float, float],
) -> None:
    """Draw a vertical scalar bar at the right edge of the 3D view.

    Args:
        imgui: The Dear ImGui module of the viewer.
        label: Name of the shown value, drawn above the bar.
        colormap: Matplotlib colormap name.
        limits: Values at the bottom and the top of the bar.
        viewport: Left, top, width and height [pixels] of the 3D view in the
            window.
    """
    draw = imgui.get_foreground_draw_list()
    x, y, width, height = viewport
    left = x + width - _BAR_MARGIN
    top = y + (height - _BAR_HEIGHT) / 2.0
    step = _BAR_HEIGHT / _BAR_STEPS
    ramp = colormaps[colormap](np.linspace(1.0, 0.0, _BAR_STEPS))
    for index, color in enumerate(ramp):
        draw.add_rect_filled(
            imgui.ImVec2(left, top + index * step),
            imgui.ImVec2(left + _BAR_WIDTH, top + (index + 1) * step),
            imgui.color_convert_float4_to_u32(
                imgui.ImVec4(float(color[0]), float(color[1]), float(color[2]), 1.0)
            ),
        )
    white = imgui.color_convert_float4_to_u32(imgui.ImVec4(1.0, 1.0, 1.0, 1.0))
    line = imgui.get_text_line_height()
    # A long label ends at the edge of the view instead of running past it.
    label_left = min(left, x + width - 8.0 - imgui.calc_text_size(label).x)
    draw.add_text(imgui.ImVec2(label_left, top - 1.5 * line), white, label)
    low, high = limits
    for fraction, value in ((0.0, high), (0.5, (low + high) / 2.0), (1.0, low)):
        draw.add_text(
            imgui.ImVec2(
                left + _BAR_WIDTH + 6.0, top + fraction * _BAR_HEIGHT - line / 2.0
            ),
            white,
            f"{value:.4g}",
        )
