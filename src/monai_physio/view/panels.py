"""Panels and the scalar bar of the Newton viewer window.

Each function draws with the Dear ImGui module the viewer passes to its UI
callbacks and changes a visualizer only through its setters, so the
visualizers stay independent of the window. A panel is a collapsing header;
the scene and time panels start open, the others closed. Related controls of
a panel are grouped in boxes with a heading, and :func:`apply_style` gives
the window a flat, rounded look with one accent color.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from matplotlib import colormaps

from .process_cutting_plane import ProcessCuttingPlane
from .viewer_base import ViewerBase
from .visualize_arrays import VisualizeArrays
from .visualize_flow_usd import VisualizeFlowUSD
from .visualize_usd import VisualizeUSD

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

#: Scalar bar: color steps, width and height [pixels], distance from the view's
#: right edge, and the distance between two bars.
_BAR_STEPS, _BAR_WIDTH, _BAR_HEIGHT, _BAR_MARGIN = 64, 18.0, 240.0, 90.0
_BAR_PITCH = 130.0

#: Most rows of the scene tree shown without scrolling.
_TREE_ROWS = 8

#: Slowest and fastest playback rate offered, as multiples of the saved motion.
_RATES = (0.1, 10.0)

#: Title of the window and of its panel, and the first line of the about panel.
APP_NAME = "MONAI-Physio Viewer"

#: Credit and links of the about panel.
CREDIT = "Developed by NVIDIA"
LINKS = (
    ("Source code (GitHub)", "https://github.com/Project-MONAI/monai-physio"),
    ("Documentation", "https://project-monai.github.io/monai-physio/"),
    (
        "Report a bug (issues)",
        "https://github.com/Project-MONAI/monai-physio/issues",
    ),
    (
        "Request a feature (discussions)",
        "https://github.com/Project-MONAI/monai-physio/discussions",
    ),
)

#: Mouse and keyboard controls listed in the view panel.
CONTROLS = (
    "Left drag: rotate",
    "Shift+left drag or middle drag: pan",
    "Right drag or wheel: zoom",
    "Ctrl+left click: plot the value at a point",
    "Space: put the light at the camera",
    "H: hide or show the panels",
)


#: Accent color of the panels: the blue of the cutting plane's rectangle.
_ACCENT = (0.25, 0.6, 1.0)

#: Panel colors (red, green, blue, opacity) by Dear ImGui color name: dark
#: neutral surfaces, lighter the nearer to the user, and the accent on what
#: can be moved, ticked or pressed.
_COLORS = {
    "window_bg": (0.10, 0.11, 0.13, 0.96),
    "child_bg": (0.15, 0.16, 0.19, 1.0),
    "popup_bg": (0.15, 0.16, 0.19, 1.0),
    "border": (1.0, 1.0, 1.0, 0.10),
    "separator": (1.0, 1.0, 1.0, 0.10),
    "text": (0.93, 0.94, 0.96, 1.0),
    "text_disabled": (0.62, 0.65, 0.70, 1.0),
    "title_bg": (0.10, 0.11, 0.13, 1.0),
    "title_bg_active": (0.13, 0.14, 0.17, 1.0),
    "frame_bg": (0.22, 0.24, 0.28, 1.0),
    "frame_bg_hovered": (0.27, 0.29, 0.34, 1.0),
    "frame_bg_active": (0.31, 0.34, 0.40, 1.0),
    "header": (*_ACCENT, 0.30),
    "header_hovered": (*_ACCENT, 0.45),
    "header_active": (*_ACCENT, 0.60),
    "button": (*_ACCENT, 0.30),
    "button_hovered": (*_ACCENT, 0.50),
    "button_active": (*_ACCENT, 0.70),
    "slider_grab": (*_ACCENT, 0.90),
    "slider_grab_active": (*_ACCENT, 1.0),
    "check_mark": (*_ACCENT, 1.0),
    "plot_lines": (*_ACCENT, 1.0),
    "scrollbar_bg": (0.0, 0.0, 0.0, 0.0),
    "scrollbar_grab": (1.0, 1.0, 1.0, 0.20),
}

#: Corner radius [pixels] of the window, boxes, fields and slider grabs.
_ROUNDING = 6.0

#: Room kept at the right of a box for the labels of its controls, in font
#: sizes: the longest label, "length (mm per m/s)", fits.
_LABEL_ROOM = 10.0


def apply_style(imgui: Any) -> None:
    """Give the viewer's windows a flat, rounded look with one accent color.

    Sets the corner radii, the padding and spacing, the border widths and the
    colors of the current Dear ImGui style. Call once, after the window exists.
    """
    style = imgui.get_style()
    for name in ("window", "child", "frame", "grab", "popup", "scrollbar"):
        setattr(style, f"{name}_rounding", _ROUNDING)
    style.window_padding = imgui.ImVec2(12.0, 12.0)
    style.frame_padding = imgui.ImVec2(8.0, 5.0)
    style.item_spacing = imgui.ImVec2(8.0, 7.0)
    style.window_border_size = 0.0
    style.frame_border_size = 0.0
    style.child_border_size = 1.0
    for name, color in _COLORS.items():
        style.set_color_(getattr(imgui.Col_, name).value, imgui.ImVec4(*color))


@contextmanager
def _box(imgui: Any, title: str) -> Iterator[None]:
    """Draw what follows in a bordered box, as tall as its content, under a
    dimmed heading; its controls leave room at the right for their labels."""
    flags = imgui.ChildFlags_.borders.value | imgui.ChildFlags_.auto_resize_y.value
    imgui.begin_child(title, imgui.ImVec2(0.0, 0.0), flags)
    imgui.push_item_width(-_LABEL_ROOM * imgui.get_font_size())
    try:
        imgui.text_disabled(title)
        yield
    finally:
        imgui.pop_item_width()
        imgui.end_child()


def _header(imgui: Any, title: str, opened: bool) -> bool:
    """Draw a panel's header, open or closed when first shown."""
    imgui.set_next_item_open(opened, imgui.Cond_.once.value)
    return bool(imgui.collapsing_header(title))


#: A layer that the scene panel lists.
Listed = Union[VisualizeUSD, VisualizeFlowUSD, VisualizeArrays]

#: Row of the surfaces and point clouds that another program sent.
SENT_DATA = "Sent data"


def scene_panel(
    imgui: Any,
    layers: Sequence[Listed],
    selection: tuple[int, Optional[str]],
    title: str = "Scene",
) -> tuple[int, Optional[str]]:
    """List the objects of the layers as a tree and edit the selected one.

    The tree, in a box, lists each file and, under it, its surfaces and its
    flow fields; a flow field of a file that has no USD layer is listed
    beside the files. Surfaces and point clouds held in memory are listed
    under a "Sent data" row. A checkbox shows or hides each. One row is
    selected at a time, and its controls are below the box.

    For a surface, or for every surface of the selected file: the value that
    colors it (its USD color first) with the colormap and the range mode,
    and its opacity. Each surface keeps its own choices, so surfaces can show
    different values. A file with moving surfaces also offers the ghost of
    the reference frame, displacement arrows and the amplification of the
    motion, which apply to the whole file.

    For a flow field: nothing, streamlines, arrows or particles, and for the
    chosen one its seeding and parameters, the speed colormap and the speed
    at the upper end of the colormap.

    For a surface or point cloud held in memory: the opacity of a surface
    and, when it has a value per point, the colormap, the values at its ends
    and the value over time at the probed point.

    Args:
        imgui: The Dear ImGui module of the viewer.
        layers: The USD, flow and in-memory layers of the viewer.
        selection: Index of the selected layer, and the prim path of the
            selected surface or the name of the selected in-memory item;
            ``None`` for a whole file, a flow field or the "Sent data" row.
        title: Header of the panel.

    Returns:
        The selection, changed if a row of the tree was clicked.
    """
    if not _header(imgui, title, True):
        return selection
    imgui.push_id(title)
    try:
        rows = sum(
            1
            + (
                len(layer.surfaces())
                if isinstance(layer, VisualizeUSD)
                else len(layer.names())
                if isinstance(layer, VisualizeArrays)
                else 0
            )
            for layer in layers
        )
        height = (min(rows, _TREE_ROWS) + 0.5) * imgui.get_frame_height_with_spacing()
        imgui.begin_child(
            "tree", imgui.ImVec2(0.0, height), imgui.ChildFlags_.borders.value
        )
        try:
            selection = _scene_tree(imgui, layers, selection)
        finally:
            imgui.end_child()
        layer, surface = layers[selection[0]], selection[1]
        if isinstance(layer, VisualizeFlowUSD):
            _flow_controls(imgui, layer)
            return selection
        if isinstance(layer, VisualizeArrays):
            # The selected item may have been removed since the last frame.
            if surface is not None and surface not in layer.names():
                return (selection[0], None)
            with _box(imgui, "Appearance"):
                _sent_controls(imgui, layer, surface)
            return selection
        with _box(imgui, "Color"):
            _color_controls(imgui, layer, surface)
            changed, opacity = imgui.slider_float(
                "opacity", layer.shown_opacity(surface), 0.0, 1.0
            )
            if changed:
                layer.set_opacity(opacity, surface)
        if layer.moves():
            with _box(imgui, "Motion"):
                _motion_controls(imgui, layer)
    finally:
        imgui.pop_id()
    return selection


def surface_labels(names: Sequence[str]) -> list[str]:
    """Prim paths without the leading part that all of them share."""
    parts = [name.strip("/").split("/") for name in names]
    shared = 0
    while (
        all(len(part) > shared + 1 for part in parts)
        and len({part[shared] for part in parts}) == 1
    ):
        shared += 1
    return ["/".join(part[shared:]) for part in parts]


def _tree_row(
    imgui: Any,
    layer: Union[VisualizeUSD, VisualizeArrays],
    surface: Optional[str],
    label: str,
    flags: int,
) -> tuple[bool, bool]:
    """Draw the visibility checkbox and the tree row of a file, a surface, the
    in-memory items or one of them.

    Returns:
        Whether the row is open, and whether it was clicked.
    """
    changed, visible = imgui.checkbox(f"##visible{surface}", layer.is_visible(surface))
    if changed:
        layer.set_visible(visible, surface)
    imgui.same_line()
    opened = imgui.tree_node_ex(f"{label}##{surface}", flags)
    return bool(opened), bool(imgui.is_item_clicked())


def _flow_row(imgui: Any, layer: VisualizeFlowUSD, flags: int) -> bool:
    """Draw the checkbox and the tree row of a flow field; return whether
    the row was clicked. Checking the box shows particles."""
    changed, shown = imgui.checkbox("##visible", layer.mode != "none")
    if changed:
        layer.set_mode("particles" if shown else "none")
    imgui.same_line()
    label = layer.name.rsplit("/", 1)[-1]
    imgui.tree_node_ex(f"{label} (flow)##flow", flags)
    return bool(imgui.is_item_clicked())


def _scene_tree(
    imgui: Any,
    layers: Sequence[Listed],
    selection: tuple[int, Optional[str]],
) -> tuple[int, Optional[str]]:
    """Draw a row per file, with a row per surface and per flow field of the
    file under it, a row per flow field of any other file, and the row of
    the in-memory items with a row per item under it; return the clicked
    row."""
    flags = imgui.TreeNodeFlags_
    row = flags.span_avail_width.value
    group = row | flags.default_open.value | flags.open_on_arrow.value
    leaf = row | flags.leaf.value | flags.no_tree_push_on_open.value
    picked = selection

    def chosen(index: int, surface: Optional[str] = None) -> int:
        return int(flags.selected.value) if selection == (index, surface) else 0

    def flow_rows(path: Optional[Path]) -> None:
        """Rows of the flow fields of a file, or of those without a file row."""
        nonlocal picked
        for index, flow in enumerate(layers):
            if isinstance(flow, VisualizeFlowUSD) and (
                flow.path == path if path else flow.path not in files
            ):
                imgui.push_id(str(index))
                if _flow_row(imgui, flow, leaf | chosen(index)):
                    picked = (index, None)
                imgui.pop_id()

    files = [layer.path for layer in layers if isinstance(layer, VisualizeUSD)]
    for index, layer in enumerate(layers):
        if not isinstance(layer, VisualizeUSD):
            continue
        imgui.push_id(str(index))
        opened, clicked = _tree_row(
            imgui, layer, None, layer.path.name, group | chosen(index)
        )
        if clicked:
            picked = (index, None)
        if opened:
            names = layer.surfaces()
            for surface, label in zip(names, surface_labels(names)):
                flagged = leaf | chosen(index, surface)
                if _tree_row(imgui, layer, surface, label, flagged)[1]:
                    picked = (index, surface)
            flow_rows(layer.path)
            imgui.tree_pop()
        imgui.pop_id()
    flow_rows(None)
    for index, layer in enumerate(layers):
        if not isinstance(layer, VisualizeArrays):
            continue
        imgui.push_id(str(index))
        opened, clicked = _tree_row(
            imgui, layer, None, SENT_DATA, group | chosen(index)
        )
        if clicked:
            picked = (index, None)
        if opened:
            for name in layer.names():
                if _tree_row(imgui, layer, name, name, leaf | chosen(index, name))[1]:
                    picked = (index, name)
            imgui.tree_pop()
        imgui.pop_id()
    return picked


def _sent_controls(imgui: Any, layer: VisualizeArrays, name: Optional[str]) -> None:
    """How the selected surface or point cloud held in memory is shown."""
    if name is None:
        imgui.text("Surfaces and points sent by another program")
        return
    if layer.is_surface(name):
        changed, opacity = imgui.slider_float(
            "opacity", layer.shown_opacity(name), 0.0, 1.0
        )
        if changed:
            layer.set_opacity(opacity, name)
    if not layer.has_scalars(name):
        return
    imgui.text(f"colored by {layer.label(name)}")
    maps = list(COLORMAPS)
    if layer.colormap_name(name) not in maps:
        maps.append(layer.colormap_name(name))
    changed, picked = imgui.combo(
        "colormap", maps.index(layer.colormap_name(name)), maps
    )
    if changed:
        layer.set_colormap(maps[picked], name)
    low, high = layer.display_limits(name)
    low_changed, new_low = imgui.input_float("low", low)
    high_changed, new_high = imgui.input_float("high", high)
    if (low_changed or high_changed) and new_low < new_high:
        layer.set_limits(new_low, new_high, name)
    if layer.probe is not None and layer.probe[0] != name:
        # The curve belongs to the controls of the probed item.
        imgui.text(f"The probe is on {layer.probe[0]}")
        return
    _probe_curve(imgui, layer, layer.display_limits(name))


def _motion_controls(imgui: Any, layer: VisualizeUSD) -> None:
    """The reference frame of a moving file, its ghost, the displacement
    arrows and the amplification of the motion."""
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


def _color_controls(imgui: Any, layer: VisualizeUSD, surface: Optional[str]) -> None:
    """The value that colors the selected surface, and how.

    With the file selected (no surface), the controls show the choices of its
    first surface that is colored by a value and change every surface.
    """
    names = [
        name
        for name in layer.fields
        if name == VisualizeUSD.USD_COLOR
        or surface is None
        or surface in layer.surfaces(name)
    ]
    look = layer.look(surface)
    changed, picked = imgui.combo(
        "color by", names.index(look.field), [layer.fields[name][0] for name in names]
    )
    if changed:
        layer.set_field(names[picked], surface)
        look = layer.look(surface)
    if look.field == VisualizeUSD.USD_COLOR:
        imgui.text("Color by a value to plot it over time at a Ctrl+clicked point")
        return
    maps = ["default", *COLORMAPS]
    if look.colormap is not None and look.colormap not in maps:
        maps.append(look.colormap)
    current = 0 if look.colormap is None else maps.index(look.colormap)
    changed, picked = imgui.combo("colormap", current, maps)
    if changed:
        layer.set_colormap(maps[picked] if picked else None, surface)
    modes = list(layer.RANGE_MODES)
    low, high = layer.display_limits(surface)
    changed, picked = imgui.combo("range", modes.index(look.range_mode), modes)
    if changed:
        # A manual range starts from the one shown.
        layer.set_range(modes[picked], low, high, surface=surface)
    look = layer.look(surface)
    if look.range_mode == "percentile":
        changed, percentile = imgui.slider_float(
            "percentile", look.range_percentile, 90.0, 100.0
        )
        if changed and percentile > 50.0:
            layer.set_range("percentile", percentile=percentile, surface=surface)
    elif look.range_mode == "manual":
        low_changed, new_low = imgui.input_float("low", low)
        high_changed, new_high = imgui.input_float("high", high)
        if (low_changed or high_changed) and new_low < new_high:
            layer.set_range("manual", new_low, new_high, surface=surface)
    else:
        imgui.text(f"{low:.4g} to {high:.4g}")
    _probe_curve(imgui, layer, (low, high))


def _probe_curve(
    imgui: Any,
    layer: Union[VisualizeUSD, VisualizeArrays],
    limits: tuple[float, float],
) -> None:
    """Plot the value at the probed point over all frames, marking the shown one."""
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


def _flow_controls(imgui: Any, layer: VisualizeFlowUSD) -> None:
    """How the velocity field of a flow layer is shown and, while it is
    shown, how it is colored."""
    with _box(imgui, "Flow"):
        _flow_drawing(imgui, layer)
    if layer.mode != "none":
        with _box(imgui, "Color"):
            _flow_color(imgui, layer)


def _flow_drawing(imgui: Any, layer: VisualizeFlowUSD) -> None:
    """How the velocity field of a flow layer is shown, and its parameters."""
    modes = list(layer.MODES)
    changed, picked = imgui.combo("show", modes.index(layer.mode), modes)
    if changed:
        layer.set_mode(modes[picked])
    if layer.mode == "none":
        return
    seedings = list(layer.SEEDINGS)
    changed, picked = imgui.combo("seeds", seedings.index(layer.seeding), seedings)
    if changed:
        layer.set_seeding(seedings[picked])
    size_mm = 1e3 * layer.size
    if layer.mode == "streamlines":
        counted, count = imgui.slider_int("lines", layer.streamline_count, 10, 5000)
        sized, length = imgui.slider_float(
            "length (mm)", 1e3 * layer.streamline_length_m, 1.0, size_mm
        )
        if counted or sized:
            layer.set_streamlines(count, 1e-3 * length)
    elif layer.mode == "arrows":
        counted, count = imgui.slider_int("arrows", layer.arrow_count, 10, 20000)
        sized, scale = imgui.slider_float(
            "length (mm per m/s)", 1e3 * layer.arrow_scale_s, 0.1, size_mm
        )
        if counted or sized:
            layer.set_arrows(count, 1e-3 * scale)
    else:
        counted, count = imgui.slider_int(
            "particles", layer.particle_count, 100, 200000
        )
        stepped, step = imgui.slider_float(
            "step (ms)", 1e3 * layer.particle_step_s, 0.05, 20.0
        )
        trailed, trail = imgui.slider_int("trail", layer.trail_length, 0, 64)
        sized, radius = imgui.slider_float(
            "size (mm)", 1e3 * layer.particle_radius_m, 0.05, 5.0
        )
        if counted or stepped or trailed or sized:
            layer.set_particles(count, 1e-3 * step, trail, 1e-3 * radius)


def _flow_color(imgui: Any, layer: VisualizeFlowUSD) -> None:
    """The speed colormap of a flow layer and the speed at its upper end."""
    maps = list(COLORMAPS)
    if layer.colormap not in maps:
        maps.append(layer.colormap)
    changed, picked = imgui.combo("colormap", maps.index(layer.colormap), maps)
    if changed:
        layer.set_colormap(maps[picked])
    changed, speed = imgui.input_float("max speed (m/s)", layer.speed_limits()[1])
    if changed and speed > 0.0:
        layer.set_speed_limit(speed)


def time_panel(imgui: Any, viewer: ViewerBase, title: str = "Time") -> None:
    """Scrub, play and step the clock of a viewer, like a music player.

    Offers the time slider, buttons to skip to the start, step back a frame,
    play or pause, step forward a frame and skip to the end, the loop
    checkbox, and the playback rate as a multiple of the saved motion.
    """
    if not _header(imgui, title, True):
        return
    imgui.push_id(title)
    try:
        with _box(imgui, "Playback"):
            changed, time_s = imgui.slider_float(
                "time (s)", viewer.time_s, viewer.start_s, viewer.end_s
            )
            if changed:
                viewer.set_time(time_s)
            if imgui.button("|<"):
                viewer.set_time(viewer.start_s)
            imgui.same_line()
            if imgui.button("<"):
                viewer.step_frame(-1)
            imgui.same_line()
            if imgui.button("pause" if viewer.playing else "play"):
                viewer.set_playing(not viewer.playing)
            imgui.same_line()
            if imgui.button(">"):
                viewer.step_frame(1)
            imgui.same_line()
            if imgui.button(">|"):
                viewer.set_time(viewer.end_s)
            changed, loop = imgui.checkbox("loop", viewer.loop)
            if changed:
                viewer.set_loop(loop)
            changed, rate = imgui.slider_float(
                "rate (x)",
                viewer.rate,
                *_RATES,
                "%.2f",
                imgui.SliderFlags_.logarithmic.value,
            )
            if changed and rate > 0.0:
                viewer.set_rate(rate)
    finally:
        imgui.pop_id()


def cutting_panel(
    imgui: Any, plane: ProcessCuttingPlane, title: str = "Cutting plane"
) -> None:
    """Enable the cutting plane, move, turn and flip it, and set the opacity
    of the rectangle that marks it (0 hides the rectangle).

    Every control is offered whether or not the plane is enabled: a plane that
    cuts nothing still places the seeds of a flow field.
    """
    if not _header(imgui, title, False):
        return
    imgui.push_id(title)
    try:
        with _box(imgui, "Display"):
            _, plane.enabled = imgui.checkbox("enabled", plane.enabled)
            _, plane.opacity = imgui.slider_float("opacity", plane.opacity, 0.0, 1.0)
        with _box(imgui, "Position"):
            for axis in ("x", "y", "z"):
                if imgui.button(axis.upper()):
                    plane.set_axis(axis)
                imgui.same_line()
            imgui.new_line()
            reach = plane.radius
            _, plane.offset = imgui.slider_float(
                "offset (m)", plane.offset, -reach, reach
            )
            _, plane.azimuth = imgui.slider_float(
                "azimuth", plane.azimuth, -180.0, 180.0
            )
            _, plane.elevation = imgui.slider_float(
                "elevation", plane.elevation, -90.0, 90.0
            )
            _, plane.flipped = imgui.checkbox("flip", plane.flipped)
    finally:
        imgui.pop_id()


def view_panel(
    imgui: Any, cameras: Sequence[str], title: str = "View"
) -> Optional[str]:
    """Offer a button that returns to each named viewpoint ("Reset Camera" for
    a single one) and list the mouse and key controls.

    Returns:
        The name of the viewpoint whose button was pressed, else ``None``.
    """
    if not _header(imgui, title, False):
        return None
    imgui.push_id(title)
    try:
        picked = None
        for name in cameras:
            label = "Reset Camera" if len(cameras) == 1 else f"Reset Camera: {name}"
            if imgui.button(label):
                picked = name
        with _box(imgui, "Controls"):
            for line in CONTROLS:
                imgui.text(line)
        return picked
    finally:
        imgui.pop_id()


def about_panel(imgui: Any, title: str = "About") -> None:
    """Name the viewer and its developer, and link to the source,
    documentation, issues and discussions of MONAI-Physio."""
    if not _header(imgui, title, False):
        return
    imgui.text(APP_NAME)
    imgui.text(CREDIT)
    for label, url in LINKS:
        imgui.text_link_open_url(label, url)


def scalar_bar(
    imgui: Any,
    label: str,
    colormap: str,
    limits: tuple[float, float],
    viewport: tuple[float, float, float, float],
    column: int = 0,
) -> None:
    """Draw a vertical scalar bar at the right edge of the 3D view.

    Args:
        imgui: The Dear ImGui module of the viewer.
        label: Name of the shown value, drawn above the bar.
        colormap: Matplotlib colormap name.
        limits: Values at the bottom and the top of the bar.
        viewport: Left, top, width and height [pixels] of the 3D view in the
            window.
        column: 0 for the bar at the edge, 1 for a second bar to its left.
    """
    draw = imgui.get_foreground_draw_list()
    x, y, width, height = viewport
    left = x + width - _BAR_MARGIN - column * _BAR_PITCH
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
    label_left = min(
        left,
        x + width - 8.0 - column * _BAR_PITCH - imgui.calc_text_size(label).x,
    )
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
