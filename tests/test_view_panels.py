"""Tests of the viewer's panels, driven by a scripted stand-in for ImGui."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import pyvista as pv
from pxr import Sdf, Usd, UsdGeom

from monai_physio import ConvertFieldsToUSD
from monai_physio.view.panels import ViewerPanels
from monai_physio.view.process_cutting_plane import ProcessCuttingPlane
from monai_physio.view.viewer_base import ViewerBase
from monai_physio.view.visualize_arrays import VisualizeArrays
from monai_physio.view.visualize_flow_usd import VisualizeFlowUSD
from monai_physio.view.visualize_image import VisualizeImage
from monai_physio.view.visualize_usd import VisualizeUSD
from tests.test_view_visualize_flow_usd import write_flow_stage

pytestmark = pytest.mark.requires_gpu


class _Imgui:
    """Returns scripted widget results by label and records what was drawn."""

    class _Vector:
        def __init__(self, *values: float) -> None:
            self.values = values
            self.x, self.y = values[0], values[1]

    class _Flag:
        """Every flag name gives a distinct bit, like ImGui's flag enums."""

        def __init__(self) -> None:
            self.bits: dict[str, int] = {}

        def __getattr__(self, name: str) -> Any:
            bit = self.bits.setdefault(name, 1 << len(self.bits))
            return type("Bit", (), {"value": bit})

    class _Style:
        """Keeps the colors a style is given; other settings are attributes."""

        def __init__(self) -> None:
            self.colors: dict[int, tuple[float, ...]] = {}

        def set_color_(self, index: int, color: Any) -> None:
            self.colors[index] = color.values

    ImVec2 = ImVec4 = _Vector

    def __init__(self, clicked: Any = "", closed: Any = (), **picks: Any) -> None:
        # ``clicked`` (a label) and ``closed`` (labels) are ``Any`` so that a
        # dictionary of picks can be unpacked into the call.
        self.picks = picks
        #: The tree row that is clicked, and the headers that are closed.
        self.clicked: str = clicked
        self.closed: tuple[str, ...] = closed
        self.Cond_ = self.TreeNodeFlags_ = self.SliderFlags_ = self._Flag()
        self.ChildFlags_ = self._Flag()
        self.Col_ = self._Flag()
        self.style = self._Style()
        self.headers: dict[str, bool] = {}
        self.rows: list[tuple[str, bool]] = []
        self.links: list[tuple[str, str]] = []
        self.pops = 0
        self.children = 0
        #: Headings of the boxes that group controls.
        self.headings: list[str] = []
        self.labels: list[str] = []
        self.rectangles = 0
        self.texts: list[str] = []
        self.plots: list[tuple[Any, str]] = []
        self.lefts: list[float] = []

    def set_next_item_open(self, opened: bool, condition: int) -> None:
        self._opened = opened

    def collapsing_header(self, title: str) -> bool:
        self.headers[title] = self._opened
        return title not in self.closed

    def tree_node_ex(self, label: str, flags: int) -> bool:
        selected = bool(flags & self.TreeNodeFlags_.selected.value)
        self.rows.append((label.split("##")[0], selected))
        self._row = label
        return True

    def is_item_clicked(self) -> bool:
        return self._row.split("##")[1] == self.clicked

    def tree_pop(self) -> None:
        self.pops += 1

    def same_line(self) -> None: ...

    def begin_child(self, name: str, size: Any, flags: int) -> bool:
        self.children += 1
        return True

    def end_child(self) -> None:
        self.children -= 1

    def get_frame_height_with_spacing(self) -> float:
        return 20.0

    def new_line(self) -> None: ...

    def text_link_open_url(self, label: str, url: str) -> None:
        self.links.append((label, url))

    def push_id(self, name: str) -> None: ...

    def pop_id(self) -> None: ...

    def _widget(self, label: str, current: Any) -> tuple[bool, Any]:
        self.labels.append(label)
        if label in self.picks:
            return True, self.picks.pop(label)
        return False, current

    def combo(self, label: str, current: int, items: list[str]) -> tuple[bool, int]:
        changed, value = self._widget(label, current)
        return changed, items.index(value) if changed else current

    def slider_float(
        self, label: str, value: float, low: float, high: float, *options: Any
    ) -> tuple[bool, float]:
        return self._widget(label, value)

    def slider_int(
        self, label: str, value: int, low: int, high: int
    ) -> tuple[bool, int]:
        return self._widget(label, value)

    def checkbox(self, label: str, value: bool) -> tuple[bool, bool]:
        return self._widget(label, value)

    def separator(self) -> None: ...

    def text_disabled(self, text: str) -> None:
        self.headings.append(text)

    def get_style(self) -> Any:
        return self.style

    def push_item_width(self, width: float) -> None: ...

    def pop_item_width(self) -> None: ...

    def get_font_size(self) -> float:
        return 16.0

    def plot_lines(self, label: str, values: Any, **options: Any) -> None:
        self.plots.append((values, options["overlay_text"]))

    def get_item_rect_min(self) -> Any:
        return self._Vector(0.0, 0.0)

    def get_item_rect_max(self) -> Any:
        return self._Vector(100.0, 90.0)

    def get_window_draw_list(self) -> _Imgui:
        return self

    def add_line(self, start: Any, end: Any, color: int) -> None: ...

    def button(self, label: str) -> bool:
        return bool(self.picks.pop(label, False))

    def input_float(self, label: str, value: float) -> tuple[bool, float]:
        return self._widget(label, value)

    def text(self, text: str) -> None:
        self.texts.append(text)

    # Scalar bar drawing.
    def get_foreground_draw_list(self) -> _Imgui:
        return self

    def calc_text_size(self, text: str) -> Any:
        return self._Vector(8.0 * len(text), 16.0)

    def get_text_line_height(self) -> float:
        return 16.0

    def color_convert_float4_to_u32(self, color: Any) -> int:
        return 0

    def add_rect_filled(self, lower: Any, upper: Any, color: int) -> None:
        self.rectangles += 1
        self.lefts.append(lower.x)

    def add_text(self, position: Any, color: int, text: str) -> None:
        self.texts.append(text)


@pytest.fixture
def layer(tmp_path: Path) -> VisualizeUSD:
    """Two triangles; ``Strain`` is [-1, 0, 3] on the first and [0, 1, 2] on the second."""
    path = tmp_path / "panel.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    for name, values in (("a", [-1.0, 0.0, 3.0]), ("b", [0.0, 1.0, 2.0])):
        mesh = UsdGeom.Mesh.Define(stage, f"/World/{name}")
        mesh.GetFaceVertexCountsAttr().Set([3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
        mesh.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "Strain", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
        ).Set(values)
    stage.GetRootLayer().Save()
    return VisualizeUSD(path)


def _scene(imgui: _Imgui, layer: VisualizeUSD, surface: Any = None) -> Any:
    """Draw the scene panel of one layer with a surface (or the file) selected."""
    return ViewerPanels(imgui).scene([layer], (0, surface))


def _widgets(imgui: _Imgui) -> list[str]:
    """Labels of the widgets drawn, without the visibility checkboxes of the tree."""
    return [label for label in imgui.labels if not label.startswith("##visible")]


def test_usd_color_offers_only_the_field_choice(layer: VisualizeUSD) -> None:
    imgui = _Imgui()
    _scene(imgui, layer)
    assert _widgets(imgui) == ["color by", "opacity"]
    assert layer.field == VisualizeUSD.USD_COLOR


def test_the_tree_lists_the_file_and_its_surfaces_and_selects_the_clicked_row(
    layer: VisualizeUSD,
) -> None:
    imgui = _Imgui()
    assert _scene(imgui, layer) == (0, None)
    assert imgui.rows == [("panel.usda", True), ("a", False), ("b", False)]
    assert imgui.pops == 1 and imgui.children == 0  # The box was closed.
    imgui = _Imgui(clicked="/World/b")
    assert _scene(imgui, layer) == (0, "/World/b")
    imgui = _Imgui(clicked="None")
    assert _scene(imgui, layer, "/World/b") == (0, None)
    assert imgui.rows == [("panel.usda", False), ("a", False), ("b", True)]


def test_surface_labels_drop_the_shared_leading_part() -> None:
    assert ViewerPanels.surface_labels(["/World/heart/Mesh"]) == ["Mesh"]
    assert ViewerPanels.surface_labels(["/World/a/Mesh", "/World/b/Mesh"]) == [
        "a/Mesh",
        "b/Mesh",
    ]
    assert ViewerPanels.surface_labels(["/World/a", "/World/a/b"]) == ["a", "a/b"]


def test_the_tree_checkboxes_show_and_hide_a_surface_or_the_file(
    layer: VisualizeUSD,
) -> None:
    _scene(_Imgui(**{"##visible/World/a": False}), layer)
    assert not layer.is_visible("/World/a")
    assert layer.is_visible("/World/b") and layer.is_visible()
    _scene(_Imgui(**{"##visibleNone": False}), layer)
    assert not layer.is_visible()
    _scene(_Imgui(**{"##visibleNone": True}), layer)
    assert layer.is_visible("/World/a") and layer.is_visible("/World/b")


def test_the_panel_sets_field_colormap_and_range(layer: VisualizeUSD) -> None:
    """Each choice goes through the layer's setters; the range starts from the shown one."""
    _scene(_Imgui(**{"color by": "Strain"}), layer)
    assert [layer.look(name).field for name in layer.surfaces()] == ["Strain"] * 2
    imgui = _Imgui(colormap="turbo")
    _scene(imgui, layer)
    assert _widgets(imgui) == ["color by", "colormap", "range", "opacity"]
    assert layer.look().colormap == "turbo"
    assert "turbo" in ViewerPanels.COLORMAPS
    _scene(_Imgui(range="manual"), layer)
    assert layer.look().range_mode == "manual"
    assert layer.look().manual_limits == pytest.approx((-3.0, 3.0))
    imgui = _Imgui(high=5.0)
    _scene(imgui, layer)
    assert _widgets(imgui)[-3:] == ["low", "high", "opacity"]
    assert layer.look().manual_limits == pytest.approx((-3.0, 5.0))
    _scene(_Imgui(low=9.0), layer)  # Not below the upper limit: ignored.
    assert layer.look().manual_limits == pytest.approx((-3.0, 5.0))
    _scene(_Imgui(range="percentile"), layer)
    _scene(_Imgui(percentile=95.0), layer)
    assert layer.look("/World/b").range_percentile == 95.0
    _scene(_Imgui(colormap="default"), layer)
    assert layer.look().colormap is None


def test_each_selected_surface_keeps_its_own_value_colormap_and_range(
    layer: VisualizeUSD,
) -> None:
    _scene(_Imgui(**{"color by": "Strain"}, colormap="turbo"), layer, "/World/b")
    assert layer.look("/World/b").field == "Strain"
    assert layer.look("/World/a").field == VisualizeUSD.USD_COLOR
    # The other surface still has its USD color, and its controls say so.
    imgui = _Imgui()
    _scene(imgui, layer, "/World/a")
    assert _widgets(imgui) == ["color by", "opacity"]
    _scene(_Imgui(**{"color by": "Strain"}, range="manual"), layer, "/World/a")
    looks = layer.look("/World/a"), layer.look("/World/b")
    assert [look.colormap for look in looks] == [None, "turbo"]
    assert [look.range_mode for look in looks] == ["manual", "all frames"]
    _scene(_Imgui(**{"color by": "USD color"}), layer, "/World/b")
    assert layer.look("/World/b").field == VisualizeUSD.USD_COLOR
    assert layer.look("/World/a").field == "Strain"


def test_the_scalar_bar_shows_the_label_and_the_limits_inside_the_view() -> None:
    """A label wider than the bar's margin is moved left to end inside the view."""
    imgui = _Imgui()
    positions = []
    imgui.add_text = lambda position, color, text: positions.append(  # type: ignore[method-assign]
        (position.x, text)
    )
    ViewerPanels(imgui).scalar_bar(
        "A long label", "viridis", (-2.0, 6.0), (100.0, 0.0, 500.0, 400.0)
    )
    assert imgui.rectangles == 64
    assert [text for _, text in positions] == ["A long label", "6", "2", "-2"]
    assert positions[0][0] + 8.0 * len("A long label") <= 600.0
    assert all(100.0 <= x <= 600.0 for x, _ in positions)


def test_a_moving_layer_offers_the_motion_controls(tmp_path: Path) -> None:
    """Reference frame, ghost, arrows and amplification, each through its setter."""
    path = tmp_path / "moving.usda"
    stage = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(stage, "/World/a")
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    for frame in range(3):
        mesh.GetPointsAttr().Set(
            [(frame, 0, 0), (frame + 1, 0, 0), (frame, 1, 0)], Usd.TimeCode(frame)
        )
    stage.GetRootLayer().Save()
    layer = VisualizeUSD(path)
    picks = {
        "reference frame": 2,
        "reference ghost": True,
        "displacement arrows": True,
        "amplification": 3.0,
    }
    imgui = _Imgui(**picks)
    _scene(imgui, layer)
    # The arrow count appears once the arrows are on.
    assert _widgets(imgui) == [
        "color by",
        "opacity",
        "reference frame",
        "reference ghost",
        "displacement arrows",
        "arrows",
        "amplification",
    ]
    assert layer.reference_frame == 2
    assert layer.ghost_visible and layer.arrows_visible
    assert layer.amplification == 3.0
    imgui = _Imgui(arrows=50)
    _scene(imgui, layer)
    assert layer.arrow_count == 50


def test_a_static_layer_has_no_motion_controls(layer: VisualizeUSD) -> None:
    imgui = _Imgui()
    _scene(imgui, layer)
    assert "reference frame" not in imgui.labels


def test_the_probe_curve_is_plotted_with_the_shown_frame_marked(
    layer: VisualizeUSD,
) -> None:
    """Without a probe the panel says how to set one; with one it plots the field."""
    imgui = _Imgui()
    _scene(imgui, layer)
    assert any("Color by a value" in text for text in imgui.texts)
    layer.set_field("Strain")
    imgui = _Imgui()
    _scene(imgui, layer)
    assert any("Ctrl+click" in text for text in imgui.texts)
    assert imgui.plots == []
    assert layer.pick(np.array([0.001, 0.001, 1.0]), np.array([0.0, 0.0, -1.0]))
    expected = layer.probe_values()
    assert expected is not None
    imgui = _Imgui(**{"clear probe": True})
    _scene(imgui, layer)
    ((values, overlay),) = imgui.plots
    np.testing.assert_allclose(values, expected)
    assert overlay == f"{values[0]:.4g}"
    assert layer.probe is None  # The button cleared it.


def test_the_opacity_slider_sets_the_opacity_of_the_surfaces(
    layer: VisualizeUSD,
) -> None:
    assert layer.shown_opacity() == 1.0
    _scene(_Imgui(opacity=0.3), layer, "/World/b")
    assert layer.shown_opacity("/World/b") == pytest.approx(0.3)
    assert layer.shown_opacity("/World/a") == 1.0
    _scene(_Imgui(opacity=0.6), layer)
    assert layer.shown_opacity("/World/a") == layer.shown_opacity("/World/b") == 0.6


def test_items_held_in_memory_are_listed_and_the_selected_one_is_edited(
    layer: VisualizeUSD,
) -> None:
    square = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], np.float32)
    sent = VisualizeArrays([0.0, 1.0])
    pressure = np.array([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]], np.float32)
    sent.set_surface(
        "wall", square, [[0, 1, 2], [0, 2, 3]], scalars=pressure, label="pressure (Pa)"
    )
    sent.set_points("cells", square, 0.1)

    imgui = _Imgui(clicked="wall")
    assert ViewerPanels(imgui).scene([layer, sent], (0, None)) == (1, "wall")
    assert imgui.rows[-3:] == [
        (ViewerPanels.SENT_DATA, False),
        ("wall", False),
        ("cells", False),
    ]

    picks = {"opacity": 0.5, "colormap": "plasma", "low": 1.0, "high": 5.0}
    imgui = _Imgui(**picks)
    ViewerPanels(imgui).scene([layer, sent], (1, "wall"))
    assert imgui.rows[-2] == ("wall", True)
    assert "colored by pressure (Pa)" in imgui.texts
    assert sent.shown_opacity("wall") == 0.5
    assert sent.colormap_name("wall") == "plasma"
    assert sent.display_limits("wall") == (1.0, 5.0)
    assert any("Ctrl+click" in text for text in imgui.texts)

    # The probe curve of a probed point, and the checkbox that hides an item.
    assert sent.pick(np.array([0.7, -5.0, -0.8]), np.array([0.0, 1.0, 0.0]))
    imgui = _Imgui(**{"##visiblecells": False})
    ViewerPanels(imgui).scene([layer, sent], (1, "wall"))
    ((values, overlay),) = imgui.plots
    np.testing.assert_array_equal(values, [1.0, 5.0])
    assert overlay == "1"
    assert not sent.is_visible("cells")

    # The curve is shown with the probed item only.
    sent.set_points("blood", square, 0.1, scalars=[1.0, 2.0, 3.0, 4.0])
    imgui = _Imgui()
    ViewerPanels(imgui).scene([layer, sent], (1, "blood"))
    assert imgui.plots == [] and "The probe is on wall" in imgui.texts

    # A point cloud without scalars offers nothing; a removed item is deselected.
    imgui = _Imgui()
    ViewerPanels(imgui).scene([layer, sent], (1, "cells"))
    assert _widgets(imgui) == []
    sent.remove("cells")
    assert ViewerPanels(_Imgui()).scene([layer, sent], (1, "cells")) == (1, None)
    imgui = _Imgui()
    ViewerPanels(imgui).scene([layer, sent], (1, None))
    assert any("sent by another program" in text for text in imgui.texts)


def _flow(imgui: _Imgui, flow: VisualizeFlowUSD) -> None:
    """Draw the scene panel of one flow layer, which is selected."""
    ViewerPanels(imgui).scene([flow], (0, None))


def test_the_tree_lists_the_flow_field_of_a_file_under_it_and_selects_one_row(
    layer: VisualizeUSD, tmp_path: Path
) -> None:
    """A flow field is a row under its file, or beside the files without one."""
    path = write_flow_stage(tmp_path / "flow.usda")
    wall, flow = VisualizeUSD(path), VisualizeFlowUSD(path)
    name = flow.name.rsplit("/", 1)[-1]
    imgui = _Imgui(clicked="flow")
    assert ViewerPanels(imgui).scene([layer, wall, flow], (1, wall.surfaces()[0])) == (
        2,
        None,
    )
    assert imgui.rows == [
        ("panel.usda", False),
        ("a", False),
        ("b", False),
        ("flow.usda", False),
        (ViewerPanels.surface_labels(wall.surfaces())[0], True),
        (f"{name} (flow)", False),
    ]
    # The controls are those of the row that is now selected.
    assert "show" in imgui.labels and "color by" not in imgui.labels
    flow.set_mode("none")
    imgui = _Imgui()
    ViewerPanels(imgui).scene([layer, flow], (1, None))
    assert imgui.rows[-1] == (f"{name} (flow)", True)
    assert [selected for _, selected in imgui.rows].count(True) == 1
    assert _widgets(imgui) == ["show", "colored by"]


def test_the_checkbox_of_a_flow_field_shows_and_hides_it(tmp_path: Path) -> None:
    flow = VisualizeFlowUSD(write_flow_stage(tmp_path / "flow.usda"))
    _flow(_Imgui(**{"##visible": False}), flow)
    assert flow.mode == "none"
    _flow(_Imgui(**{"##visible": True}), flow)
    assert flow.mode == "particles"


def test_a_selected_flow_field_offers_the_parameters_of_the_shown_mode(
    tmp_path: Path,
) -> None:
    """Only the mode and the cut face are offered while nothing is shown."""
    flow = VisualizeFlowUSD(write_flow_stage(tmp_path / "flow.usda"))
    flow.set_mode("none")
    imgui = _Imgui()
    _flow(imgui, flow)
    assert _widgets(imgui) == ["show", "colored by"]
    imgui = _Imgui(show="streamlines", lines=40, colormap="gray")
    _flow(imgui, flow)
    assert _widgets(imgui) == [
        "show",
        "seeds",
        "lines",
        "length (mm)",
        "colored by",
        "colormap",
        "max speed (m/s)",
    ]
    assert (flow.mode, flow.streamline_count, flow.colormap) == (
        "streamlines",
        40,
        "gray",
    )
    imgui = _Imgui(show="arrows", seeds="cutting plane")
    _flow(imgui, flow)
    assert _widgets(imgui)[2:4] == ["arrows", "length (mm per m/s)"]
    # Each group of controls is a box, and all are closed again.
    assert imgui.headings == ["Flow", "Cut face", "Color"] and imgui.children == 0
    assert flow.seeding == "cutting plane"
    scale = {"length (mm per m/s)": 20.0, "max speed (m/s)": 3.0}
    _flow(_Imgui(**scale), flow)
    assert flow.arrow_scale_s == pytest.approx(0.02)
    assert flow.speed_limits() == (0.0, 3.0)
    _flow(_Imgui(**{"max speed (m/s)": -1.0}), flow)  # Not positive: ignored.
    assert flow.speed_limits() == (0.0, 3.0)
    imgui = _Imgui(show="particles", trail=0, particles=700)
    _flow(imgui, flow)
    assert _widgets(imgui)[2:6] == ["particles", "step (ms)", "trail", "size (mm)"]
    assert (flow.particle_count, flow.trail_length) == (700, 0)


def test_a_displacement_is_set_in_millimetres_and_has_no_cut_face(
    tmp_path: Path,
) -> None:
    grid = pv.ImageData(dimensions=(3, 3, 3), spacing=(10.0, 10.0, 10.0))
    grid.point_data["displacement_mm"] = np.tile([3.0, 0.0, 4.0], (27, 1))
    path = ConvertFieldsToUSD("heart", [grid]).add_to_usd(tmp_path / "motion.usd")
    flow = VisualizeFlowUSD(Path(path))
    imgui = _Imgui()
    _flow(imgui, flow)
    assert imgui.rows[-1] == ("heart (motion)", True)
    assert _widgets(imgui) == [
        "show",
        "seeds",
        "arrows",
        "length (x)",
        "colormap",
        "max displacement (mm)",
    ]
    _flow(_Imgui(**{"length (x)": 2.0, "max displacement (mm)": 8.0}), flow)
    assert flow.arrow_scale_s == 2.0
    assert flow.speed_limits() == pytest.approx((0.0, 0.008))
    _flow(_Imgui(**{"##visible": False}), flow)
    assert flow.mode == "none"
    _flow(_Imgui(**{"##visible": True}), flow)
    assert flow.mode == "arrows"


def test_the_cut_face_box_chooses_the_field_of_the_section(tmp_path: Path) -> None:
    """A section of the speed offers the colors of the flow without a mode."""
    flow = VisualizeFlowUSD(write_flow_stage(tmp_path / "flow.usda"))
    flow.set_mode("none")
    imgui = _Imgui(**{"colored by": "velocity_m_s"})
    _flow(imgui, flow)
    assert flow.cut_face == "velocity_m_s"
    assert _widgets(imgui)[2:] == ["colormap", "max speed (m/s)"]
    _flow(_Imgui(**{"colored by": "none"}), flow)
    assert flow.cut_face == "" and not flow.shown


def test_a_second_scalar_bar_is_drawn_to_the_left_of_the_first() -> None:
    first, second = _Imgui(), _Imgui()
    ViewerPanels(first).scalar_bar(
        "speed", "turbo", (0.0, 1.0), (0.0, 0.0, 800.0, 600.0)
    )
    ViewerPanels(second).scalar_bar(
        "speed", "turbo", (0.0, 1.0), (0.0, 0.0, 800.0, 600.0), 1
    )
    assert first.rectangles == second.rectangles > 0
    assert second.lefts[0] < first.lefts[0] - 100.0


def test_the_time_panel_scrubs_plays_steps_and_sets_the_rate(
    layer: VisualizeUSD,
) -> None:
    viewer = ViewerBase([layer])
    viewer.end_s = 2.0  # The one-frame layer alone gives a clock without a span.
    ViewerPanels(_Imgui(**{"time (s)": 1.5, "play": True})).time(viewer)
    assert viewer.time_s == 1.5 and viewer.playing
    ViewerPanels(_Imgui(**{"pause": True, "loop": False, "rate (x)": 0.25})).time(
        viewer
    )
    assert (viewer.playing, viewer.loop, viewer.rate) == (False, False, 0.25)
    ViewerPanels(_Imgui(**{"|<": True})).time(viewer)
    assert viewer.time_s == 0.0
    ViewerPanels(_Imgui(**{">|": True})).time(viewer)
    assert viewer.time_s == 2.0
    ViewerPanels(_Imgui(**{"rate (x)": 0.0})).time(viewer)  # Not positive: ignored.
    assert viewer.rate == 0.25


def test_the_cutting_panel_offers_its_controls_whether_or_not_enabled() -> None:
    plane = ProcessCuttingPlane()
    imgui = _Imgui(**{"offset (m)": 0.0})
    ViewerPanels(imgui).cutting_plane(plane)
    assert not plane.enabled
    assert imgui.labels[:3] == ["enabled", "opacity", "offset (m)"]
    picks = {"enabled": True, "opacity": 0.8, "Y": True, "offset (m)": 0.0}
    imgui = _Imgui(flip=True, **picks)
    ViewerPanels(imgui).cutting_plane(plane)
    assert (plane.enabled, plane.flipped, plane.opacity) == (True, True, 0.8)
    assert plane.azimuth == 90.0
    assert imgui.labels == [
        "enabled",
        "opacity",
        "offset (m)",
        "azimuth",
        "elevation",
        "flip",
    ]
    assert imgui.headings == ["Display", "Position"] and imgui.children == 0


def test_the_style_rounds_the_corners_and_colors_the_controls_with_the_accent() -> None:
    imgui = _Imgui()
    ViewerPanels(imgui).apply_style()
    settings = vars(imgui.style)
    assert settings["frame_rounding"] == settings["child_rounding"] == 6.0
    assert settings["window_border_size"] == 0.0
    accent = (0.25, 0.6, 1.0, 1.0)
    assert imgui.style.colors[imgui.Col_.check_mark.value] == accent
    assert imgui.style.colors[imgui.Col_.slider_grab_active.value] == accent


def test_the_view_panel_returns_the_pressed_camera() -> None:
    assert ViewerPanels(_Imgui()).view(["front", "side"]) is None
    imgui = _Imgui(**{"Reset Camera: side": True})
    assert ViewerPanels(imgui).view(["front", "side"]) == "side"
    assert ViewerPanels(_Imgui(**{"Reset Camera": True})).view(["front"]) == "front"
    assert any("rotate" in text for text in imgui.texts)


def test_the_about_panel_names_the_viewer_its_developer_and_links_to_the_project() -> (
    None
):
    imgui = _Imgui()
    ViewerPanels(imgui).about()
    assert imgui.texts == ["MONAI-Physio Viewer", "Developed by NVIDIA"]
    assert (ViewerPanels.APP_NAME, ViewerPanels.CREDIT) == tuple(imgui.texts)
    assert imgui.links == list(ViewerPanels.LINKS)
    urls = [url for _, url in ViewerPanels.LINKS]
    assert any("/issues/views/" in url for url in urls)
    assert any(url.endswith("/discussions") for url in urls)
    assert "https://project-monai.github.io/monai-physio/" in urls


def test_scene_and_time_start_open_and_the_others_closed(layer: VisualizeUSD) -> None:
    imgui = _Imgui()
    _scene(imgui, layer)
    ViewerPanels(imgui).time(ViewerBase([layer]))
    ViewerPanels(imgui).cutting_plane(ProcessCuttingPlane())
    ViewerPanels(imgui).view([])
    ViewerPanels(imgui).about()
    assert imgui.headers == {
        "Scene": True,
        "Time": True,
        "Cutting plane": False,
        "View": False,
        "About": False,
    }


@pytest.mark.parametrize("rate", [10.0, 24.0, 30.0])
def test_the_time_slider_dragged_to_its_end_shows_the_last_frame(
    rate: float,
) -> None:
    """ImGui itself drags it, without a window: it rounds what it returns."""
    imgui = pytest.importorskip("imgui_bundle").imgui
    layer = VisualizeArrays()
    layer.times = np.arange(20) / rate
    viewer = ViewerBase([layer])
    place: list[float] = []

    class _Placed:
        """ImGui that tells where it drew the time slider."""

        def __getattr__(self, name: str) -> Any:
            return getattr(imgui, name)

        def slider_float(self, label: str, *options: Any) -> Any:
            result = imgui.slider_float(label, *options)
            if label == "time (s)":
                corner = imgui.get_item_rect_min()
                place[:] = [corner.x + 5.0, corner.y + 5.0]
            return result

    context = imgui.create_context()
    try:
        io = imgui.get_io()
        io.display_size = imgui.ImVec2(800, 600)
        io.set_ini_filename("")
        io.backend_flags |= imgui.BackendFlags_.renderer_has_textures.value
        for step in range(10):
            io.delta_time = 0.02
            if place:
                io.add_mouse_pos_event(place[0] + (1000.0 if step > 5 else 0), place[1])
            if step in (4, 8):
                io.add_mouse_button_event(0, step == 4)
            imgui.new_frame()
            imgui.set_next_window_pos(imgui.ImVec2(0, 0))
            imgui.set_next_window_size(imgui.ImVec2(400, 500))
            imgui.begin("panel")
            ViewerPanels(_Placed()).time(viewer)
            imgui.end()
            imgui.render()
    finally:
        imgui.destroy_context(context)
    assert viewer.time_s == viewer.end_s == 19 / rate


def test_an_image_is_listed_under_its_file_and_its_slices_and_window_are_set(
    layer: VisualizeUSD,
) -> None:
    voxels = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
    ct = VisualizeImage([voxels], np.eye(4), name="chest CT", path=layer.path)
    sent = VisualizeImage([voxels], np.eye(4), name="MR")
    layers: list[Any] = [layer, ct, sent]

    imgui = _Imgui(clicked="image")
    assert ViewerPanels(imgui).scene(layers, (0, None))[0] in (1, 2)
    names = [row for row, _ in imgui.rows]
    assert names[0] == layer.path.name
    assert names[-2:] == ["chest CT (image)", "MR (image)"]
    # The file's row closes after its own image, before the other one.
    assert imgui.pops == 1

    imgui = _Imgui(**{"axial": True, "axial (mm)": 1.2, "center": 10.0, "width": 4.0})
    ViewerPanels(imgui).scene(layers, (1, None))
    assert imgui.rows[-2:] == [("chest CT (image)", True), ("MR (image)", False)]
    assert imgui.headings == ["Slices", "Window"]
    assert ct.planes["axial"].visible and ct.planes["axial"].position_mm == 1.0
    assert (ct.window_center, ct.window_width) == (10.0, 4.0)
    # A hidden slice offers no position.
    assert _widgets(imgui) == [
        *("axial", "axial (mm)", "coronal", "coronal (mm)", "sagittal"),
        *("center", "width"),
    ]

    # A width of zero shows nothing, so the last window stays.
    ViewerPanels(_Imgui(width=0.0)).scene(layers, (1, None))
    assert ct.window_width == 4.0
    ViewerPanels(_Imgui(**{"reset window": True})).scene(layers, (1, None))
    assert (ct.window_center, ct.window_width) == ct.default_window
    ViewerPanels(_Imgui(**{"##visible": False})).scene([sent], (0, None))
    assert not sent.visible
