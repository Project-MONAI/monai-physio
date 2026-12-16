"""Tests of the viewer's settings panels, driven by a scripted stand-in for ImGui."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pxr import Sdf, Usd, UsdGeom

from monai_physio.view.panels import COLORMAPS, flow_panel, motion_panel, scalar_bar
from monai_physio.view.visualize_flow_usd import VisualizeFlowUSD
from monai_physio.view.visualize_usd import USD_COLOR, VisualizeUSD
from tests.test_view_visualize_flow_usd import write_flow_stage

pytestmark = pytest.mark.requires_gpu


class _Imgui:
    """Returns scripted widget results by label and records what was drawn."""

    class _Vector:
        def __init__(self, *values: float) -> None:
            self.values = values
            self.x, self.y = values[0], values[1]

    ImVec2 = ImVec4 = _Vector

    def __init__(self, **picks: Any) -> None:
        self.picks = picks
        self.labels: list[str] = []
        self.rectangles = 0
        self.texts: list[str] = []
        self.plots: list[tuple[Any, str]] = []
        self.lefts: list[float] = []

    def collapsing_header(self, title: str) -> bool:
        return True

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
        self, label: str, value: float, low: float, high: float
    ) -> tuple[bool, float]:
        return self._widget(label, value)

    def slider_int(
        self, label: str, value: int, low: int, high: int
    ) -> tuple[bool, int]:
        return self._widget(label, value)

    def checkbox(self, label: str, value: bool) -> tuple[bool, bool]:
        return self._widget(label, value)

    def separator(self) -> None: ...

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


def test_usd_color_offers_only_the_field_choice(layer: VisualizeUSD) -> None:
    imgui = _Imgui()
    motion_panel(imgui, layer)
    assert imgui.labels == ["color by", "opacity"]
    assert layer.field == USD_COLOR


def test_the_panel_sets_field_surface_colormap_and_range(layer: VisualizeUSD) -> None:
    """Each choice goes through the layer's setters; the range starts from the shown one."""
    motion_panel(_Imgui(**{"color by": "Strain"}), layer)
    assert layer.field == "Strain"
    imgui = _Imgui(surface="/World/b", colormap="turbo")
    motion_panel(imgui, layer)
    assert imgui.labels == ["color by", "surface", "colormap", "range", "opacity"]
    assert layer.surface == "/World/b"
    assert layer.colormap == "turbo"
    assert "turbo" in COLORMAPS
    motion_panel(_Imgui(range="manual"), layer)
    assert layer.range_mode == "manual"
    assert layer.manual_limits == pytest.approx((0.0, 2.0))
    imgui = _Imgui(high=5.0)
    motion_panel(imgui, layer)
    assert imgui.labels[-3:] == ["low", "high", "opacity"]
    assert layer.manual_limits == pytest.approx((0.0, 5.0))
    motion_panel(_Imgui(low=9.0), layer)  # Not below the upper limit: ignored.
    assert layer.manual_limits == pytest.approx((0.0, 5.0))
    motion_panel(_Imgui(range="percentile"), layer)
    motion_panel(_Imgui(percentile=95.0), layer)
    assert layer.range_percentile == 95.0
    motion_panel(_Imgui(surface="all surfaces", colormap="default"), layer)
    assert (layer.surface, layer.colormap) == (None, None)


def test_the_scalar_bar_shows_the_label_and_the_limits_inside_the_view() -> None:
    """A label wider than the bar's margin is moved left to end inside the view."""
    imgui = _Imgui()
    positions = []
    imgui.add_text = lambda position, color, text: positions.append(  # type: ignore[method-assign]
        (position.x, text)
    )
    scalar_bar(
        imgui, "A long label", "viridis", (-2.0, 6.0), (100.0, 0.0, 500.0, 400.0)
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
    motion_panel(imgui, layer)
    # The arrow count appears once the arrows are on.
    assert imgui.labels == [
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
    motion_panel(imgui, layer)
    assert layer.arrow_count == 50


def test_a_static_layer_has_no_motion_controls(layer: VisualizeUSD) -> None:
    imgui = _Imgui()
    motion_panel(imgui, layer)
    assert "reference frame" not in imgui.labels


def test_the_probe_curve_is_plotted_with_the_shown_frame_marked(
    layer: VisualizeUSD,
) -> None:
    """Without a probe the panel says how to set one; with one it plots the field."""
    layer.set_field("Strain")
    imgui = _Imgui()
    motion_panel(imgui, layer)
    assert any("Ctrl+click" in text for text in imgui.texts)
    assert imgui.plots == []
    assert layer.pick(np.array([0.001, 0.001, 1.0]), np.array([0.0, 0.0, -1.0]))
    expected = layer.probe_values()
    imgui = _Imgui(**{"clear probe": True})
    motion_panel(imgui, layer)
    ((values, overlay),) = imgui.plots
    np.testing.assert_allclose(values, expected)
    assert overlay == f"{values[0]:.4g}"
    assert layer.probe is None  # The button cleared it.


def test_the_opacity_slider_sets_the_opacity_of_the_surfaces(
    layer: VisualizeUSD,
) -> None:
    assert layer.opacity is None
    motion_panel(_Imgui(opacity=0.3), layer)
    assert layer.opacity == pytest.approx(0.3)


def test_the_flow_panel_offers_the_parameters_of_the_shown_mode(
    tmp_path: Path,
) -> None:
    """Only the mode is offered while nothing is shown; then its parameters."""
    flow = VisualizeFlowUSD(write_flow_stage(tmp_path / "flow.usda"))
    imgui = _Imgui()
    assert not flow_panel(imgui, flow)
    assert imgui.labels == ["show"]
    imgui = _Imgui(show="streamlines", lines=40, colormap="gray")
    assert flow_panel(imgui, flow)
    assert imgui.labels == [
        "show",
        "seeds",
        "lines",
        "length (mm)",
        "colormap",
        "max speed (m/s)",
    ]
    assert (flow.mode, flow.streamline_count, flow.colormap) == (
        "streamlines",
        40,
        "gray",
    )
    imgui = _Imgui(show="arrows", seeds="whole lumen")
    assert flow_panel(imgui, flow)
    assert imgui.labels[2:4] == ["arrows", "length (mm per m/s)"]
    assert flow.seeding == "whole lumen"
    scale = {"length (mm per m/s)": 20.0, "max speed (m/s)": 3.0}
    assert not flow_panel(_Imgui(**scale), flow)
    assert flow.arrow_scale_s == pytest.approx(0.02)
    assert flow.speed_limits() == (0.0, 3.0)
    flow_panel(_Imgui(**{"max speed (m/s)": -1.0}), flow)  # Not positive: ignored.
    assert flow.speed_limits() == (0.0, 3.0)
    imgui = _Imgui(show="particles", trail=0, particles=700)
    flow_panel(imgui, flow)
    assert imgui.labels[2:6] == ["particles", "step (ms)", "trail", "size (mm)"]
    assert (flow.particle_count, flow.trail_length) == (700, 0)


def test_a_second_scalar_bar_is_drawn_to_the_left_of_the_first() -> None:
    first, second = _Imgui(), _Imgui()
    scalar_bar(first, "speed", "turbo", (0.0, 1.0), (0.0, 0.0, 800.0, 600.0))
    scalar_bar(second, "speed", "turbo", (0.0, 1.0), (0.0, 0.0, 800.0, 600.0), 1)
    assert first.rectangles == second.rectangles > 0
    assert second.lefts[0] < first.lefts[0] - 100.0
