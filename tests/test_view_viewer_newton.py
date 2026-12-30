"""Tests of ViewerNewton, rendered offscreen. They need the view extra."""

from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import pyvista as pv
import warp as wp
from numpy.typing import NDArray
from PIL import Image

from monai_physio.process_tests import ProcessTests
from monai_physio.view import Camera, DrawTarget, VisualizeBase
from monai_physio.view.visualize_base import TissueLook

pytest.importorskip("newton")
pytestmark = pytest.mark.requires_gpu

from monai_physio.view.viewer_newton import ViewerNewton, _NewtonTarget


class _Strip(VisualizeBase):
    """A square 1 m wide facing the camera, scalar 0 on its left edge, 1 on its right."""

    def __init__(self) -> None:
        super().__init__(np.array([0.0, 1.0]))
        self.cameras["front"] = Camera((0.0, -3.0, 0.0), 90.0, 0.0)
        x = np.array([-1, 1, 1, -1], np.float32)
        z = np.array([-1, -1, 1, 1], np.float32)
        self.points = wp.array(np.stack([x, np.zeros(4), z], 1), dtype=wp.vec3)
        self.indices = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
        self.scalars = wp.array([0.0, 1.0, 1.0, 0.0], dtype=wp.float32)
        self.hidden = False

    def draw(self, target: DrawTarget) -> None:
        target.log_mesh(
            "strip",
            self.points,
            self.indices,
            scalars=self.scalars,
            colormap="coolwarm",
            dynamic=True,
            hidden=self.hidden,
        )
        target.log_lines(
            "diagonal",
            wp.array([[-1.0, 0.0, -1.0]], dtype=wp.vec3),
            wp.array([[1.0, 0.0, 1.0]], dtype=wp.vec3),
            (0.0, 1.0, 0.0),
            hidden=self.hidden,
        )
        target.log_points(
            "dot",
            wp.array([[0.0, 0.0, 0.0]], dtype=wp.vec3),
            0.05,
            (0.0, 1.0, 0.0),
            hidden=self.hidden,
        )


class _Empty(_Strip):
    """The strip's camera and no drawing."""

    def draw(self, target: DrawTarget) -> None:
        pass


def _render(
    tmp_path: Path,
    renderer: str = "gl",
    layer: Optional[VisualizeBase] = None,
) -> NDArray[np.uint8]:
    """Render the strip, or another layer, offscreen and return its pixels."""
    viewer = ViewerNewton(
        [layer or _Strip()], renderer=renderer, headless=True, width=320, height=240
    )
    try:
        viewer.run(frames=2)
        viewer.screenshot(tmp_path / "view.png")
    finally:
        viewer.close()
    return np.asarray(Image.open(tmp_path / "view.png").convert("RGB"))


def test_scalars_color_the_mesh_through_the_colormap(tmp_path: Path) -> None:
    """Coolwarm is blue at 0 and red at 1, so the strip's left is bluer than its right."""
    image = _render(tmp_path).astype(int)
    height, width = image.shape[:2]
    left = image[height // 2, width // 2 - width // 8]
    right = image[height // 2, width // 2 + width // 8]
    assert left[2] > left[0]
    assert right[0] > right[2]


def test_the_ends_of_the_colormap_are_not_blended(tmp_path: Path) -> None:
    """Scalar 0 is the colormap's blue end, not a mix with its wrapped red end."""
    strip = _Strip()
    strip.scalars = wp.zeros(4, dtype=wp.float32)
    image = _render(tmp_path, layer=strip).astype(int)
    centre = image[image.shape[0] // 2, image.shape[1] // 2 - image.shape[1] // 8]
    assert centre[2] > 1.5 * centre[0]


def test_objects_shown_before_can_be_hidden(tmp_path: Path) -> None:
    """A mesh, line batch and point batch hidden after a frame leave the empty view."""
    empty = _render(tmp_path, layer=_Empty())
    strip = _Strip()
    viewer = ViewerNewton([strip], headless=True, width=320, height=240)
    try:
        viewer.run(frames=2)
        assert np.any(viewer.pixels() != empty)
        strip.hidden = True
        viewer.run(frames=2)
        np.testing.assert_array_equal(viewer.pixels(), empty)
    finally:
        viewer.close()


def test_camera_names_and_renderer_are_validated(tmp_path: Path) -> None:
    """Unknown cameras and renderers raise before drawing."""
    with pytest.raises(ValueError, match="renderer"):
        ViewerNewton([_Strip()], renderer="vulkan", headless=True)
    viewer = ViewerNewton([_Strip()], headless=True, width=64, height=64)
    try:
        with pytest.raises(ValueError, match="Unknown camera"):
            viewer.pick_camera("nope")
    finally:
        viewer.close()


_RENDERERS = [
    "gl",
    pytest.param(
        "rtx",
        marks=[
            pytest.mark.slow,
            pytest.mark.skipif(
                find_spec("ovrtx") is None, reason="needs the view-rtx extra"
            ),
        ],
    ),
]


@pytest.mark.parametrize("renderer", _RENDERERS)
def test_a_mesh_changes_between_a_fixed_color_and_changing_scalars(
    renderer: str,
) -> None:
    """Green, then the red end of coolwarm, then its blue end, then green again."""
    strip = _Strip()
    values: list[Optional[float]] = [None, 1.0, 0.0, None]
    seen: list[NDArray[np.int64]] = []

    def draw(target: DrawTarget) -> None:
        value = values[len(seen)]
        target.log_mesh(
            "strip",
            strip.points,
            strip.indices,
            scalars=None if value is None else wp.full(4, value, dtype=wp.float32),
            colormap=None if value is None else "coolwarm",
            color=(0.0, 1.0, 0.0),
            dynamic=True,
            backface_culling=False,
        )

    strip.draw = draw  # type: ignore[method-assign]
    viewer = ViewerNewton(
        [strip], renderer=renderer, headless=True, width=64, height=64
    )
    try:
        for _ in values:
            viewer.run(frames=4)
            seen.append(viewer.pixels()[32, 32, :3].astype(int))
    finally:
        viewer.close()
    green, red, blue, green_again = seen
    assert green[1] > 2 * max(green[0], green[2])
    assert red[0] > 2 * max(red[1], red[2])
    assert blue[2] > 2 * max(blue[0], blue[1])
    # ViewerRTX sends the color as a texture, which differs by a rounding step.
    np.testing.assert_allclose(green_again, green, atol=2)


def test_the_viewer_draws_its_panels_and_picks_the_pressed_camera() -> None:
    """Scene panels need a USD layer; the others are drawn for any layer."""
    from tests.test_view_panels import _Imgui

    viewer = ViewerNewton([_Strip()], headless=True)
    try:
        viewer.pick_camera = lambda name: picked.append(name)  # type: ignore[method-assign]
        picked: list[str] = []
        imgui = _Imgui(**{"Reset Camera": True, "play": True})
        viewer._panels(imgui)
        assert list(imgui.headers) == ["Time", "Cutting plane", "View", "About"]
        assert picked == [next(iter(viewer.cameras))]
        assert viewer.playing
    finally:
        viewer.close()


@pytest.mark.parametrize("renderer", _RENDERERS)
def test_newtons_wind_panel_is_hidden(renderer: str) -> None:
    viewer = ViewerNewton([_Strip()], renderer=renderer, headless=True)
    try:
        viewer.run(frames=2)
        # Newton's gui draws its "Wind" header only for a viewer with wind.
        assert viewer.viewer.wind is None
    finally:
        viewer.close()


@pytest.mark.slow
@pytest.mark.skipif(find_spec("ovrtx") is None, reason="needs the view-rtx extra")
def test_rtx_renderer_draws_the_same_scene(tmp_path: Path) -> None:
    """ViewerRTX shows the colored strip too (slow: first run compiles shaders)."""
    image = _render(tmp_path, "rtx").astype(int)
    height, width = image.shape[:2]
    left = image[height // 2, width // 2 - width // 8]
    right = image[height // 2, width // 2 + width // 8]
    assert left[2] > left[0]
    assert right[0] > right[2]


def test_placing_the_light_puts_it_at_the_camera_and_holds_it(tmp_path: Path) -> None:
    """The OpenGL sun points back along the view, and stays when the camera moves."""
    viewer = ViewerNewton([_Strip()], headless=True, width=64, height=64)
    try:
        viewer.run(frames=1)
        viewer.viewer.camera.orbit(40.0, 10.0)
        front = np.array(viewer.viewer.camera.get_front(), dtype=np.float64)
        viewer.place_light()
        sun = np.array(viewer.viewer.renderer._sun_direction, dtype=np.float64)
        np.testing.assert_allclose(sun, -front, atol=1e-5)
        viewer.viewer.camera.orbit(-90.0, 0.0)
        viewer.run(frames=1)
        np.testing.assert_allclose(
            viewer.viewer.renderer._sun_direction, sun, atol=1e-6
        )
    finally:
        viewer.close()


@pytest.mark.slow
@pytest.mark.skipif(find_spec("ovrtx") is None, reason="needs the view-rtx extra")
def test_rtx_starts_with_the_light_at_the_camera_and_keeps_colorings() -> None:
    """ViewerRTX draws a coloring it has drawn before from the object it kept."""
    strip = _Strip()
    viewer = ViewerNewton([strip], renderer="rtx", headless=True, width=320, height=240)
    try:
        front = np.array(viewer.viewer.camera.get_front(), dtype=np.float64)
        np.testing.assert_allclose(viewer._light_direction, front, atol=1e-6)
        target = viewer._target
        seen = []
        for value in (1.0, 0.0, 1.0, None, 0.0):
            scalars = None
            if value is not None:
                scalars = wp.full(strip.points.shape[0], value, dtype=wp.float32)

            def draw(target: DrawTarget, scalars: Any = scalars) -> None:
                target.log_mesh(
                    "strip",
                    strip.points,
                    strip.indices,
                    scalars=scalars,
                    colormap="coolwarm" if scalars is not None else None,
                    color=(0.0, 1.0, 0.0),
                )

            strip.draw = draw  # type: ignore[method-assign]
            viewer.run(frames=3)
            image = np.asarray(viewer.pixels(), dtype=int)
            seen.append(image[image.shape[0] // 2, image.shape[1] // 2, :3])
            shown = target._rtx_shown.get(f"{strip.drawing_name}/strip")
            assert (shown is None) == (value is None)
        # Two colorings were sent; the repeated ones reused them.
        assert [
            entry[0]
            for entry in target._rtx_kept[f"{strip.drawing_name}/strip"].values()
        ] == [
            f"colors0{strip.drawing_name}/strip",
            f"colors1{strip.drawing_name}/strip",
        ]
        red, blue, red_again, green, blue_again = seen
        assert red[0] > 2 * blue[0] and blue[2] > 2 * red[2]
        assert green[1] > 2 * max(green[0], green[2])
        np.testing.assert_allclose(red_again, red, atol=2)
        np.testing.assert_allclose(blue_again, blue, atol=2)
    finally:
        viewer.close()


@pytest.mark.slow
@pytest.mark.skipif(find_spec("ovrtx") is None, reason="needs the view-rtx extra")
def test_rtx_shows_light_through_tissue(tmp_path: Path) -> None:
    """Lit from behind, a 3 mm wall of tissue is brighter than a matte one.

    Without the setting that turns scattering on, RTX draws this tissue black.
    """
    color = (0.8, 0.3, 0.2)
    look = TissueLook(1.0, color, 0.005, (1.0, 0.5, 0.25), specular=0.0, roughness=0.5)
    strip = _Strip()
    strip.cameras["front"] = Camera((0.0, -0.3, 0.0), 90.0, 0.0)
    wall = pv.Cube(x_length=0.06, y_length=0.003, z_length=0.1).triangulate()
    indices = wp.array(wall.regular_faces.ravel(), dtype=wp.int32)
    changed: dict[str, Any] = {}

    def draw(target: DrawTarget) -> None:
        for name, x, how in (
            ("matte", -0.04, {}),
            ("tissue", 0.04, {"tissue": look, **changed}),
        ):
            points = wp.array(wall.points + [x, 0.0, 0.0], dtype=wp.vec3)
            target.log_mesh(name, points, indices, color=color, dynamic=True, **how)

    strip.draw = draw  # type: ignore[method-assign]
    viewer = ViewerNewton([strip], renderer="rtx", headless=True, width=240, height=160)

    checks = ProcessTests(class_name="view_rtx_tissue", results_dir=tmp_path)

    def walls(
        picture: str, light_y: float = 1.0, **how: Any
    ) -> list[NDArray[np.float64]]:
        """The median colors of the matte and the tissue wall in a picture."""
        changed.clear()
        changed.update(how)
        viewer._light_direction = np.array([0.0, light_y, 0.0])
        viewer.run(frames=15)
        viewer.screenshot(tmp_path / picture)
        # The front again, after the other looks, differs in about 200 pixels.
        assert checks.compare_result_to_baseline_image(
            picture,
            per_pixel_absolute_error_tol=10.0,
            max_number_of_pixels_above_tol=400,
            total_absolute_error_tol=float("inf"),
        ), picture
        pixels = viewer.pixels()[70:90, :, :3].astype(float)
        return [
            np.median(pixels[:, middle - 10 : middle + 10], axis=(0, 1))
            for middle in (93, 147)
        ]

    try:
        matte, tissue = walls("front.png")
        matte_behind, tissue_behind = walls("behind.png", -1.0)
        _, clear = walls("translucent.png", opacity=0.3)
        _, tissue_again = walls("front.png")
        _, colored = walls(
            "colored.png",
            scalars=wp.zeros(wall.n_points, dtype=wp.float32),
            colormap="coolwarm",
        )
        # As when the file is rewritten while it is shown.
        _, off = walls("off.png", -1.0, tissue=replace(look, scattering=0.0))
        _, deeper = walls("deeper.png", -1.0, tissue=replace(look, depth_m=0.02))
        _, behind_again = walls("behind.png", -1.0)
    finally:
        viewer.close()
    np.testing.assert_allclose(off, matte_behind, atol=10)
    assert deeper[1] > 1.5 * tissue_behind[1]
    np.testing.assert_allclose(behind_again, tissue_behind, atol=4)
    assert tissue[0] > 2 * max(tissue[1:]) and tissue.sum() > 0.75 * matte.sum()
    assert tissue_behind[0] > 1.2 * matte_behind[0]
    assert tissue_behind[1] > 2 * matte_behind[1]
    assert clear.max() - clear.min() < 50  # mostly the grey background
    np.testing.assert_allclose(tissue_again, tissue, atol=4)
    assert colored[2] > 2 * max(colored[:2])  # the blue end of coolwarm


@pytest.mark.slow
@pytest.mark.skipif(find_spec("ovrtx") is None, reason="needs the view-rtx extra")
def test_rtx_cutting_plane_and_light(tmp_path: Path) -> None:
    """With ViewerRTX the cutting plane removes half the strip and the light moves."""
    strip = _Strip()
    viewer = ViewerNewton([strip], renderer="rtx", headless=True, width=320, height=240)
    try:
        viewer.run(frames=3)
        before = np.asarray(viewer.pixels(), dtype=int)
        viewer.cutting_plane.enabled = True
        viewer.cutting_plane.opacity = 0.0
        viewer.cutting_plane.set_axis("x")
        viewer.run(frames=3)
        cut = np.asarray(viewer.pixels(), dtype=int)
        height, width = cut.shape[:2]
        row = height // 2
        right = (row, width // 2 + width // 8)
        assert abs(cut[right] - before[right]).sum() > 60  # the right half is gone

        # A fixed color, which unlike the colors of values needs light.
        def draw(target: DrawTarget) -> None:
            target.log_mesh(
                "strip",
                strip.points,
                strip.indices,
                color=(0.8, 0.8, 0.8),
                backface_culling=False,
            )

        strip.draw = draw  # type: ignore[method-assign]
        left = (row, width // 2 - width // 8)
        viewer._light_direction = np.array([0.0, -1.0, 0.0])  # from behind
        viewer.run(frames=10)
        dark = np.asarray(viewer.pixels(), dtype=int)
        viewer.place_light()
        viewer.run(frames=10)
        lit = np.asarray(viewer.pixels(), dtype=int)
        assert lit[left][:3].min() > 2 * dark[left][:3].max()
    finally:
        viewer.close()


class _Calls:
    """Stands in for a Newton viewer and keeps the name and color of each call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, object, bool]] = []

    def log_lines(self, name, starts, ends, colors, width=0.01, hidden=False):  # type: ignore[no-untyped-def]
        self.calls.append(("lines", name, colors, hidden))

    def log_arrows(self, name, starts, ends, colors, width=0.01, hidden=False):  # type: ignore[no-untyped-def]
        self.calls.append(("arrows", name, colors, hidden))

    def log_points(self, name, points, radii=None, colors=None, hidden=False):  # type: ignore[no-untyped-def]
        self.calls.append(("points", name, colors, hidden))


def test_rtx_textures_stay_small_with_many_tissues() -> None:
    """Newton tells the looks of one mesh apart by the texture, and meshes by name."""
    target = _NewtonTarget(_Calls(), rtx=True)
    looks = [
        TissueLook(0.5, (0.8, 0.3, 0.2), 0.001 * i, (1.0, 1.0, 1.0), 0.5, 0.5)
        for i in range(1, 101)
    ]
    shapes = {
        target._rtx_color_texture(f"mesh{i}", None, 1.0, look).shape
        for i, look in enumerate(looks)
    }
    assert len(shapes) == 1
    first, second, matte, again = (
        target._rtx_color_texture("mesh0", None, 1.0, look).shape
        for look in (looks[0], looks[1], None, looks[0])
    )
    assert len({first, second, matte}) == 3 and again == first


def test_rtx_draws_segments_with_a_color_each_as_spheres() -> None:
    """ViewerRTX takes seconds to recolor segments, so their colors go to points."""
    ends = wp.zeros(3, dtype=wp.vec3)
    colors = wp.zeros(3, dtype=wp.vec3)
    white = (1.0, 1.0, 1.0)

    viewer = _Calls()
    target = _NewtonTarget(viewer, rtx=True)
    target.log_lines("fixed", ends, ends, white)
    target.log_lines("each", ends, ends, colors)
    target.log_lines("each", ends, ends, None, hidden=True)
    target.log_arrows("tips", ends, ends, colors)
    target.log_arrows("tips", ends, ends, None, hidden=True)
    assert viewer.calls == [
        ("lines", "fixed", white, False),
        ("points", "each", colors, False),
        ("points", "each", None, True),
        ("points", "tips/colors", colors, False),
        ("arrows", "tips", (0.9, 0.9, 0.9), False),
        ("points", "tips/colors", None, True),
        ("arrows", "tips", (0.9, 0.9, 0.9), True),
    ]

    viewer = _Calls()
    target = _NewtonTarget(viewer)  # OpenGL colors each segment itself.
    target.log_lines("each", ends, ends, colors)
    target.log_arrows("tips", ends, ends, colors)
    assert viewer.calls == [
        ("lines", "each", colors, False),
        ("arrows", "tips", colors, False),
    ]


def test_a_layer_with_a_legend_gets_a_scalar_bar() -> None:
    """The saved-flow visualizers give their legend to the window this way."""
    from tests.test_view_visualize_arrays import _Overlay

    class _Legend(_Strip):
        def scalar_bar(self) -> tuple[str, str, tuple[float, float]]:
            return ("speed (m/s)", "turbo", (0.0, 2.0))

    assert _Strip().scalar_bar() is None
    viewer = ViewerNewton([_Legend()], headless=True)
    try:
        imgui = _Overlay()
        viewer._overlays(imgui)
        assert imgui.texts[:2] == ["speed (m/s)", "2"]
    finally:
        viewer.close()


def test_a_flow_and_a_motion_have_a_scalar_bar_each(tmp_path: Path) -> None:
    """Two flows share one, as the panel shows them over one range at a time."""
    from monai_physio import ConvertFieldsToUSD
    from monai_physio.view.process_usd_source import ProcessUSDSource
    from tests.test_view_visualize_arrays import _Overlay

    grid = pv.ImageData(dimensions=(3, 3, 3), spacing=(10.0, 10.0, 10.0))
    path = tmp_path / "fields.usd"
    for name, array, value in (
        ("flow", "velocity_m_s", 2.0),
        ("branch", "velocity_m_s", 1.0),
        ("motion", "displacement_mm", 5.0),
    ):
        grid.point_data.clear()
        grid.point_data[array] = np.tile([value, 0.0, 0.0], (27, 1))
        ConvertFieldsToUSD(name, [grid]).add_to_usd(path)
    source = ProcessUSDSource(path)
    viewer = ViewerNewton(source.layers(), headless=True)
    try:
        imgui = _Overlay()
        viewer._overlays(imgui)
        titles = [text for text in imgui.texts if "(" in text]
        assert titles == ["speed (m/s)", "displacement (mm)"]
        assert imgui.texts[imgui.texts.index("displacement (mm)") + 1] == "5"
    finally:
        viewer.close()
        source.close()


def test_the_plane_goes_through_the_center_of_the_fields_of_two_files(
    tmp_path: Path,
) -> None:
    """Files of fields only, in which the fields have the same path."""
    from monai_physio import ConvertFieldsToUSD
    from monai_physio.view import VisualizeFlowUSD

    layers: list[VisualizeBase] = []
    for index in range(2):
        grid = pv.ImageData(dimensions=(3, 3, 3), spacing=(10.0, 10.0, 10.0))
        grid.origin = (100.0 * index, 0.0, 0.0)
        grid.point_data["velocity_m_s"] = np.tile([1.0, 0.0, 0.0], (27, 1))
        path = tmp_path / f"{index}.usd"
        ConvertFieldsToUSD("flow", [grid]).add_to_usd(path)
        layers.append(VisualizeFlowUSD(path))
    viewer = ViewerNewton(layers, headless=True, width=64, height=64)
    try:
        viewer.cutting_plane.enabled = True
        viewer.frame()
        assert viewer.cutting_plane.center[0] == pytest.approx(0.06)
    finally:
        viewer.close()


def test_the_first_frame_is_cut_through_the_center_of_all_meshes() -> None:
    """The plane is placed from every mesh before any of them is cut."""

    class _Pair(VisualizeBase):
        def __init__(self) -> None:
            super().__init__(np.array([0.0]))
            self.cameras["front"] = Camera((0.0, -5.0, 0.0), 90.0, 0.0)
            self.centers: list[float] = []

        def draw(self, target: DrawTarget) -> None:
            triangle = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], np.float32)
            for name, shift in (("near", 0.0), ("far", 10.0)):
                points = triangle + np.array([shift, 0.0, 0.0], np.float32)
                target.log_mesh(
                    name,
                    wp.array(points, dtype=wp.vec3),
                    wp.array([0, 1, 2], dtype=wp.int32),
                )
                self.centers.append(float(viewer.cutting_plane.center[0]))

    layer = _Pair()
    viewer = ViewerNewton([layer], headless=True, width=64, height=64)
    try:
        viewer.cutting_plane.enabled = True
        viewer.frame()
        # Sent uncut once, then cut with the plane at the center of both.
        assert layer.centers == [0.5, 5.5, 5.5, 5.5]
        assert viewer.cutting_plane.enabled
    finally:
        viewer.close()


@pytest.mark.slow
@pytest.mark.skipif(find_spec("ovrtx") is None, reason="needs the view-rtx extra")
def test_rtx_keeps_fewer_colorings_of_a_mesh_that_grew(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four points fit four colorings in the budget; sixteen points fit two."""
    monkeypatch.setattr(_NewtonTarget, "_RTX_KEPT_POINTS", 16)
    strip = _Strip()
    viewer = ViewerNewton([strip], renderer="rtx", headless=True, width=320, height=240)
    try:
        target = viewer._target

        def show(points: Any, indices: Any, value: float) -> None:
            scalars = wp.full(points.shape[0], value, dtype=wp.float32)

            def draw(target: DrawTarget) -> None:
                target.log_mesh(
                    "strip", points, indices, scalars=scalars, colormap="coolwarm"
                )

            strip.draw = draw  # type: ignore[method-assign]
            viewer.run(frames=2)

        for value in (0.0, 0.3, 0.6, 0.9):
            show(strip.points, strip.indices, value)
        assert len(target._rtx_kept[f"{strip.drawing_name}/strip"]) == 4
        grown = np.tile(strip.points.numpy(), (4, 1))
        show(wp.array(grown, dtype=wp.vec3), strip.indices, 1.0)
        kept = [
            entry[0]
            for entry in target._rtx_kept[f"{strip.drawing_name}/strip"].values()
        ]
        assert (
            len(kept) == 2
            and len(target._rtx_spare[f"{strip.drawing_name}/strip"]) == 2
        )
        # The names given up are used again before a new one.
        show(wp.array(grown, dtype=wp.vec3), strip.indices, 0.0)
        names = [
            entry[0]
            for entry in target._rtx_kept[f"{strip.drawing_name}/strip"].values()
        ]
        assert (
            len(set(names)) == 2
            and len(target._rtx_spare[f"{strip.drawing_name}/strip"]) == 2
        )
        image = np.asarray(viewer.pixels(), dtype=int)
        center = image[image.shape[0] // 2, image.shape[1] // 2, :3]
        assert center[2] > 2 * center[0]
    finally:
        viewer.close()


@pytest.mark.slow
@pytest.mark.skipif(find_spec("ovrtx") is None, reason="needs the view-rtx extra")
def test_rtx_gives_up_its_colorings_when_layers_are_retired() -> None:
    """Colorings of a mesh that is drawn no more are not kept."""
    strip = _Strip()
    viewer = ViewerNewton([strip], renderer="rtx", headless=True, width=320, height=240)
    try:
        target = viewer._target

        def show(name: str, value: float) -> None:
            scalars = wp.full(strip.points.shape[0], value, dtype=wp.float32)

            def draw(target: DrawTarget) -> None:
                target.log_mesh(
                    name,
                    strip.points,
                    strip.indices,
                    scalars=scalars,
                    colormap="coolwarm",
                )

            strip.draw = draw  # type: ignore[method-assign]
            viewer.run(frames=2)

        show("before", 0.0)
        show("before", 1.0)
        assert len(target._rtx_kept[f"{strip.drawing_name}/before"]) == 2
        # What frame() does once the layers of a replaced file are hidden.
        target.release_colorings()
        assert (
            not target._rtx_kept[f"{strip.drawing_name}/before"]
            and not target._rtx_shown
        )
        show("after", 0.0)
        assert len(target._rtx_kept[f"{strip.drawing_name}/after"]) == 1
        image = np.asarray(viewer.pixels(), dtype=int)
        center = image[image.shape[0] // 2, image.shape[1] // 2, :3]
        assert center[2] > 2 * center[0]
        # A mesh that is drawn again uses the names it gave up.
        show("before", 1.0)
        names = [
            entry[0]
            for entry in target._rtx_kept[f"{strip.drawing_name}/before"].values()
        ]
        assert names == [f"colors1{strip.drawing_name}/before"]
        assert target._rtx_spare[f"{strip.drawing_name}/before"] == [
            f"colors0{strip.drawing_name}/before"
        ]
    finally:
        viewer.close()


@pytest.mark.parametrize("cut", [False, True])
def test_a_mesh_without_triangles_is_drawn_as_nothing(cut: bool) -> None:
    """A time sample of a USD mesh may be empty; the mesh shows again after."""
    strip = _Strip()
    full = (strip.points, strip.indices, strip.scalars)
    none = (
        wp.empty(0, dtype=wp.vec3),
        wp.empty(0, dtype=wp.int32),
        wp.empty(0, dtype=wp.float32),
    )
    viewer = ViewerNewton([strip], headless=True, width=160, height=120)
    try:
        viewer.cutting_plane.enabled = cut
        # Cut along y, the strip is whole whichever side is removed.
        viewer.cutting_plane.set_axis("y")
        viewer.cutting_plane.offset = 1.0
        # Its rectangle shows once a mesh gave the scene a size: hide it.
        viewer.cutting_plane.opacity = 0.0
        seen = []
        for points, indices, scalars in (none, full, none):

            def draw(
                target: DrawTarget,
                points: Any = points,
                indices: Any = indices,
                scalars: Any = scalars,
            ) -> None:
                target.log_mesh(
                    "strip", points, indices, scalars=scalars, colormap="coolwarm"
                )

            strip.draw = draw  # type: ignore[method-assign]
            viewer.run(frames=2)
            seen.append(np.asarray(viewer.pixels(), dtype=int)[..., :3])
        before, shown, after = seen
        assert np.abs(shown - before).max() > 50
        np.testing.assert_array_equal(after, before)
    finally:
        viewer.close()


def test_texture_coordinates_are_given_up_when_layers_are_retired() -> None:
    """Those of a mesh that is drawn no more do not stay on the GPU."""
    strip = _Strip()
    viewer = ViewerNewton([strip], headless=True, width=64, height=48)
    try:
        viewer.run(frames=1)
        target = viewer._target
        assert list(target._uvs) == [f"{strip.drawing_name}/strip"]
        shown = np.asarray(viewer.pixels(), dtype=int)
        target.release_colorings()
        assert not target._uvs
        # A mesh that is still drawn gets new ones and looks the same.
        viewer.run(frames=1)
        assert list(target._uvs) == [f"{strip.drawing_name}/strip"]
        np.testing.assert_array_equal(np.asarray(viewer.pixels(), dtype=int), shown)
    finally:
        viewer.close()


def _write_triangle(
    path: Path, left: float, frames: tuple[bool, ...], speed: bool = False
) -> None:
    """Write a red triangle ``/wall``, which has points in some frames only.

    With ``speed``, it has per-vertex values ``physio:speed_m_s`` in every frame.
    """
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    mesh = UsdGeom.Mesh.Define(stage, "/wall")
    mesh.CreateDoubleSidedAttr(True)
    mesh.GetDisplayColorAttr().Set([(1.0, 0.0, 0.0)])
    mesh.GetFaceVertexCountsAttr().Set([3])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    corners = [(left, 0, -0.5), (left + 1, 0, -0.5), (left + 0.5, 0, 0.5)]
    for frame, shown in enumerate(frames):
        mesh.GetPointsAttr().Set(corners if shown else [], frame)
    if speed:
        values = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "physio:speed_m_s", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
        )
        for frame in range(len(frames)):
            values.Set([0.0, 0.5, 1.0], frame)
    stage.GetRootLayer().Save()


def _reds(viewer: ViewerNewton) -> tuple[int, int]:
    """Number of red pixels in the left and in the right half of the view."""
    image = np.asarray(viewer.pixels(), dtype=int)
    red = image[..., 0] > 2 * np.maximum(image[..., 1], image[..., 2])
    half = image.shape[1] // 2
    return int(red[:, :half].sum()), int(red[:, half:].sum())


@pytest.mark.parametrize("renderer", _RENDERERS)
def test_two_files_with_the_same_prim_paths_are_both_drawn(
    tmp_path: Path, renderer: str
) -> None:
    from monai_physio.view.visualize_usd import VisualizeUSD

    _write_triangle(tmp_path / "left.usda", -1.2, (True,))
    _write_triangle(tmp_path / "right.usda", 0.2, (True,))
    left = VisualizeUSD(tmp_path / "left.usda")
    right = VisualizeUSD(tmp_path / "right.usda")
    viewer = ViewerNewton(
        [_Empty(), left, right], renderer=renderer, headless=True, width=320, height=240
    )
    try:
        viewer.run(frames=3)
        assert min(_reds(viewer)) > 100
        # Hiding the surface of one file leaves that of the other.
        left.set_visible(False)
        viewer.run(frames=3)
        reds = _reds(viewer)
        assert reds[0] == 0 and reds[1] > 100
    finally:
        viewer.close()


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("renderer", _RENDERERS)
def test_a_file_that_starts_empty_appears_when_it_has_points(
    tmp_path: Path, renderer: str, cut: bool
) -> None:
    """With the plane along x, the cut removes the right half."""
    from monai_physio.view.visualize_usd import VisualizeUSD

    _write_triangle(tmp_path / "late.usda", -0.5, (False, True))
    layer = VisualizeUSD(tmp_path / "late.usda")
    viewer = ViewerNewton(
        [layer], renderer=renderer, headless=True, width=320, height=240
    )
    try:
        viewer.cutting_plane.enabled = cut
        viewer.cutting_plane.opacity = 0.0
        viewer.run(frames=2)
        assert _reds(viewer) == (0, 0)
        viewer.set_time(1.0)
        # ViewerRTX blends a few frames: wait until the uncut one is gone.
        viewer.run(frames=10)
        shown = sorted(_reds(viewer))
        assert shown[1] > 100 and (shown[0] < 10 if cut else shown[0] > 100)
    finally:
        viewer.close()


@pytest.mark.parametrize("renderer", _RENDERERS)
def test_a_mesh_with_values_and_no_points_is_cut_without_error(
    tmp_path: Path, renderer: str
) -> None:
    """A mesh may lose its points in a frame but keep its per-point values."""
    from monai_physio.view.visualize_usd import VisualizeUSD

    _write_triangle(tmp_path / "gone.usda", -0.5, (True, False, False), speed=True)
    layer = VisualizeUSD(tmp_path / "gone.usda")
    layer.set_field("speed_m_s")
    layer.set_colormap("Reds")
    viewer = ViewerNewton(
        [layer], renderer=renderer, headless=True, width=320, height=240
    )
    try:
        viewer.cutting_plane.enabled = True
        viewer.cutting_plane.opacity = 0.0
        viewer.run(frames=10)
        assert sorted(_reds(viewer))[1] > 100
        viewer.set_time(1.0)
        viewer.run(frames=10)
        assert _reds(viewer) == (0, 0)
        # The buffers that the cut kept are used again.
        viewer.set_time(0.0)
        viewer.run(frames=10)
        assert sorted(_reds(viewer))[1] > 100
    finally:
        viewer.close()


@pytest.mark.parametrize("renderer", _RENDERERS)
def test_a_removed_surface_keeps_nothing_and_can_be_sent_again(renderer: str) -> None:
    """A program may send surfaces under new names for as long as it runs."""
    from monai_physio.view import VisualizeArrays

    layer = VisualizeArrays()
    corners = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], np.float32)

    def send(name: str) -> None:
        layer.set_surface(
            name,
            corners,
            [[0, 1, 2], [0, 2, 3]],
            scalars=np.ones(4),
            colormap="coolwarm",
            limits=(0.0, 1.0),
        )

    send("a")
    viewer = ViewerNewton(
        [layer], renderer=renderer, headless=True, width=160, height=120
    )
    try:
        viewer.cutting_plane.enabled = True
        # Cut along y, the square is whole whichever side is removed.
        viewer.cutting_plane.set_axis("y")
        viewer.cutting_plane.offset = 1.0
        viewer.cutting_plane.opacity = 0.0
        # ViewerRTX blends a few frames after a change.
        viewer.run(frames=10)
        shown = sum(_reds(viewer))
        assert shown > 500
        target, name = viewer._target, f"{layer.drawing_name}/a"
        assert name in target._uvs
        layer.remove("a")
        viewer.run(frames=10)
        assert sum(_reds(viewer)) == 0
        assert name not in target._uvs and not viewer.cutting_plane._buffers
        assert not target._rtx_shown and not any(target._rtx_kept.values())
        if renderer == "gl":
            assert viewer.viewer.objects[viewer.viewer._qualify(name)].num_points == 3
        send("a")
        viewer.run(frames=10)
        assert sum(_reds(viewer)) == pytest.approx(shown, rel=0.02)
    finally:
        viewer.close()
