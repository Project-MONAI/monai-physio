"""Tests of VisualizeFlowUSD on a small tetrahedral stage written by the test."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any, Union

import numpy as np
import pytest
import pyvista as pv
import warp as wp
from matplotlib import colormaps
from pxr import Sdf, Usd, UsdGeom, Vt

from monai_physio import ConvertFieldsToUSD
from monai_physio.view.visualize_base import Camera
from monai_physio.view.visualize_flow_usd import VisualizeFlowUSD
from monai_physio.view.visualize_usd import VisualizeUSD

pytestmark = pytest.mark.requires_gpu

PRIM = "/World/flow"
NAME = f"flow{PRIM}"
#: The six tetrahedra around the diagonal of a box with these corner indices.
_TETRAHEDRA = [
    [0, 1, 3, 7],
    [0, 1, 5, 7],
    [0, 2, 3, 7],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 6, 7],
]


def write_flow_stage(
    path: Path, up_axis: str = "Z", meters_per_unit: float = 1.0
) -> Path:
    """Write a box of tetrahedra with a uniform velocity at two frames.

    In world space (Z up, metres) the box spans 1 x 0.2 x 0.2 m from the
    origin and the velocity is 0.5 m/s along +x at time code 0 and 1 m/s at
    time code 1. With ``up_axis`` Y the file stores the same scene in Y-up
    axes; ``meters_per_unit`` scales its points.
    """
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetTimeCodesPerSecond(10.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(1)
    UsdGeom.SetStageUpAxis(stage, up_axis)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    world = np.array(
        [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 0.2) for z in (0.0, 0.2)]
    )
    direction = np.array([1.0, 0.0, 0.0])

    def stored(vectors: Any) -> Any:
        # World (x, y, z), Z up, is stage (x, z, -y) with Y up.
        vectors = np.atleast_2d(vectors)
        if up_axis == "Y":
            vectors = np.stack([vectors[:, 0], vectors[:, 2], -vectors[:, 1]], axis=1)
        return vectors.astype(np.float32)

    mesh = UsdGeom.TetMesh.Define(stage, PRIM)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(stored(world) / meters_per_unit))
    mesh.GetTetVertexIndicesAttr().Set(
        Vt.Vec4iArray.FromNumpy(np.array(_TETRAHEDRA, np.int32))
    )
    velocity = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "physio:velocity_m_s",
        Sdf.ValueTypeNames.Vector3fArray,
        UsdGeom.Tokens.vertex,
    )
    for frame, speed in enumerate((0.5, 1.0)):
        velocity.Set(
            Vt.Vec3fArray.FromNumpy(np.repeat(stored(speed * direction), 8, axis=0)),
            Usd.TimeCode(frame),
        )
    stage.GetRootLayer().Save()
    return path


@pytest.fixture
def flow(tmp_path: Path) -> VisualizeFlowUSD:
    return VisualizeFlowUSD(write_flow_stage(tmp_path / "flow.usda"))


class _Recorder:
    """A DrawTarget that keeps the arrays of each call as numpy arrays."""

    def __init__(self) -> None:
        self.calls: dict[str, dict[str, Any]] = {}

    def _keep(self, name: str, hidden: bool, **arrays: Any) -> None:
        self.calls[name] = {"hidden": hidden} | {
            key: value.numpy() if isinstance(value, wp.array) else value
            for key, value in arrays.items()
        }

    def log_points(
        self,
        name: str,
        points: Any,
        radii: Any = None,
        colors: Any = None,
        hidden: bool = False,
    ) -> None:
        self._keep(name, hidden, points=points, radii=radii, colors=colors)

    def log_lines(
        self,
        name: str,
        starts: Any,
        ends: Any,
        colors: Any,
        width: float = 0.01,
        hidden: bool = False,
    ) -> None:
        self._keep(name, hidden, starts=starts, ends=ends, colors=colors)

    log_arrows = log_lines

    def log_mesh(
        self,
        name: str,
        points: Any,
        indices: Any,
        *,
        hidden: bool = False,
        **options: Any,
    ) -> None:
        self._keep(name, hidden, points=points, indices=indices, **options)


def _draw(flow: VisualizeFlowUSD) -> dict[str, dict[str, Any]]:
    recorder = _Recorder()
    flow.draw(recorder)  # type: ignore[arg-type]
    return recorder.calls


def test_only_tetrahedra_with_a_vertex_velocity_are_flows(tmp_path: Path) -> None:
    path = write_flow_stage(tmp_path / "flow.usda")
    assert VisualizeFlowUSD.flow_prims(path) == [PRIM]
    with pytest.raises(ValueError, match="is not one of"):
        VisualizeFlowUSD(path, "/World/other")
    stage = Usd.Stage.Open(str(path))
    stage.GetPrimAtPath(PRIM).RemoveProperty("primvars:physio:velocity_m_s")
    plain = tmp_path / "plain.usda"
    stage.GetRootLayer().Export(str(plain))
    assert VisualizeFlowUSD.flow_prims(plain) == []
    with pytest.raises(ValueError, match="No tetrahedral mesh or grid with"):
        VisualizeFlowUSD(plain)
    with pytest.raises(FileNotFoundError):
        VisualizeFlowUSD.flow_prims(tmp_path / "missing.usda")


def test_time_axis_speed_range_and_settings(flow: VisualizeFlowUSD) -> None:
    """Frames follow the time samples; the speed range is fixed over them."""
    np.testing.assert_allclose(flow.times, [0.0, 0.1])
    assert (flow.mode, flow.seeding) == ("particles", "whole lumen")
    flow.set_mode("none")
    assert _draw(flow) == {}
    assert flow.speed_limits() == pytest.approx((0.0, 1.0))
    assert flow.field_limits("speed", np.arange(2)) == flow.speed_limits()
    flow.set_speed_limit(2.0)
    assert flow.speed_limits() == (0.0, 2.0)
    flow.set_speed_limit(None)
    assert flow.speed_limits() == pytest.approx((0.0, 1.0))
    for call in (
        lambda: flow.set_mode("smoke"),
        lambda: flow.set_seeding("random"),
        lambda: flow.set_colormap("no such map"),
        lambda: flow.set_speed_limit(0.0),
        lambda: flow.set_streamlines(0, 0.1),
        lambda: flow.set_arrows(10, 0.0),
        lambda: flow.set_particles(0),
        lambda: flow.set_particles(10, step_s=0.0),
    ):
        with pytest.raises(ValueError):
            call()


def test_streamlines_of_a_uniform_field_are_straight(flow: VisualizeFlowUSD) -> None:
    """Every segment points along +x and has the color of the speed."""
    flow.set_mode("streamlines")
    flow.set_streamlines(20, 0.3)
    lines = _draw(flow)[f"{NAME}/streamlines"]
    step = 0.5 * flow.tracers.spacing
    assert len(lines["starts"]) == 20 * int(0.3 / step)
    delta = lines["ends"] - lines["starts"]
    moving = np.linalg.norm(delta, axis=1) > 0
    assert moving.sum() > 20
    np.testing.assert_allclose(
        delta[moving], [[step, 0.0, 0.0]] * moving.sum(), atol=1e-6
    )
    # 0.5 m/s in a range of 0 to 1 m/s is the middle of the colormap.
    np.testing.assert_allclose(
        lines["colors"][moving], [colormaps["turbo"](0.5)[:3]] * moving.sum(), atol=0.02
    )
    flow.set_colormap("gray")
    flow.set_speed_limit(2.0)
    colors = _draw(flow)[f"{NAME}/streamlines"]["colors"][moving]
    np.testing.assert_allclose(colors, 0.25, atol=0.01)


def test_seeds_lie_on_the_plane_or_fill_the_lumen(flow: VisualizeFlowUSD) -> None:
    """Arrows start at the seeds and are the velocity times the scale."""
    flow.set_mode("arrows")
    flow.set_arrows(200, 0.1)
    arrows = _draw(flow)[f"{NAME}/arrows"]
    assert len(arrows["starts"]) == 200
    assert arrows["starts"][:, 0].std() > 0.1  # The default: the whole lumen.
    np.testing.assert_allclose(
        arrows["ends"] - arrows["starts"], [[0.05, 0.0, 0.0]] * 200, atol=1e-6
    )
    origin, normal = np.array([0.4, 0.0, 0.0]), np.array([0.6, 0.8, 0.0])
    flow.set_seeding("cutting plane")
    flow.set_seed_plane(origin, normal)
    starts = _draw(flow)[f"{NAME}/arrows"]["starts"]
    np.testing.assert_allclose((starts - origin) @ normal, 0.0, atol=1e-6)
    # The seeds stay in the box, up to the half grid spacing they were moved.
    reach = flow.tracers.spacing
    assert starts.min() > -reach and starts[:, 1:].max() < 0.2 + reach
    # A plane that misses the lumen gives no seeds: the arrows are hidden.
    flow.set_seed_plane(np.array([5.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    assert _draw(flow)[f"{NAME}/arrows"]["hidden"]
    assert _draw(flow) == {}
    flow.set_seeding("whole lumen")
    assert _draw(flow)[f"{NAME}/arrows"]["starts"][:, 0].std() > 0.1
    flow.set_seeding("cutting plane")
    flow.set_seed_plane(None)
    assert _draw(flow)[f"{NAME}/arrows"]["starts"][:, 0].std() > 0.1
    # The next frame is twice as fast.
    flow.set_time(1)
    arrows = _draw(flow)[f"{NAME}/arrows"]
    np.testing.assert_allclose(
        arrows["ends"] - arrows["starts"], [[0.1, 0.0, 0.0]] * 200, atol=1e-6
    )


def test_particles_move_a_step_per_draw_and_keep_their_trail(
    flow: VisualizeFlowUSD,
) -> None:
    flow.set_seeding("cutting plane")
    flow.set_seed_plane(np.array([0.1, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    flow.set_particles(50, step_s=0.02, trail_length=4, radius_m=0.003)
    flow.particle_life = 10**9  # No particle re-enters at a seed by chance.
    for draws in range(1, 6):
        calls = _draw(flow)
        points = calls[f"{NAME}/particles"]
        assert points["radii"] == 0.003
        # 0.5 m/s for 0.02 s is 0.01 m per draw, from the plane at x = 0.1.
        np.testing.assert_allclose(
            points["points"][:, 0], 0.1 + 0.01 * draws, atol=1e-5
        )
        trails = calls[f"{NAME}/trails"]
        assert len(trails["starts"]) == 50 * 3
        lengths = np.linalg.norm(trails["starts"] - trails["ends"], axis=1)
        np.testing.assert_allclose(lengths.sum(), 50 * 0.01 * min(draws, 3), rtol=1e-3)
    flow.set_particles(50, trail_length=0)
    calls = _draw(flow)
    assert calls[f"{NAME}/trails"]["hidden"]
    assert not calls[f"{NAME}/particles"]["hidden"]
    flow.set_mode("none")
    assert _draw(flow)[f"{NAME}/particles"]["hidden"]
    assert _draw(flow) == {}


def test_the_cut_face_shows_the_field_on_the_plane(tmp_path: Path) -> None:
    """The triangles tile the section, with the linear field of the mesh."""
    path = write_flow_stage(tmp_path / "flow.usda")
    stage = Usd.Stage.Open(str(path))
    mesh = UsdGeom.TetMesh(stage.GetPrimAtPath(PRIM))
    x, y, _ = np.asarray(mesh.GetPointsAttr().Get()).T
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "physio:pressure_pa", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
    ).Set(Vt.FloatArray.FromNumpy((100.0 * x - 50.0 * y).astype(np.float32)))
    stage.GetRootLayer().Save()
    flow = VisualizeFlowUSD(path)
    flow.set_mode("none")
    assert flow.cut_fields == ["pressure_pa", "velocity_m_s"]
    with pytest.raises(ValueError, match="cut_face must be one of"):
        flow.set_cut_face("stress")
    flow.set_cut_face("pressure_pa")
    assert flow.shown and not flow.shows_speed
    assert _draw(flow) == {}, "Without a plane there is no face"
    origin, normal = np.array([0.4, 0.1, 0.1]), np.array([0.8, 0.6, 0.0])
    flow.set_seed_plane(origin, normal)
    # The values at the vertices are from -10 to 100.
    assert flow.cut_limits() == pytest.approx((-10.0, 100.0))
    face = _draw(flow)[f"{NAME}/cut"]
    assert face["on_plane"] and not face["hidden"] and flow.cut_drawn
    points = face["points"]
    np.testing.assert_allclose((points - origin) @ normal, 0.0, atol=1e-6)
    corners = points[face["indices"]].reshape(-1, 3, 3)
    areas = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    # The plane leaves the 0.2 x 0.2 m section of the box at an angle.
    assert areas.sum() / 2 == pytest.approx(0.2 * 0.2 / 0.8, rel=1e-5)
    expected = 100.0 * points[:, 0] - 50.0 * points[:, 1]
    np.testing.assert_allclose(110.0 * face["scalars"] - 10.0, expected, atol=1e-3)
    # The range and colors of a surface that shows the field are taken over.
    flow.cut_look = ("gray", (0.0, 200.0))
    face = _draw(flow)[f"{NAME}/cut"]
    assert face["colormap"] == "gray"
    np.testing.assert_allclose(200.0 * face["scalars"], expected, atol=1e-3)
    # A vector field shows its length: 0.5 m/s, then 1 m/s.
    flow.set_cut_face("velocity_m_s")
    for frame, speed in enumerate((0.5, 1.0)):
        flow.set_time(frame)
        face = _draw(flow)[f"{NAME}/cut"]
        np.testing.assert_allclose(face["scalars"], speed, atol=1e-5)
        assert face["colormap"] == "turbo"
    # A plane beside the mesh cuts no face.
    flow.set_seed_plane(np.array([5.0, 0.0, 0.0]), normal)
    assert len(_draw(flow)[f"{NAME}/cut"]["points"]) == 0 and not flow.cut_drawn
    flow.set_seed_plane(origin, normal)  # type: ignore[unreachable]
    _draw(flow)
    flow.set_cut_face("")
    assert _draw(flow)[f"{NAME}/cut"]["hidden"]
    assert _draw(flow) == {}


def test_a_y_up_stage_in_centimetres_gives_the_same_flow(tmp_path: Path) -> None:
    """Points are scaled and turned to Z up; the velocity is only turned."""
    path = write_flow_stage(tmp_path / "y_up.usda", up_axis="Y", meters_per_unit=0.01)
    flow = VisualizeFlowUSD(path)
    lower, upper = flow.bounds()
    np.testing.assert_allclose(lower, [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(upper, [1.0, 0.2, 0.2], atol=1e-6)
    flow.set_mode("arrows")
    flow.set_arrows(50, 0.1)
    arrows = _draw(flow)[f"{NAME}/arrows"]
    np.testing.assert_allclose(
        arrows["ends"] - arrows["starts"], [[0.05, 0.0, 0.0]] * 50, atol=1e-6
    )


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
def test_the_viewer_draws_each_flow_mode_inside_the_surface(
    renderer: str, tmp_path: Path
) -> None:
    """A shown flow changes the image, dims or hides the surface around it and
    takes its seed plane from the cutting plane."""
    pytest.importorskip("newton")
    from monai_physio.view.viewer_newton import ViewerNewton

    path = write_flow_stage(tmp_path / "flow.usda")

    def render(mode: str) -> tuple[Any, VisualizeUSD, VisualizeFlowUSD]:
        surface, flow = VisualizeUSD(path), VisualizeFlowUSD(path)
        flow.set_mode(mode)
        flow.set_arrows(300, 0.1)
        viewer = ViewerNewton(
            [surface, flow], renderer=renderer, headless=True, width=200, height=150
        )
        try:
            viewer.cutting_plane.enabled = mode == "arrows"
            viewer.run(frames=4)
            return viewer.pixels()[..., :3].astype(int), surface, flow
        finally:
            viewer.close()

    plain, surface, flow = render("none")
    assert surface.shown_opacity() == 1.0
    for mode in ("streamlines", "arrows", "particles"):
        pixels, surface, flow = render(mode)
        assert surface.shown_opacity() == 0.3
        # The plane places the seeds whether or not it cuts the surfaces.
        assert flow.seed_plane is not None
        assert np.abs(pixels - plain).max(axis=2).astype(bool).mean() > 0.01, mode


@pytest.mark.parametrize("renderer", _RENDERERS)
def test_the_viewer_draws_the_cut_face_in_place_of_the_plane(
    renderer: str, tmp_path: Path
) -> None:
    """The face closes the cut and is not cut itself; it follows the plane."""
    pytest.importorskip("newton")
    from monai_physio.view import Camera
    from monai_physio.view.viewer_newton import ViewerNewton

    path = write_flow_stage(tmp_path / "flow.usda")
    surface, flow = VisualizeUSD(path), VisualizeFlowUSD(path)
    flow.set_mode("none")
    flow.set_colormap("gray_r")
    # Look along -x at the end of the box.
    surface.cameras = {"end": Camera((2.0, 0.1, 0.1), 180.0, 0.0, (0.5, 0.1, 0.1))}
    viewer = ViewerNewton(
        [surface, flow], renderer=renderer, headless=True, width=200, height=150
    )
    try:
        viewer.set_playing(False)
        viewer.set_time(0.1)
        viewer.cutting_plane.enabled = True
        viewer.run(frames=2)
        middle = np.s_[70:80, 95:105, :3]
        opened = viewer.pixels()[middle].astype(int)
        flow.set_cut_face("velocity_m_s")
        viewer.run(frames=2)
        closed = viewer.pixels()[middle].astype(int)
        assert flow.cut_drawn
        # The speed is at the upper end of the range, which is black.
        assert closed.max() < opened.min()
        assert closed.std(axis=(0, 1)).max() < 3, "The face must not flicker"
    finally:
        viewer.close()


def test_the_command_shows_a_flow_or_says_that_the_file_has_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("newton")
    from monai_physio.cli.view import main

    path = write_flow_stage(tmp_path / "flow.usda")
    image = tmp_path / "flow.png"
    arguments = ["--flow", "streamlines", "--screenshot", str(image)]
    monkeypatch.setattr("sys.argv", ["monai-physio-view", str(path), *arguments])
    assert main() == 0
    assert image.is_file()

    stage = Usd.Stage.Open(str(path))
    stage.GetPrimAtPath(PRIM).RemoveProperty("primvars:physio:velocity_m_s")
    plain = tmp_path / "plain.usda"
    stage.GetRootLayer().Export(str(plain))
    monkeypatch.setattr("sys.argv", ["monai-physio-view", str(plain), *arguments])
    assert main() == 1
    assert "has no field that is shown as" in capsys.readouterr().err
    # Asking for no flow is fine for a file that has none.
    none = ["--flow", "none", "--screenshot", str(image)]
    monkeypatch.setattr("sys.argv", ["monai-physio-view", str(plain), *none])
    assert main() == 0


def test_the_frames_are_those_of_the_points_and_of_an_indexed_velocity(
    tmp_path: Path,
) -> None:
    """The points have a frame the velocity lacks, and the velocity is one
    value that every point refers to."""
    path = write_flow_stage(tmp_path / "flow.usda")
    stage = Usd.Stage.Open(str(path))
    prim = stage.GetPrimAtPath(PRIM)
    points = UsdGeom.PointBased(prim).GetPointsAttr()
    points.Set(points.Get(), Usd.TimeCode(2))
    velocity = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:velocity_m_s")
    for frame, speed in enumerate((0.5, 1.0)):
        one = np.array([[speed, 0.0, 0.0]], np.float32)
        velocity.Set(Vt.Vec3fArray.FromNumpy(one), Usd.TimeCode(frame))
    velocity.SetIndices(Vt.IntArray([0] * 8))
    stage.GetRootLayer().Save()
    del stage
    flow = VisualizeFlowUSD(path)
    np.testing.assert_allclose(flow.times, [0.0, 0.1, 0.2])
    flow.set_mode("arrows")
    flow.set_arrows(50, 0.1)
    flow.set_time(2)
    arrows = _draw(flow)[f"{NAME}/arrows"]
    np.testing.assert_allclose(
        arrows["ends"] - arrows["starts"], [[0.1, 0.0, 0.0]] * 50, atol=1e-6
    )


def test_a_reloaded_file_keeps_how_its_flow_and_surfaces_were_drawn(
    tmp_path: Path,
) -> None:
    pytest.importorskip("newton")
    from monai_physio.view.process_usd_source import ProcessUSDSource
    from monai_physio.view.viewer_newton import ViewerNewton

    path = write_flow_stage(tmp_path / "flow.usda")
    source = ProcessUSDSource(path)
    viewer = ViewerNewton(source.layers(), headless=True, width=64, height=64)
    try:
        surface, flow = viewer.layers
        assert isinstance(surface, VisualizeUSD)
        assert isinstance(flow, VisualizeFlowUSD)
        assert surface.shown_opacity() == 0.3
        surface.set_opacity(0.8)
        flow.set_mode("arrows")
        flow.set_colormap("viridis")
        flow.set_speed_limit(2.0)
        flow.set_arrows(40, 0.2)
        viewer.open_usd(source)
        surface, flow = viewer.layers
        assert isinstance(surface, VisualizeUSD)
        assert isinstance(flow, VisualizeFlowUSD)
        assert surface.shown_opacity() == 0.8
        assert (flow.mode, flow.colormap) == ("arrows", "viridis")
        assert flow.speed_limits() == (0.0, 2.0)
        assert (flow.arrow_count, flow.arrow_scale_s) == (40, 0.2)
    finally:
        viewer.close()


def test_new_surfaces_of_another_flow_file_show_the_flow_inside(
    tmp_path: Path,
) -> None:
    """Surfaces that were shown before keep the opacity they had."""
    pytest.importorskip("newton")
    from monai_physio.view.process_usd_source import ProcessUSDSource
    from monai_physio.view.viewer_newton import ViewerNewton

    first = write_flow_stage(tmp_path / "first.usda")
    second = write_flow_stage(tmp_path / "second.usda")
    stage = Usd.Stage.Open(str(second))
    wall = UsdGeom.Mesh.Define(stage, "/World/wall")
    wall.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 0.2, 0)])
    wall.GetFaceVertexCountsAttr().Set([3])
    wall.GetFaceVertexIndicesAttr().Set([0, 1, 2])
    stage.GetRootLayer().Save()
    source = ProcessUSDSource(first)
    viewer = ViewerNewton(source.layers(), headless=True, width=64, height=64)
    try:
        surface = viewer.layers[0]
        assert isinstance(surface, VisualizeUSD)
        surface.set_opacity(0.8)
        viewer.open_usd(source)
        viewer.open_usd(ProcessUSDSource(second))
        surface = viewer.layers[0]
        assert isinstance(surface, VisualizeUSD)
        assert surface.shown_opacity(PRIM) == 0.8
        assert surface.shown_opacity("/World/wall") == 0.3
    finally:
        viewer.close()


def test_another_way_of_showing_the_flow_keeps_the_chosen_opacity(
    tmp_path: Path,
) -> None:
    """Only turning the flow on or off sets the opacity of the surfaces."""
    pytest.importorskip("newton")
    from monai_physio.view.viewer_newton import ViewerNewton

    path = write_flow_stage(tmp_path / "flow.usda")
    surface, flow = VisualizeUSD(path), VisualizeFlowUSD(path)
    flow.set_mode("particles")
    viewer = ViewerNewton([surface, flow], headless=True, width=64, height=64)
    try:
        assert surface.shown_opacity() == 0.3
        surface.set_opacity(0.0)
        viewer.command({"command": "flow", "mode": "arrows"})
        assert (flow.mode, surface.shown_opacity()) == ("arrows", 0.0)
        viewer.command({"command": "flow", "mode": "none"})
        assert surface.shown_opacity() == 1.0
        viewer.command({"command": "flow", "mode": "streamlines"})
        assert surface.shown_opacity() == 0.3
    finally:
        viewer.close()


@pytest.mark.parametrize("corners_change", [True, False])
def test_a_flow_that_starts_empty_is_shown_from_its_first_points(
    tmp_path: Path, corners_change: bool
) -> None:
    """The first frame has no mesh: nothing is drawn there, and the flow after."""
    path = write_flow_stage(tmp_path / "flow.usda")
    stage = Usd.Stage.Open(str(path))
    mesh = UsdGeom.TetMesh(stage.GetPrimAtPath(PRIM))
    velocity = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("physio:velocity_m_s")
    points, corners = mesh.GetPointsAttr(), mesh.GetTetVertexIndicesAttr()
    whole, tetrahedra = points.Get(), corners.Get()
    points.Clear()
    points.Set(Vt.Vec3fArray(), 0)
    points.Set(whole, 1)
    if corners_change:
        corners.Clear()
        corners.Set(Vt.Vec4iArray(), 0)
        corners.Set(tetrahedra, 1)
    velocity.Set(Vt.Vec3fArray(), 0)
    stage.GetRootLayer().Save()

    flow = VisualizeFlowUSD(path)
    np.testing.assert_allclose(flow.bounds()[1], [1.0, 0.2, 0.2], atol=1e-6)
    assert flow.speed_limits() == pytest.approx((0.0, 1.0))
    assert _draw(flow) == {}
    flow.set_cut_face("velocity_m_s")
    flow.set_seed_plane(np.array([0.5, 0.1, 0.1]), np.array([1.0, 0.0, 0.0]))
    assert len(_draw(flow)[f"{NAME}/cut"]["points"]) == 0
    flow.set_time(1)
    assert len(_draw(flow)[f"{NAME}/cut"]["points"]) > 0
    flow.set_cut_face("")
    flow.set_time(0)
    _draw(flow)
    flow.set_time(1)
    assert not _draw(flow)[f"{NAME}/particles"]["hidden"]
    flow.set_time(0)
    assert _draw(flow)[f"{NAME}/particles"]["hidden"]

    # The surface of the tetrahedra appears with them.
    surface = VisualizeUSD(path)
    surface.set_time(1)
    np.testing.assert_allclose(surface.bounds()[1], [1.0, 0.2, 0.2], atol=1e-6)
    assert [len(mesh.triangles) for mesh in surface.meshes] == [36]


def test_a_flow_appears_with_its_tetrahedra(tmp_path: Path) -> None:
    """The points and the velocity are there from the first frame on."""
    path = write_flow_stage(tmp_path / "flow.usda")
    stage = Usd.Stage.Open(str(path))
    corners = UsdGeom.TetMesh(stage.GetPrimAtPath(PRIM)).GetTetVertexIndicesAttr()
    tetrahedra = corners.Get()
    corners.Clear()
    corners.Set(Vt.Vec4iArray(), 0)
    corners.Set(tetrahedra, 1)
    stage.GetRootLayer().Save()
    flow = VisualizeFlowUSD(path)
    assert _draw(flow) == {}
    flow.set_time(1)
    assert not _draw(flow)[f"{NAME}/particles"]["hidden"]
    flow.set_time(0)
    assert _draw(flow)[f"{NAME}/particles"]["hidden"]
    flow.set_time(1)
    assert not _draw(flow)[f"{NAME}/particles"]["hidden"]


def _write_speeds(path: Path, speed: float) -> Path:
    """Write the flow stage with one speed [m/s] along +x at both frames."""
    stage = Usd.Stage.Open(str(write_flow_stage(path)))
    primvars = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(PRIM))
    velocity = primvars.GetPrimvar("physio:velocity_m_s")
    for frame in range(2):
        velocity.Set(Vt.Vec3fArray([(speed, 0.0, 0.0)] * 8), Usd.TimeCode(frame))
    stage.GetRootLayer().Save()
    return path


def test_a_file_that_replaces_a_resting_flow_keeps_only_chosen_settings(
    tmp_path: Path,
) -> None:
    """The step and the arrow length follow the speeds of the file shown."""
    resting = VisualizeFlowUSD(_write_speeds(tmp_path / "rest.usda", 0.0))
    path = _write_speeds(tmp_path / "moving.usda", 1.0)
    fresh, moving = VisualizeFlowUSD(path), VisualizeFlowUSD(path)
    # The panel sends every setting, in single precision, when one is moved.
    resting.set_particles(
        700,
        float(np.float32(resting.particle_step_s)),
        3,
        float(np.float32(resting.particle_radius_m)),
    )
    moving.adopt(resting)
    assert (moving.particle_count, moving.trail_length) == (700, 3)
    assert moving.particle_step_s == fresh.particle_step_s
    assert moving.arrow_scale_s == fresh.arrow_scale_s
    assert moving.particle_radius_m == fresh.particle_radius_m
    # Chosen settings are kept, also over a second replacement.
    moving.set_particles(700, 0.004)
    moving.set_arrows(50, 0.02)
    moving.set_streamlines(20, 0.1)
    for _ in range(2):
        later = VisualizeFlowUSD(path)
        later.adopt(moving)
        moving = later
    assert moving.particle_step_s == 0.004
    assert (moving.arrow_count, moving.arrow_scale_s) == (50, 0.02)
    assert (moving.streamline_count, moving.streamline_length_m) == (20, 0.1)
    assert moving.particle_radius_m == fresh.particle_radius_m


def test_a_file_without_flow_shows_the_surfaces_in_their_own_opacity(
    tmp_path: Path,
) -> None:
    """They are translucent only while a flow is shown inside them."""
    pytest.importorskip("newton")
    from monai_physio.view.process_usd_source import ProcessUSDSource
    from monai_physio.view.viewer_newton import ViewerNewton

    flowing = write_flow_stage(tmp_path / "flow.usda")
    still = write_flow_stage(tmp_path / "still.usda")
    stage = Usd.Stage.Open(str(still))
    stage.GetPrimAtPath(PRIM).RemoveProperty("primvars:physio:velocity_m_s")
    stage.GetRootLayer().Save()
    source = ProcessUSDSource(flowing)
    viewer = ViewerNewton(source.layers(), headless=True, width=64, height=64)
    try:
        viewer.open_usd(source)
        for path, opacity in ((still, 1.0), (flowing, 0.3), (still, 1.0)):
            viewer.open_usd(ProcessUSDSource(path))
            surface = viewer.layers[0]
            assert isinstance(surface, VisualizeUSD)
            assert surface.shown_opacity(PRIM) == opacity
    finally:
        viewer.close()


def test_the_cut_face_shows_the_speed_of_a_scaled_mesh(tmp_path: Path) -> None:
    """The face and the tracers show the same speed, on the same range."""
    path = write_flow_stage(tmp_path / "flow.usda")
    stage = Usd.Stage.Open(str(path))
    UsdGeom.Xformable(stage.GetPrimAtPath(PRIM)).AddScaleOp().Set((2.0, 2.0, 2.0))
    stage.GetRootLayer().Save()
    flow = VisualizeFlowUSD(path)
    flow.set_mode("none")
    flow.set_cut_face("velocity_m_s")
    flow.set_seed_plane(np.array([1.0, 0.2, 0.2]), np.array([1.0, 0.0, 0.0]))
    flow.set_time(1)
    assert flow.cut_limits() == pytest.approx((0.0, 2.0))
    np.testing.assert_allclose(_draw(flow)[f"{NAME}/cut"]["scalars"], 1.0, atol=1e-5)


def test_the_clock_has_the_frames_of_the_cut_fields(tmp_path: Path) -> None:
    """A pressure between two frames of the velocity, and one without values."""
    path = write_flow_stage(tmp_path / "flow.usda")
    stage = Usd.Stage.Open(str(path))
    primvars = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(PRIM))
    pressure, _ = (
        primvars.CreatePrimvar(
            f"physio:{name}", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.vertex
        )
        for name in ("pressure_pa", "empty")
    )
    for code, value in ((0.0, 0.0), (0.5, 30.0), (1.0, 10.0)):
        pressure.Set(Vt.FloatArray([value] * 8), Usd.TimeCode(code))
    stage.GetRootLayer().Save()
    flow = VisualizeFlowUSD(path)
    np.testing.assert_allclose(flow.times, [0.0, 0.05, 0.1])
    flow.set_mode("none")
    flow.set_seed_plane(np.array([0.5, 0.1, 0.1]), np.array([1.0, 0.0, 0.0]))
    flow.set_cut_face("pressure_pa")
    assert flow.cut_limits() == pytest.approx((0.0, 30.0))
    flow.set_time(1)
    np.testing.assert_allclose(_draw(flow)[f"{NAME}/cut"]["scalars"], 1.0, atol=1e-6)
    flow.set_cut_face("empty")
    assert len(_draw(flow)[f"{NAME}/cut"]["points"]) == 0 and not flow.cut_drawn


def test_only_scalars_and_3d_vectors_color_the_cut_face(tmp_path: Path) -> None:
    path = write_flow_stage(tmp_path / "flow.usda")
    stage = Usd.Stage.Open(str(path))
    primvars = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(PRIM))
    types = Sdf.ValueTypeNames
    for name, kind in (
        ("pressure_pa", types.FloatArray),
        ("label", types.IntArray),
        ("pair", types.Float2Array),
        ("color", types.Color4fArray),
        ("note", types.StringArray),
    ):
        primvars.CreatePrimvar(f"physio:{name}", kind, UsdGeom.Tokens.vertex)
    stage.GetRootLayer().Save()
    fields = VisualizeFlowUSD(path).cut_fields
    assert set(fields) == {"velocity_m_s", "pressure_pa", "label"}


#: Turns and shears a position into a velocity [m/s per mm].
_GRADIENT = np.array([[0.0, -0.010, 0.002], [0.010, 0.0, 0.0], [0.003, 0.0, 0.004]])


def _oblique_grid() -> pv.ImageData:
    """An oblique 80 x 60 x 40 mm grid of 4 x 3 x 5 mm spacing, in LPS."""
    a = np.deg2rad(30.0)
    grid = pv.ImageData(dimensions=(21, 21, 9), spacing=(4.0, 3.0, 5.0))
    grid.origin = (-30.0, 10.0, 5.0)
    grid.direction_matrix = np.array(
        [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    )
    return grid


#: How far the cell of a grid point reaches along x, y and z.
_HALF_CELL_MM = 0.5 * np.abs(_oblique_grid().direction_matrix) @ [4.0, 3.0, 5.0]


def _velocity(points: Any) -> Any:
    """A velocity [m/s] that is linear in the position [LPS mm], nowhere zero."""
    return np.asarray(points, dtype=np.float64) @ _GRADIENT.T + [2.0, 1.0, 3.0]


def _write_field(
    path: Path, mesh: Union[pv.ImageData, pv.UnstructuredGrid], name: str, values: Any
) -> Path:
    """Write one frame of a field to ``/World/Fields/field`` of a new file."""
    mesh.point_data.clear()
    mesh.point_data[name] = np.asarray(values, dtype=np.float32)
    return Path(ConvertFieldsToUSD("field", [mesh]).add_to_usd(path))


def _lps_mm(points: Any) -> Any:
    """World positions [m, Z up] of the viewer as LPS millimetres."""
    # LPS (x, y, z) is (x, z, -y) in the Y-up file, and (x, y, z) in the viewer.
    return 1e3 * np.asarray(points, dtype=np.float64)


def test_a_grid_and_tetrahedra_of_one_velocity_are_drawn_alike(tmp_path: Path) -> None:
    """Both give the analytic velocity at their arrows and along streamlines."""
    grid = _oblique_grid()
    tetrahedra = grid.cast_to_unstructured_grid().triangulate()
    for field in ("grid", "tetrahedra"):
        mesh = grid if field == "grid" else tetrahedra
        path = _write_field(
            tmp_path / f"{field}.usd", mesh, "velocity_m_s", _velocity(mesh.points)
        )
        flow = VisualizeFlowUSD(path)
        assert (flow.quantity, flow.mode) == ("velocity", "particles")
        assert flow.cut_fields == ([] if field == "grid" else ["velocity_m_s"])
        lower, upper = flow.bounds()
        # A grid point stands for the cell around it.
        margin = _HALF_CELL_MM if field == "grid" else 0.0
        np.testing.assert_allclose(
            _lps_mm(lower), mesh.points.min(axis=0) - margin, atol=1e-3
        )
        np.testing.assert_allclose(
            _lps_mm(upper), mesh.points.max(axis=0) + margin, atol=1e-3
        )
        speeds = np.linalg.norm(_velocity(mesh.points), axis=1)
        assert flow.speed_limits()[1] == pytest.approx(
            np.percentile(speeds, 99.0), rel=1e-5
        )

        def deep(points: Any) -> Any:
            """Whether positions are half a spacing or more inside the grid."""
            turned = (_lps_mm(points) - grid.origin) @ grid.direction_matrix
            index = turned / grid.spacing
            return ((index > 0.5) & (index < np.array([19.5, 19.5, 7.5]))).all(axis=1)

        flow.set_mode("arrows")
        flow.set_arrows(500, 0.001)
        arrows = _draw(flow)["flow/World/Fields/field/arrows"]
        inside = deep(arrows["starts"])
        assert inside.sum() > 300
        np.testing.assert_allclose(
            1e3 * (arrows["ends"] - arrows["starts"])[inside],
            _velocity(_lps_mm(arrows["starts"]))[inside],
            atol=2e-4,
        )
        flow.set_mode("streamlines")
        flow.set_streamlines(50, 0.02)
        lines = _draw(flow)["flow/World/Fields/field/streamlines"]
        delta = lines["ends"] - lines["starts"]
        length = np.linalg.norm(delta, axis=1)
        moving = deep(lines["starts"]) & deep(lines["ends"]) & (length > 0)
        assert moving.sum() > 500
        along = _velocity(_lps_mm(0.5 * (lines["starts"] + lines["ends"])))
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        np.testing.assert_allclose(
            (delta / np.maximum(length, 1e-9)[:, None])[moving],
            along[moving],
            atol=2e-3,
        )


def test_a_placed_grid_turns_its_vectors_with_what_it_is_placed_in(
    tmp_path: Path,
) -> None:
    """The vectors are along the axes of the parent, not along those of the grid."""
    grid = _oblique_grid()
    velocity = np.tile([0.0, 2.0, 0.0], (grid.n_points, 1))
    path = _write_field(tmp_path / "f.usd", grid, "velocity_m_s", velocity)
    stage = Usd.Stage.Open(str(path))
    # A quarter turn about the Y axis of the file, the superior direction.
    UsdGeom.Xformable(stage.GetPrimAtPath("/World")).AddRotateYOp().Set(90.0)
    stage.GetRootLayer().Save()
    flow = VisualizeFlowUSD(path)
    flow.set_mode("arrows")
    flow.set_arrows(20, 0.01)
    arrows = _draw(flow)["flow/World/Fields/field/arrows"]
    # Posterior is -z of the file, which the quarter turn takes to -x.
    np.testing.assert_allclose(
        arrows["ends"] - arrows["starts"], [[-0.02, 0.0, 0.0]] * 20, atol=1e-6
    )


def test_a_displacement_is_drawn_as_arrows_of_its_own_length(tmp_path: Path) -> None:
    """It has a scale in millimetres, and no particles."""
    grid = _oblique_grid()
    motion = np.zeros((grid.n_points, 3))
    part = np.asarray(grid.points)[:, 1] > 30.0
    motion[part] = [6.0, 0.0, 8.0]
    path = _write_field(tmp_path / "motion.usd", grid, "displacement_mm", motion)
    flow = VisualizeFlowUSD(path)
    assert (flow.quantity, flow.mode) == ("displacement", "arrows")
    assert flow.modes == ("none", "streamlines", "arrows") and flow.cut_fields == []
    with pytest.raises(ValueError, match="mode must be one of"):
        flow.set_mode("particles")
    label, colormap, limits = flow.legend()
    assert (label, colormap) == ("displacement (mm)", "viridis")
    assert limits == pytest.approx((0.0, 10.0))
    arrows = _draw(flow)["flow/World/Fields/field/arrows"]
    starts = _lps_mm(arrows["starts"])
    # Points without a displacement are outside the field; its cells end half a
    # spacing of 3 mm before the first point with one, at 31 mm.
    assert starts[:, 1].min() > 29.5
    assert (starts[:, 1] < 31.0).any()
    np.testing.assert_allclose(
        _lps_mm(arrows["ends"] - arrows["starts"]), [[6.0, 0.0, 8.0]] * 1500, atol=1e-3
    )


def test_one_grid_point_with_a_value_is_a_field(tmp_path: Path) -> None:
    """It fills the cell around the point."""
    grid = _oblique_grid()
    motion = np.zeros((grid.n_points, 3))
    index = grid.find_closest_point(grid.center)
    motion[index] = [0.0, 0.0, 5.0]
    path = _write_field(tmp_path / "motion.usd", grid, "displacement_mm", motion)
    flow = VisualizeFlowUSD(path)
    lower, upper = flow.bounds()
    np.testing.assert_allclose(_lps_mm(upper - lower), 2.0 * _HALF_CELL_MM, atol=1e-3)
    arrows = _draw(flow)["flow/World/Fields/field/arrows"]
    turned = (_lps_mm(arrows["starts"]) - grid.points[index]) @ grid.direction_matrix
    assert (np.abs(turned / grid.spacing) < 0.5 + 1e-3).all()
    np.testing.assert_allclose(
        _lps_mm(arrows["ends"] - arrows["starts"]), [[0.0, 0.0, 5.0]] * 1500, atol=1e-3
    )


def test_a_grid_is_hidden_while_it_is_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first and the last frame are; they are read once, not at each drawing."""
    grid = _oblique_grid()
    frames = []
    for scale in (0.0, 1.0, 0.0):
        grid.point_data["velocity_m_s"] = scale * _velocity(grid.points)
        frames.append(grid.copy())
    convert = ConvertFieldsToUSD("field", frames, [0.0, 1.0, 2.0])
    flow = VisualizeFlowUSD(Path(convert.add_to_usd(tmp_path / "flow.usd")))
    speeds = np.linalg.norm(_velocity(grid.points), axis=1)
    assert flow.speed_limits()[1] == pytest.approx(np.percentile(speeds, 99.0))
    np.testing.assert_allclose(
        _lps_mm(flow.bounds()[1]), grid.points.max(axis=0) + _HALF_CELL_MM, atol=1e-3
    )
    read: list[int] = []
    sample = flow._sample

    def count_reads() -> Any:
        read.append(flow.index)
        return sample()

    monkeypatch.setattr(flow, "_sample", count_reads)
    for mode in ("particles", "streamlines", "arrows"):
        flow.set_mode(mode)
        name = f"flow/World/Fields/field/{mode}"
        for index, hidden in enumerate((True, False, True)):
            flow.set_time(index)
            for _ in range(2):
                drawn = _draw(flow).get(name)
                assert (drawn is None or drawn["hidden"]) == hidden
    assert read == [0, 1, 2] * 3


def _arrows_of_frames(convert: ConvertFieldsToUSD, path: Path) -> list[Any]:
    """The arrows drawn at each frame of a field."""
    flow = VisualizeFlowUSD(Path(convert.add_to_usd(path)))
    flow.set_mode("arrows")
    drawn = []
    for index in range(flow.frame_count):
        flow.set_time(index)
        drawn.append(_draw(flow)["flow/World/Fields/field/arrows"])
    return drawn


def test_seeds_follow_the_field_of_a_grid(tmp_path: Path) -> None:
    """They stay while the field is much the same, and else fill the new one."""
    grid = _oblique_grid()
    count = grid.dimensions[0]
    i = np.arange(grid.n_points) % count
    # First and last point with a value along i: the field moves, shrinks and grows.
    spans = [(0, 7), (2, 9), (5, 12), (0, count - 1), (8, 12), (0, count - 1)]
    frames = []
    for first, last in spans:
        moving = ((i >= first) & (i <= last))[:, None] * np.array([0.0, 0.0, 5.0])
        grid.point_data["displacement_mm"] = moving
        frames.append(grid.copy())
    convert = ConvertFieldsToUSD("field", frames, list(range(len(spans))))
    drawn = _arrows_of_frames(convert, tmp_path / "motion.usd")
    np.testing.assert_array_equal(drawn[0]["starts"], drawn[1]["starts"])
    del drawn[1], spans[1]
    for arrows, span in zip(drawn, spans):
        assert (arrows["starts"] != arrows["ends"]).any(axis=1).all()
        turned = (_lps_mm(arrows["starts"]) - grid.origin) @ grid.direction_matrix
        along = turned[:, 0] / grid.spacing[0]
        # The field reaches half a cell farther than its points.
        np.testing.assert_allclose((along.min(), along.max()), span, atol=0.6)


def test_seeds_of_a_mesh_stay_when_it_moves(tmp_path: Path) -> None:
    """Its wall moves through them, also if it leaves them all."""
    mesh = _oblique_grid().cast_to_unstructured_grid().triangulate()
    mesh.point_data["velocity_m_s"] = _velocity(mesh.points)
    moved = mesh.copy()
    moved.points = moved.points + np.array([0.0, 200.0, 0.0])
    convert = ConvertFieldsToUSD("field", [mesh, moved], [0.0, 1.0])
    first, second = _arrows_of_frames(convert, tmp_path / "flow.usd")
    np.testing.assert_array_equal(first["starts"], second["starts"])
    assert (first["starts"] != first["ends"]).any()
    np.testing.assert_array_equal(second["starts"], second["ends"])


def _write_moving_box(path: Path, *, field: str, at_rest: bool) -> Path:
    """Write tetrahedra that move along +x, 0.1 m at time code 1.

    The displacement is a primvar *field*. The points without a time are those at
    rest, or else those of the last frame.
    """
    stage = Usd.Stage.Open(str(write_flow_stage(path)))
    mesh = UsdGeom.TetMesh(stage.GetPrimAtPath(PRIM))
    points = np.array(mesh.GetPointsAttr().Get())
    primvars = UsdGeom.PrimvarsAPI(mesh)
    primvars.RemovePrimvar("physio:velocity_m_s")
    primvar = primvars.CreatePrimvar(
        f"physio:{field}", Sdf.ValueTypeNames.Vector3fArray, UsdGeom.Tokens.vertex
    )
    for frame in range(2):
        motion = np.tile(np.array([0.1 * frame, 0.0, 0.0], np.float32), (8, 1))
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points + motion), frame)
        primvar.Set(Vt.Vec3fArray.FromNumpy(motion), frame)
    if not at_rest:
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points + motion))
    stage.GetRootLayer().Save()
    return path


def test_arrows_of_a_displacement_end_at_the_points_it_moved(tmp_path: Path) -> None:
    """They start at them if the points do not follow the displacement."""
    for at_rest in (True, False):
        path = tmp_path / f"{at_rest}.usda"
        _write_moving_box(path, field="displacement_m", at_rest=at_rest)
        flow = VisualizeFlowUSD(path)
        flow.set_time(1)
        arrows = _draw(flow)[f"{NAME}/arrows"]
        motion = arrows["ends"] - arrows["starts"]
        np.testing.assert_allclose(motion, [[0.1, 0.0, 0.0]] * 1500, atol=1e-5)
        inner = arrows["ends" if at_rest else "starts"]
        assert inner[:, 0].min() >= 0.1 - 1e-6 and inner[:, 0].max() <= 1.1 + 1e-6
        outer = arrows["starts" if at_rest else "ends"]
        assert (outer[:, 0].min() < 0.1) == at_rest
        # Longer arrows keep the end that is in the mesh.
        flow.set_arrows(1500, 2.0)
        longer = _draw(flow)[f"{NAME}/arrows"]
        np.testing.assert_array_equal(longer["ends" if at_rest else "starts"], inner)


def test_a_displacement_in_another_unit_is_not_shown(tmp_path: Path) -> None:
    """It would be drawn a thousand times too long."""
    path = tmp_path / "motion.usda"
    _write_moving_box(path, field="displacement_mm", at_rest=True)
    assert VisualizeFlowUSD.flow_prims(path) == []


def test_a_field_that_cannot_be_shown_is_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The rest of the file opens, and a warning names the field."""
    from monai_physio.view.process_usd_source import ProcessUSDSource

    grid = _oblique_grid()
    path = tmp_path / "fields.usd"
    for name in ("zero", "gap", "short", "good"):
        grid.point_data["velocity_m_s"] = _velocity(grid.points)
        ConvertFieldsToUSD(name, [grid]).add_to_usd(path)
    stage = Usd.Stage.Open(str(path))
    for name, value in (("zero", 0.0), ("gap", np.nan)):
        prim = stage.GetPrimAtPath(f"/World/Fields/{name}")
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:velocity_m_s")
        values = np.full((grid.n_points, 3), value, np.float32)
        primvar.Set(Vt.Vec3fArray.FromNumpy(values))
    prim = stage.GetPrimAtPath("/World/Fields/short")
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:velocity_m_s")
    primvar.Set(primvar.Get()[:-1])
    stage.GetRootLayer().Save()
    source = ProcessUSDSource(path)
    source.logger.addHandler(caplog.handler)
    try:
        (shown,) = source.layers()
    finally:
        source.logger.removeHandler(caplog.handler)
        source.close()
    assert isinstance(shown, VisualizeFlowUSD)
    assert shown.name == "/World/Fields/good" and list(shown.cameras) == ["front"]
    assert "/World/Fields/zero" in caplog.text and "no points" in caplog.text
    assert "/World/Fields/gap" in caplog.text and "not finite" in caplog.text
    assert "/World/Fields/short does not have one vector per grid point" in caplog.text


def test_the_first_view_holds_all_fields(tmp_path: Path) -> None:
    from monai_physio.view.process_usd_source import ProcessUSDSource

    path = tmp_path / "fields.usd"
    for name, x in (("left", -500.0), ("right", 500.0)):
        grid = _oblique_grid()
        grid.origin = (x, 0.0, 0.0)
        grid.point_data["displacement_mm"] = _velocity(grid.points)
        ConvertFieldsToUSD(name, [grid]).add_to_usd(path)
    source = ProcessUSDSource(path)
    try:
        layers = source.layers()
    finally:
        source.close()
    boxes = [layer.bounds() for layer in layers if isinstance(layer, VisualizeFlowUSD)]
    camera = layers[0].cameras["front"]
    assert camera == Camera.framing(
        np.minimum(boxes[0][0], boxes[1][0]), np.maximum(boxes[0][1], boxes[1][1])
    )


def test_a_field_of_another_quantity_keeps_its_own_look(tmp_path: Path) -> None:
    """Particles, and a length per speed, mean nothing for a displacement."""
    grid = _oblique_grid()
    paths = {
        name: _write_field(tmp_path / f"{name}.usd", grid, name, _velocity(grid.points))
        for name in ("velocity_m_s", "displacement_mm")
    }
    before = VisualizeFlowUSD(paths["velocity_m_s"])
    before.set_arrows(77, 0.123)
    after = VisualizeFlowUSD(paths["displacement_mm"])
    after.adopt(before)
    assert after.drawing_name == before.drawing_name
    assert (after.mode, after.colormap) == ("arrows", "viridis")
    assert (after.arrow_count, after.arrow_scale_s) == (1500, 1.0)


def test_a_file_of_fields_only_opens_with_a_view_of_them(tmp_path: Path) -> None:
    """``flow`` and ``--flow`` change the fields that can be shown that way."""
    pytest.importorskip("newton")
    from monai_physio.view.process_usd_source import ProcessUSDSource
    from monai_physio.view.viewer_newton import ViewerNewton

    grid = _oblique_grid()
    path = tmp_path / "fields.usd"
    for name, array in (("flow", "velocity_m_s"), ("motion", "displacement_mm")):
        grid.point_data.clear()
        grid.point_data[array] = _velocity(grid.points).astype(np.float32)
        ConvertFieldsToUSD(name, [grid]).add_to_usd(path)
    source = ProcessUSDSource(path)
    layers = source.layers()
    assert [type(layer) for layer in layers] == [VisualizeFlowUSD] * 2
    assert list(layers[0].cameras) == ["front"]
    viewer = ViewerNewton(layers, headless=True, width=200, height=150)
    try:
        flow, motion = viewer.layers
        assert isinstance(flow, VisualizeFlowUSD)
        assert isinstance(motion, VisualizeFlowUSD)
        viewer.run(frames=1)
        shown = viewer.pixels()[..., :3].astype(int)
        # No mesh places the cutting plane, so the fields do.
        flow.set_seeding("cutting plane")
        viewer.run(frames=1)
        middle = _lps_mm(viewer.cutting_plane.center)
        np.testing.assert_allclose(middle, grid.center, atol=1e-3)
        flow.set_seeding("whole lumen")
        viewer.command({"command": "flow", "mode": "streamlines"})
        assert (flow.mode, motion.mode) == ("streamlines", "streamlines")
        viewer.command({"command": "flow", "mode": "particles"})
        assert (flow.mode, motion.mode) == ("particles", "streamlines")
        viewer.command({"command": "flow", "mode": "none"})
        viewer.run(frames=1)
        empty = viewer.pixels()[..., :3].astype(int)
        assert (np.abs(shown - empty).max(axis=2) > 8).mean() > 0.05
    finally:
        viewer.close()


def test_the_command_names_what_a_displacement_cannot_be_shown_as(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pytest.importorskip("newton")
    from monai_physio.cli.view import main

    grid = _oblique_grid()
    path = _write_field(
        tmp_path / "motion.usd", grid, "displacement_mm", _velocity(grid.points)
    )
    image = tmp_path / "motion.png"
    for mode, status in (("particles", 1), ("streamlines", 0)):
        arguments = [str(path), "--flow", mode, "--screenshot", str(image)]
        monkeypatch.setattr("sys.argv", ["monai-physio-view", *arguments])
        assert main() == status
        assert image.is_file() == (status == 0)
    assert "has no field that is shown as particles" in capsys.readouterr().err
