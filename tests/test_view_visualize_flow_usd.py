"""Tests of VisualizeFlowUSD on a small tetrahedral stage written by the test."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import warp as wp
from matplotlib import colormaps
from pxr import Sdf, Usd, UsdGeom, Vt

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
    with pytest.raises(ValueError, match="No tetrahedral mesh with a velocity"):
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
    assert "--flow needs a tetrahedral mesh with a velocity" in capsys.readouterr().err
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
