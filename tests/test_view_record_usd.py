"""Tests of the first view of a USD file and of the pictures made of it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import itk
import numpy as np
import pytest
import pyvista as pv
from numpy.typing import NDArray
from PIL import Image
from pxr import Usd

from monai_physio import ConvertFieldsToUSD, ConvertImageToUSD
from monai_physio.aorta import AortaFlowParameters, AortaVisualizeFlowNS
from monai_physio.usd_schema import write_attributes
from monai_physio.view import RecordUSD, VisualizeFlowUSD, VisualizeImageUSD
from monai_physio.view.overlay import FrameOverlay
from monai_physio.view.visualize_usd import VisualizeUSD

pytest.importorskip("newton")
pytestmark = pytest.mark.requires_gpu

#: Inflow of the frames; the second is the peak.
INFLOW = np.array([1e-5, 1e-4, 4e-5, 0.0])


@pytest.fixture(scope="module")
def flow_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Upward flow in a 20 x 20 x 60 mm channel, with an image behind it."""
    grid = pv.ImageData(dimensions=(6, 6, 16), spacing=(4.0, 4.0, 4.0))
    mesh = grid.to_tetrahedra()
    points = np.asarray(mesh.points, dtype=np.float64)
    surface = mesh.extract_surface(algorithm="dataset_surface")
    original = np.asarray(surface.point_data["vtkOriginalPointIds"])
    faces = original[np.asarray(surface.regular_faces, dtype=np.int64)]
    across = np.prod(np.sin(np.pi * points[:, :2] / 20.0), axis=1)
    velocity = np.zeros((4, len(points), 3))
    velocity[:, :, 2] = INFLOW[:, None] * 5e3 * across
    pressure = 1e4 + 1e7 * INFLOW[:, None] * (1.0 - points[:, 2] / 120.0)
    result: dict[str, Any] = {
        "mesh": {
            "points_mm": points,
            "tetrahedra": mesh.cells.reshape(-1, 5)[:, 1:],
            "boundary_faces": faces,
            "boundary_regions": np.zeros(len(faces), dtype=np.int32),
        },
        "frames": {
            "times_s": 2.0 + 0.25 * np.arange(4),
            "inlet_flow_m3_s": INFLOW,
            "velocity_m_s": velocity,
            "pressure_pa": pressure,
        },
        "flow_parameters": AortaFlowParameters(heart_rate_bpm=60.0),
    }
    path = tmp_path_factory.mktemp("record") / "flow.usd"
    AortaVisualizeFlowNS().save_flow_usd(result, str(path))
    voxels = np.random.default_rng(0).integers(0, 1000, (20, 10, 20))
    image = itk.image_from_array(voxels.astype(np.int16))
    image.SetSpacing((4.0, 4.0, 4.0))
    image.SetOrigin((-28.0, 0.0, -10.0))
    convert = ConvertImageToUSD("ct", [image])
    convert.set_display(planes=("coronal",), positions_mm={"coronal": 24.0})
    convert.add_to_usd(path)
    return path


def test_pictures_show_what_was_chosen(flow_file: Path, tmp_path: Path) -> None:
    """The first view is the peak of the inflow; fields and flow differ."""
    before = flow_file.read_bytes()
    with RecordUSD(flow_file, caption="Channel", size=(400, 300)) as record:
        assert record.viewer.time_s == pytest.approx(0.25)
        assert record.start_s == 2.0
        assert record.viewer.camera_name == "Camera"
        (flow,) = (x for x in record.viewer.layers if isinstance(x, VisualizeFlowUSD))
        (image,) = (x for x in record.viewer.layers if isinstance(x, VisualizeImageUSD))
        assert flow.mode == "particles"
        assert image.planes["coronal"].position_mm == pytest.approx(24.0)
        particles = record.screenshot(tmp_path / "particles.png")
        record.show_field("pressure_pa")
        assert flow.mode == "none"
        pressure = record.screenshot(tmp_path / "pressure.png")
        record.show_flow("streamlines")
        streamlines = record.screenshot(tmp_path / "streamlines.png")
        record.set_camera(azimuth=60, elevation=20)
        turned = record.screenshot(tmp_path / "turned.png")
        with pytest.raises(ValueError, match="No surface has the field stress"):
            record.show_field("stress")
    pictures = [particles, pressure, streamlines, turned]
    for index, one in enumerate(pictures):
        assert one.shape == (300, 400, 3)
        for other in pictures[:index]:
            assert (np.abs(one.astype(int) - other).max(axis=2) > 8).sum() > 500
    with Image.open(tmp_path / "turned.png") as saved:
        np.testing.assert_array_equal(np.asarray(saved.convert("RGB")), turned)
    assert flow_file.read_bytes() == before, "The recorder must not change the file"


def test_a_cut_shows_the_field_with_arrows(flow_file: Path, tmp_path: Path) -> None:
    """The cut face shares the range of the lumen, which stays whole."""
    with RecordUSD(flow_file, size=(400, 300)) as record:
        (flow,) = (x for x in record.viewer.layers if isinstance(x, VisualizeFlowUSD))
        (surfaces,) = (x for x in record.viewer.layers if isinstance(x, VisualizeUSD))
        plane = record.viewer.cutting_plane
        record.show_cut("pressure_pa", origin_mm=(10.0, 10.0, 20.0))
        pressure = record.screenshot(tmp_path / "pressure.png")
        assert flow.cut_drawn and flow.mode == "arrows" and flow.arrow_count == 200
        assert not plane.enabled
        assert plane.origin[2] == pytest.approx(0.020)
        assert flow.cut_limits() == surfaces.display_limits()
        assert surfaces.shown_opacity() == 0.3
        record.show_cut("velocity_m_s", arrows=0)
        speed = record.screenshot(tmp_path / "speed.png")
        assert flow.mode == "none" and plane.origin[2] == pytest.approx(0.020)
        assert flow.cut_limits() == flow.speed_limits()
        with pytest.raises(ValueError, match="cut_face must be one of"):
            record.show_cut("stress")
        record.show_field("pressure_pa")
        record.viewer.frame()
        assert not flow.cut_drawn
    assert (np.abs(pressure.astype(int) - speed).max(axis=2) > 8).sum() > 500  # type: ignore[unreachable]


def test_the_first_cut_goes_through_the_center(flow_file: Path) -> None:
    """A plane that nobody placed is not at the origin of the scene."""
    with RecordUSD(flow_file, size=(64, 64)) as record:
        (flow,) = (x for x in record.viewer.layers if isinstance(x, VisualizeFlowUSD))
        record.show_cut()
        record.viewer.frame()
        assert flow.cut_drawn and flow.seed_plane is not None
        center = record.viewer.cutting_plane.center
        assert center[2] == pytest.approx(0.030, abs=1e-6)
        assert flow.seed_plane[:3] == pytest.approx(tuple(center))


def test_a_picture_at_a_given_time_and_a_movie(flow_file: Path, tmp_path: Path) -> None:
    """A movie has every frame, on the clock of the simulation."""
    pytest.importorskip("imageio_ffmpeg")
    import imageio.v2 as imageio

    with RecordUSD(flow_file, size=(400, 300)) as record:
        record.show_field("pressure_pa")
        peak = record.screenshot(tmp_path / "peak.png")
        later = record.screenshot(tmp_path / "later.png", time_s=0.75)
        assert (np.abs(peak.astype(int) - later).max(axis=2) > 8).sum() > 500
        (surfaces,) = (x for x in record.viewer.layers if isinstance(x, VisualizeUSD))
        moment = surfaces.display_limits()
        movie = record.record_movie(tmp_path / "beat.mp4", frames_per_second=4)
        assert surfaces.display_limits() == moment, "The movie must keep the range"
        surfaces.set_range("all frames")
        beat = surfaces.display_limits()
        # The inflow, and so the drop along the channel, is not the largest here.
        assert moment[1] - moment[0] < 0.9 * (beat[1] - beat[0])
        assert record.viewer.time_s == pytest.approx(0.75)
    assert movie["frames"] == 4
    assert movie["times_s"] == pytest.approx([2.0, 2.75])
    reader: Any = imageio.get_reader(tmp_path / "beat.mp4")
    with reader:
        assert reader.count_frames() == 4


def test_a_movie_that_fails_leaves_the_view_as_it_was(
    flow_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("imageio_ffmpeg")
    with RecordUSD(flow_file, size=(400, 300)) as record:
        record.show_field("pressure_pa")
        record.viewer.set_time(0.25)
        (surfaces,) = (x for x in record.viewer.layers if isinstance(x, VisualizeUSD))
        moment = surfaces.display_limits()
        render = record._render

        def fail_at_the_last() -> Any:
            if record.viewer.time_s > 0.7:
                raise RuntimeError("lost the GPU")
            return render()

        monkeypatch.setattr(record, "_render", fail_at_the_last)
        with pytest.raises(RuntimeError, match="lost the GPU"):
            record.record_movie(tmp_path / "beat.mp4")
        assert record.viewer.time_s == pytest.approx(0.25)
        assert surfaces.display_limits() == moment


def test_a_picture_is_of_the_time_that_is_set(flow_file: Path, tmp_path: Path) -> None:
    """Also when the file asks the viewer to play."""
    path = tmp_path / "play.usd"
    path.write_bytes(flow_file.read_bytes())
    stage = Usd.Stage.Open(str(path))
    write_attributes(stage.GetPrimAtPath("/World"), "PhysioViewAPI", {"play": True})
    stage.GetRootLayer().Save()
    del stage
    # Particles draw many frames; the picture is too small for the inflow chart.
    with RecordUSD(path, size=(160, 120)) as record:
        record.screenshot(tmp_path / "particles.png", time_s=0.1)
        assert record.viewer.time_s == pytest.approx(0.1)


def test_the_flow_starts_with_the_colormap_of_the_file(
    flow_file: Path, tmp_path: Path
) -> None:
    path = tmp_path / "colormap.usd"
    path.write_bytes(flow_file.read_bytes())
    stage = Usd.Stage.Open(str(path))
    mesh = stage.GetPrimAtPath("/World/aorta_flow/Mesh")
    write_attributes(
        mesh, "PhysioFieldAPI", {"colormap": "viridis"}, instance="velocity_m_s"
    )
    stage.GetRootLayer().Save()
    del mesh, stage
    assert VisualizeFlowUSD(path, "/World/aorta_flow/Mesh").colormap == "viridis"


def test_a_motion_field_is_not_taken_for_the_flow(
    flow_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is shown at first; pictures of the flow or of a cut leave it out."""
    path = tmp_path / "motion.usd"
    path.write_bytes(flow_file.read_bytes())
    grid = pv.ImageData(dimensions=(6, 6, 16), spacing=(4.0, 4.0, 4.0))
    grid.point_data["displacement_mm"] = np.tile([5.0, 0.0, 0.0], (576, 1))
    ConvertFieldsToUSD("motion", [grid]).add_to_usd(path)
    with RecordUSD(path, size=(64, 64)) as record:
        flow, motion = (
            x for x in record.viewer.layers if isinstance(x, VisualizeFlowUSD)
        )
        assert (flow.quantity, motion.quantity) == ("velocity", "displacement")
        assert motion.mode == "arrows"
        record.show_flow("particles")
        assert (flow.mode, motion.mode) == ("particles", "none")
        motion.set_mode("arrows")
        record.show_cut("velocity_m_s")
        record.viewer.frame()
        assert flow.cut_drawn and motion.mode == "none"
        # The scalar bar is that of the cut, whatever the order of the fields.
        record.viewer.layers.reverse()
        motion.set_mode("arrows")
        titles = []

        class _Overlay(FrameOverlay):
            def compose(self, *args: Any, **kwargs: Any) -> NDArray[np.uint8]:
                titles.append(kwargs["title"])
                return super().compose(*args, **kwargs)

        monkeypatch.setattr("monai_physio.view.record_usd.FrameOverlay", _Overlay)
        record.screenshot(tmp_path / "cut.png")
        assert titles == ["Speed (m/s)"]
    alone = ConvertFieldsToUSD("motion", [grid]).add_to_usd(tmp_path / "alone.usd")
    with RecordUSD(alone, size=(200, 150)) as record:
        picture = record.screenshot(tmp_path / "alone.png")
        assert picture.std() > 1.0
        for show in (record.show_flow, record.show_cut):
            with pytest.raises(ValueError, match="no flow field"):
                show()


def test_a_cut_leaves_out_the_flows_without_the_field(
    flow_file: Path, tmp_path: Path
) -> None:
    """One mesh has a pressure and the other has not."""
    path = tmp_path / "two.usd"
    path.write_bytes(flow_file.read_bytes())
    mesh = pv.ImageData(dimensions=(3, 3, 3), spacing=(5.0, 5.0, 5.0)).to_tetrahedra()
    mesh.point_data["velocity_m_s"] = np.tile([0.1, 0.0, 0.0], (mesh.n_points, 1))
    ConvertFieldsToUSD("branch", [mesh]).add_to_usd(path)
    with RecordUSD(path, size=(64, 64)) as record:
        layers = [x for x in record.viewer.layers if isinstance(x, VisualizeFlowUSD)]
        (branch,) = (x for x in layers if x.name == "/World/Fields/branch")
        (flow,) = (x for x in layers if x is not branch)
        for field, mode in (("velocity_m_s", "arrows"), ("pressure_pa", "none")):
            record.show_cut(field)
            assert (flow.cut_face, flow.mode) == (field, "arrows")
            assert (branch.cut_face, branch.mode) == (field * (mode != "none"), mode)
        with pytest.raises(ValueError, match="cut_face must be one of"):
            record.show_cut("stress")


def test_a_file_can_choose_its_clock_and_cut(flow_file: Path, tmp_path: Path) -> None:
    """What PhysioViewAPI holds is applied; the cut is given in LPS mm."""
    path = tmp_path / "view.usd"
    path.write_bytes(flow_file.read_bytes())
    stage = Usd.Stage.Open(str(path))
    write_attributes(
        stage.GetPrimAtPath("/World"),
        "PhysioViewAPI",
        {
            "start_time_s": 0.5,
            "rate": 0.5,
            "loop": False,
            "cut_enabled": True,
            "cut_origin_mm": (10.0, 5.0, 30.0),
            "cut_normal": (0.0, -1.0, 0.0),
        },
    )
    stage.GetRootLayer().Save()
    del stage
    with RecordUSD(path, size=(64, 64)) as record:
        viewer = record.viewer
        assert viewer.time_s == pytest.approx(0.5)
        assert viewer.rate == 0.5 and not viewer.loop
        plane = viewer.cutting_plane
        assert plane.enabled
        viewer.frame()
        np.testing.assert_allclose(plane.normal, (0.0, -1.0, 0.0), atol=1e-9)
        distance = (np.array([0.010, 0.005, 0.030]) - plane.origin) @ plane.normal
        assert distance == pytest.approx(0.0, abs=1e-6)
