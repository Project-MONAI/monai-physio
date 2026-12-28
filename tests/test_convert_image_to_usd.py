"""Tests of writing 3D and 4D images to USD and showing them again."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import itk
import numpy as np
import pytest
from numpy.typing import NDArray
from pxr import Gf, Usd, UsdGeom

from monai_physio import ConvertImageToUSD
from monai_physio.usd_schema import read_attributes
from monai_physio.view import VisualizeImage, VisualizeImageUSD
from monai_physio.view.process_usd_source import ProcessUSDSource
from monai_physio.view.viewer_base import ViewerBase

PRIM = "/World/Images/ct"


def _image(voxels: NDArray[Any], direction: Optional[NDArray[Any]] = None) -> itk.Image:
    """An image of 2 x 3 x 4 mm voxels away from the origin."""
    image = itk.image_from_array(voxels)
    image.SetSpacing((2.0, 3.0, 4.0))
    image.SetOrigin((-10.0, 20.0, 5.0))
    if direction is not None:
        image.SetDirection(itk.matrix_from_array(direction))
    return image


def _voxels(seed: int = 0) -> NDArray[np.int16]:
    values = np.random.default_rng(seed).integers(-1000, 3000, (4, 5, 6))
    return values.astype(np.int16)


def _oblique() -> NDArray[np.float64]:
    angle = np.deg2rad(20.0)
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


@pytest.mark.parametrize("oblique", [False, True])
def test_voxels_and_their_place_are_kept(oblique: bool, tmp_path: Path) -> None:
    """The matrix of the prim puts each voxel where the image has it."""
    voxels = _voxels()
    image = _image(voxels, _oblique() if oblique else None)
    path = ConvertImageToUSD("ct", [image]).add_to_usd(tmp_path / "image.usd")
    stage = Usd.Stage.Open(path)
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    prim = stage.GetPrimAtPath(PRIM)
    details = read_attributes(prim, "PhysioImageAPI")
    assert tuple(details["dimensions"]) == (6, 5, 4)
    assert details["voxel_type"] == "int16"
    np.testing.assert_array_equal(np.reshape(details["voxels"], voxels.shape), voxels)
    # A 3D image has no time, so it holds at every time.
    assert not prim.GetAttribute("physio:image:voxels").GetNumTimeSamples()
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    for index in ((0, 0, 0), (5, 4, 3), (1, 3, 2)):
        x, y, z = image.TransformIndexToPhysicalPoint(index)
        np.testing.assert_allclose(
            matrix.Transform(Gf.Vec3d(*index)),
            (1e-3 * x, 1e-3 * z, -1e-3 * y),
            atol=1e-9,
        )


def test_an_extracted_region_stays_in_its_place(tmp_path: Path) -> None:
    """Its first voxel is not at index 0 of the image, in the file or without one."""
    region = itk.ImageRegion[3]((2, 1, 1), (3, 4, 2))
    part = itk.region_of_interest_image_filter(
        _image(_voxels(), _oblique()), region_of_interest=region
    )
    extracted = itk.extract_image_filter(
        _image(_voxels(), _oblique()),
        extraction_region=region,
        direction_collapse_to_strategy=1,
    )
    assert tuple(extracted.GetBufferedRegion().GetIndex()) == (2, 1, 1)
    place = part.GetOrigin()
    path = ConvertImageToUSD("ct", [extracted]).add_to_usd(tmp_path / "image.usd")
    stage = Usd.Stage.Open(path)
    xform = UsdGeom.Xformable(stage.GetPrimAtPath(PRIM))
    np.testing.assert_allclose(
        xform.ComputeLocalToWorldTransform(0).Transform(Gf.Vec3d(0)),
        (1e-3 * place[0], 1e-3 * place[2], -1e-3 * place[1]),
        atol=1e-9,
    )
    for image in (
        VisualizeImage.from_itk([extracted]),
        VisualizeImageUSD(Path(path), PRIM),
    ):
        expected = VisualizeImage.from_itk([part]).bounds()
        np.testing.assert_allclose(image.bounds(), expected, atol=1e-9)


@pytest.mark.parametrize(
    ("dtype", "attribute"),
    [(np.float32, "voxels_float"), (np.float64, "voxels_double")],
)
def test_float_voxels_are_kept(dtype: Any, attribute: str, tmp_path: Path) -> None:
    voxels = _voxels().astype(dtype) / 7
    path = ConvertImageToUSD("ct", [_image(voxels)]).add_to_usd(tmp_path / "i.usd")
    stage = Usd.Stage.Open(path)
    details = read_attributes(stage.GetPrimAtPath(PRIM), "PhysioImageAPI")
    np.testing.assert_array_equal(np.reshape(details[attribute], voxels.shape), voxels)


def test_only_listed_dicom_details_are_copied(tmp_path: Path) -> None:
    """The series description is; names, identifiers, dates and UIDs are not."""
    image = _image(_voxels())
    metadata = image.GetMetaDataDictionary()
    for tag, value in {
        "0008|103e": "CHEST ANGIO 1.0",
        "0008|0060": "CT",
        "0018|0060": "120 ",
        "0028|1050": "40\\-600",
        "0028|1051": "400\\1500",
        "0018|1151": "not a number",
        "0010|0010": "DOE^JANE",
        "0010|0020": "12345",
        "0008|0020": "20260101",
        "0020|000d": "1.2.840.1",
    }.items():
        metadata[tag] = value
    path = tmp_path / "image.usda"
    ConvertImageToUSD("ct", [image]).add_to_usd(path)
    stage = Usd.Stage.Open(str(path))
    prim = stage.GetPrimAtPath(PRIM)
    assert read_attributes(prim, "PhysioDicomAPI") == {
        "modality": "CT",
        "series_description": "CHEST ANGIO 1.0",
        "kvp_kv": 120.0,
        "window_center": 40.0,
        "window_width": 400.0,
    }
    # The first window of the image is the one shown first.
    display = read_attributes(prim, "PhysioImageDisplayAPI")
    assert display == {"window_center": 40.0, "window_width": 400.0}
    text = path.read_text(encoding="utf-8")
    for private in ("DOE", "12345", "20260101", "1.2.840.1"):
        assert private not in text


@pytest.mark.parametrize(
    ("character_set", "expected"),
    [("ISO_IR 100", "SCHÄDEL"), ("ISO_IR 144", "SCH\ufffdDEL")],
)
def test_details_that_are_not_utf_8_are_written(
    character_set: str, expected: str, tmp_path: Path
) -> None:
    """ITK gives the bytes of such text as surrogates, which USD refuses."""
    image = _image(_voxels())
    metadata = image.GetMetaDataDictionary()
    metadata["0008|0005"] = character_set
    metadata["0008|0060"] = "CT"
    metadata["0008|103e"] = "SCHXDEL "
    dicom_file = tmp_path / "image.dcm"
    itk.imwrite(image, str(dicom_file))
    content = dicom_file.read_bytes()
    assert content.count(b"SCHXDEL ") == 1
    dicom_file.write_bytes(content.replace(b"SCHXDEL ", b"SCH\xc4DEL "))
    details = ConvertImageToUSD.read_dicom_details(dicom_file)
    assert details["modality"] == "CT"
    assert details["series_description"] == expected
    path = ConvertImageToUSD("ct", [dicom_file]).add_to_usd(tmp_path / "image.usd")
    stage = Usd.Stage.Open(path)
    written = read_attributes(stage.GetPrimAtPath(PRIM), "PhysioDicomAPI")
    assert written["series_description"] == expected


def test_text_that_is_decoded_already_is_kept() -> None:
    """An image made in Python has text, whatever its character set says."""
    image = _image(_voxels())
    metadata = image.GetMetaDataDictionary()
    metadata["0008|0005"] = "ISO_IR 100"
    metadata["0008|103e"] = "SCHÄDEL"
    details = ConvertImageToUSD._image_details(image)
    assert details["series_description"] == "SCHÄDEL"


@pytest.mark.parametrize("animated", [False, True])
def test_an_image_in_a_moved_scene_stays_in_its_place(
    animated: bool, tmp_path: Path
) -> None:
    """The transform of /World is not applied to the image as well."""
    image = _image(_voxels(), _oblique())
    path = tmp_path / "scene.usd"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    world = UsdGeom.Xform.Define(stage, "/World")
    world.AddRotateXOp().Set(30.0)
    translate = world.AddTranslateOp()
    if animated:
        translate.Set(Gf.Vec3d(1.0, 2.0, 3.0), 0.0)
        translate.Set(Gf.Vec3d(4.0, 5.0, 6.0), 2.0)
    else:
        translate.Set(Gf.Vec3d(1.0, 2.0, 3.0))
    stage.Save()
    ConvertImageToUSD("ct", [image]).add_to_usd(path)
    alone = ConvertImageToUSD("ct", [image]).add_to_usd(tmp_path / "alone.usd")
    moved, still = (Usd.Stage.Open(str(file)) for file in (path, alone))
    for time in (Usd.TimeCode.Default(), Usd.TimeCode(0.0), Usd.TimeCode(2.0)):
        actual, expected = (
            np.array(
                UsdGeom.XformCache(time).GetLocalToWorldTransform(
                    stage.GetPrimAtPath(PRIM)
                )
            )
            for stage in (moved, still)
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_gating_details_are_those_of_each_phase(tmp_path: Path) -> None:
    images = []
    for index in range(3):
        image = _image(_voxels(index))
        image.GetMetaDataDictionary()["0018|1060"] = str(80 * index)
        images.append(image)
    path = ConvertImageToUSD("ct", images, [0.0, 0.1, 0.2]).add_to_usd(
        tmp_path / "image.usd"
    )
    stage = Usd.Stage.Open(path)
    trigger = stage.GetPrimAtPath(PRIM).GetAttribute("physio:dicom:trigger_time_ms")
    assert [trigger.Get(code) for code in trigger.GetTimeSamples()] == [0, 80, 160]


def test_a_replaced_image_leaves_nothing_in_the_file(tmp_path: Path) -> None:
    """The file does not grow, and a refused image does not touch it."""
    path = tmp_path / "image.usd"
    voxels = np.random.default_rng(0).integers(-1000, 3000, (40, 50, 60))
    image = _image(voxels.astype(np.int16))
    ConvertImageToUSD("ct", [image]).add_to_usd(path)
    size = path.stat().st_size
    ConvertImageToUSD("ct", [image]).add_to_usd(path)
    assert path.stat().st_size < 1.05 * size
    before = path.read_bytes()
    other = _image(_voxels())
    with pytest.raises(ValueError, match="different grids"):
        ConvertImageToUSD("ct", [image, other], [0.0, 1.0]).add_to_usd(path)
    assert path.read_bytes() == before
    assert [entry.name for entry in tmp_path.iterdir()] == ["image.usd"]


def test_a_replacement_that_fails_keeps_the_old_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file has the old image until the new one is complete."""
    path = tmp_path / "image.usd"
    ConvertImageToUSD("ct", [_image(_voxels())]).add_to_usd(path)
    before = path.read_bytes()
    replacement = ConvertImageToUSD(
        "ct", [_image(_voxels(1)), _image(_voxels(2))], [0.0, 1.0]
    )
    write_phase = replacement._write_phase

    def fail_at_the_second(prim: Any, index: int, *rest: Any) -> None:
        if index:
            raise OSError("The disk is full")
        write_phase(prim, index, *rest)

    monkeypatch.setattr(replacement, "_write_phase", fail_at_the_second)
    with pytest.raises(OSError, match="disk is full"):
        replacement.add_to_usd(path)
    assert path.read_bytes() == before
    assert [entry.name for entry in tmp_path.iterdir()] == ["image.usd"]


def test_a_4d_image_changes_with_the_clock_of_the_file(tmp_path: Path) -> None:
    """Phases of a beat, starting at 25%, in a file of another frame rate."""
    path = tmp_path / "scene.usd"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(20.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(19)
    stage.GetRootLayer().Save()
    del stage

    percent = [0.0, 25.0, 50.0, 75.0]
    times = ConvertImageToUSD.phase_times(percent, 0.8, phase_at_zero_percent=25.0)
    assert times == pytest.approx([0.6, 0.0, 0.2, 0.4])
    phases = [_voxels(seed) for seed in range(4)]
    convert = ConvertImageToUSD("ct", [_image(p) for p in phases], times)
    convert.set_phases(percent, source_times_s=[0.0, 0.2, 0.4, 0.6])
    convert.add_to_usd(path)

    stage = Usd.Stage.Open(str(path))
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0, 19)
    prim = stage.GetPrimAtPath(PRIM)
    voxels = prim.GetAttribute("physio:image:voxels")
    assert voxels.GetTimeSamples() == pytest.approx([0, 4, 8, 12])
    for time_s, at, values in zip(times, percent, phases):
        code = 20.0 * time_s
        np.testing.assert_array_equal(
            np.reshape(voxels.Get(code), values.shape), values
        )
        assert prim.GetAttribute("physio:image:phase_percent").Get(code) == at


def test_wrong_input_is_refused(tmp_path: Path) -> None:
    images = [_image(_voxels()), _image(_voxels())]
    with pytest.raises(ValueError, match="time of each phase"):
        ConvertImageToUSD("ct", images)
    with pytest.raises(ValueError, match="different times"):
        ConvertImageToUSD("ct", images, [0.0, 0.0])
    images[1].SetOrigin((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="different grids"):
        ConvertImageToUSD("ct", images, [0.0, 1.0]).add_to_usd(tmp_path / "a.usd")
    convert = ConvertImageToUSD("ct", images[:1])
    with pytest.raises(ValueError, match="width"):
        convert.set_display(window=(0.0, 0.0))
    with pytest.raises(ValueError, match="oblique"):
        convert.set_display(planes=("oblique",))
    with pytest.raises(ValueError, match="patient_name"):
        convert.set_dicom_details({"patient_name": "x"})
    with pytest.raises(ValueError, match="role"):
        convert.set_quantity("attenuation", "[hnsf'U]", role="picture")


@pytest.mark.requires_gpu
def test_the_last_phase_shows_before_the_first_of_a_cycle(tmp_path: Path) -> None:
    """At 17.5% of the beat, the phase of 10% is the one that shows."""
    percent = [10.0 * index for index in range(10)]
    times = ConvertImageToUSD.phase_times(percent, 0.8, phase_at_zero_percent=17.5)
    convert = ConvertImageToUSD("ct", [_image(_voxels(i)) for i in range(10)], times)
    convert.set_phases(percent)
    path = tmp_path / "image.usd"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(20.0)
    stage.SetStartTimeCode(0)
    convert.write(stage)
    del stage
    source = ProcessUSDSource(path)
    (image,) = source.layers()
    viewer = ViewerBase([image])
    viewer.start_s = 0.0  # As when a flow in the file starts there.
    shown = []
    for time_s in (0.0, 0.019, 0.021, 0.7):
        viewer.set_time(time_s)
        shown.append(percent[int(np.argsort(times)[image.index])])
    assert shown == [10.0, 10.0, 20.0, 0.0]
    source.close()


@pytest.mark.requires_gpu
def test_the_viewer_shows_the_image_as_the_file_asks(tmp_path: Path) -> None:
    """Slices, positions, window, phases and unit are those that were written."""
    phases = [_voxels(seed) for seed in range(3)]
    images = [_image(voxels, _oblique()) for voxels in phases]
    convert = ConvertImageToUSD("ct", images, [0.0, 0.5, 1.0])
    convert.set_quantity("attenuation", "[hnsf'U]")
    convert.set_dicom_details({"modality": "CT"})
    convert.set_display(
        planes=("axial", "sagittal"), positions_mm={"axial": 9.0}, window=(40.0, 400.0)
    )
    path = Path(convert.add_to_usd(tmp_path / "image.usd"))
    source = ProcessUSDSource(path)
    layers = source.layers()
    # A file of images alone has nothing else to show.
    assert len(layers) == 1
    image = layers[0]
    assert isinstance(image, VisualizeImageUSD)
    assert image.name == PRIM and image.unit == "[hnsf'U]"
    assert image.details == {"modality": "CT"}
    shown = {plane: state.visible for plane, state in image.planes.items()}
    assert shown == {"axial": True, "coronal": False, "sagittal": True}
    assert image.planes["axial"].position_mm == pytest.approx(9.0)
    assert (image.window_center, image.window_width) == (40.0, 400.0)
    np.testing.assert_allclose(image.times, [0.0, 0.5, 1.0])
    # The place of the voxels in the patient comes back from the file.
    grid = np.eye(4)
    grid[:3, :3] = _oblique() @ np.diag([2.0, 3.0, 4.0])
    grid[:3, 3] = (-10.0, 20.0, 5.0)
    np.testing.assert_allclose(image._to_lps, grid, atol=1e-5)
    for index, voxels in enumerate(phases):
        np.testing.assert_array_equal(image._voxels[index], voxels)
    source.close()
