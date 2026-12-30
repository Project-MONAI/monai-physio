"""Tests for the appearance and object-naming behavior of the VTK-to-USD workflow.

Synthetic meshes only - no segmentation or image data required.
"""

from pathlib import Path
from typing import Any, Optional, cast

import numpy as np
import pytest
import pyvista as pv
from numpy.typing import NDArray
from pxr import Usd, UsdGeom, UsdShade

from monai_physio import ProcessUSD, SegmentHeartSimpleware, WorkflowConvertVTKToUSD
from monai_physio.cli import convert_vtk_to_usd
from monai_physio.usd_schema import read_attributes


def _labeled_sphere(
    center: tuple[float, float, float],
    label_name: str,
    group: Optional[str] = None,
) -> pv.PolyData:
    """Return a sphere annotated the way WorkflowConvertImageToVTK annotates one."""
    surface = pv.Sphere(radius=1.0, center=center, theta_resolution=8, phi_resolution=8)
    surface.field_data["SegmentationLabelNames"] = np.array([label_name])
    if group is not None:
        surface.field_data["AnatomyGroup"] = np.array([group])
    return surface


def _two_structure_frame(theta_resolution: int) -> pv.PolyData:
    """Return one frame holding two structures tagged per cell by label id.

    *theta_resolution* varies the triangulation, so a series built from several
    frames shares neither point count nor face count -- the case of surfaces
    contoured independently per frame rather than propagated by registration.
    """
    parts = []
    for label_id, center in ((1, (0.0, 0.0, 0.0)), (5, (5.0, 0.0, 0.0))):
        part = pv.Sphere(
            radius=1.0,
            center=center,
            theta_resolution=theta_resolution,
            phi_resolution=8,
        )
        part.cell_data["SegmentationLabelIds"] = np.full(
            part.n_cells, label_id, dtype=np.int32
        )
        parts.append(part)
    return cast(pv.PolyData, pv.merge(parts, merge_points=False))


def _bound_material_path(stage: Usd.Stage, mesh_path: str) -> str:
    prim = stage.GetPrimAtPath(mesh_path)
    assert prim.IsValid(), f"Missing prim: {mesh_path}"
    binding = UsdShade.MaterialBindingAPI(prim).GetDirectBinding()
    return str(binding.GetMaterialPath())


class TestAnatomyAppearance:
    """Per-structure materials must follow the structure names on the meshes."""

    def test_label_names_drive_prim_names_and_materials(self, tmp_path: Path) -> None:
        """Each labeled mesh becomes its own prim with its own anatomy material."""
        meshes = [
            _labeled_sphere((0.0, 0.0, 0.0), "highres_myocardium"),
            _labeled_sphere((3.0, 0.0, 0.0), "highres_ventricle_left"),
        ]

        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("anatomy")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=meshes, usd_project_name="heart", output_directory=tmp_path
        )

        stage = Usd.Stage.Open(result["usd_file"])
        # separate_by_connectivity defaults to True, and each sphere is a
        # single connected component, so every object gains one "_object1" part.
        myocardium = _bound_material_path(
            stage, "/World/heart/highres_myocardium_object1"
        )
        ventricle = _bound_material_path(
            stage, "/World/heart/highres_ventricle_left_object1"
        )
        assert myocardium.endswith("OmniSurface_Myocardium")
        assert ventricle.endswith("OmniSurface_Ventricle_Left")

    def test_hyphenated_project_name_still_gets_post_processed(
        self, tmp_path: Path
    ) -> None:
        """usd_project_name may sanitize to a different USD identifier.

        ConvertVTKToUSD turns a "-" into "_" for the actual root prim path it
        writes; the post-process step that finds mesh prims to apply
        appearance to must look under that same sanitized name, not the raw
        usd_project_name, or it finds nothing and silently skips appearance.
        """
        mesh = _labeled_sphere((0.0, 0.0, 0.0), "highres_myocardium")

        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("anatomy")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=[mesh],
            usd_project_name="Chest-CT_pred",
            output_directory=tmp_path,
        )

        stage = Usd.Stage.Open(result["usd_file"])
        material = _bound_material_path(
            stage, "/World/Chest_CT_pred/highres_myocardium_object1"
        )
        assert material.endswith("OmniSurface_Myocardium")

    def test_explicit_anatomy_type_overrides_names(self, tmp_path: Path) -> None:
        """A caller-supplied anatomy_type still paints every object the same."""
        meshes = [
            _labeled_sphere((0.0, 0.0, 0.0), "highres_myocardium"),
            _labeled_sphere((3.0, 0.0, 0.0), "highres_ventricle_left"),
        ]

        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("anatomy")
        workflow.set_anatomy_type("heart")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=meshes, usd_project_name="heart", output_directory=tmp_path
        )

        stage = Usd.Stage.Open(result["usd_file"])
        for name in ("highres_myocardium", "highres_ventricle_left"):
            material = _bound_material_path(stage, f"/World/heart/{name}_object1")
            assert material.endswith("OmniSurface_Heart")

    def test_unmatched_name_falls_back_to_group(self, tmp_path: Path) -> None:
        """No material is named "rib_left_3", so its anatomy group decides."""
        meshes = [
            _labeled_sphere((0.0, 0.0, 0.0), "rib_left_3", group="bone"),
            _labeled_sphere((3.0, 0.0, 0.0), "vertebrae_T7", group="bone"),
        ]

        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("anatomy")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=meshes, usd_project_name="chest", output_directory=tmp_path
        )

        stage = Usd.Stage.Open(result["usd_file"])
        for name in ("rib_left_3", "vertebrae_T7"):
            material = _bound_material_path(stage, f"/World/chest/{name}_object1")
            assert material.endswith("OmniSurface_Bone")

    def test_structure_name_wins_over_group(self, tmp_path: Path) -> None:
        """A structure with its own material must not collapse onto its group."""
        mesh = _labeled_sphere((0.0, 0.0, 0.0), "highres_myocardium", group="heart")

        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("anatomy")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=[mesh], usd_project_name="heart", output_directory=tmp_path
        )

        stage = Usd.Stage.Open(result["usd_file"])
        material = _bound_material_path(
            stage, "/World/heart/highres_myocardium_object1"
        )
        assert material.endswith("OmniSurface_Myocardium")

    def test_unmatched_name_falls_back_to_other(self, tmp_path: Path) -> None:
        """A mesh whose name matches no anatomy still gets a material."""
        mesh = _labeled_sphere((0.0, 0.0, 0.0), "calibration_phantom")

        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("anatomy")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=[mesh], usd_project_name="scan", output_directory=tmp_path
        )

        stage = Usd.Stage.Open(result["usd_file"])
        material = _bound_material_path(
            stage, "/World/scan/calibration_phantom_object1"
        )
        assert material.endswith("OmniSurface_Other")

    def test_unlabeled_meshes_keep_positional_names(self, tmp_path: Path) -> None:
        """Without SegmentationLabelNames, naming stays {project}_{index}."""
        meshes = [
            pv.Sphere(radius=1.0, theta_resolution=8, phi_resolution=8),
            pv.Sphere(
                radius=1.0, center=(3.0, 0.0, 0.0), theta_resolution=8, phi_resolution=8
            ),
        ]

        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("anatomy")
        workflow.set_anatomy_type("heart")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=meshes, usd_project_name="scan", output_directory=tmp_path
        )

        stage = Usd.Stage.Open(result["usd_file"])
        assert stage.GetPrimAtPath("/World/scan/scan_0_object1").IsValid()
        assert stage.GetPrimAtPath("/World/scan/scan_1_object1").IsValid()


class TestLabelTimeSeries:
    """label_names keeps structure identity across the frames of a series."""

    def test_label_names_produce_per_structure_animated_prims(
        self, tmp_path: Path
    ) -> None:
        """Each label becomes one prim, grouped and painted by the taxonomy."""
        frames = [_two_structure_frame(resolution) for resolution in (8, 9, 10)]
        segmenter = SegmentHeartSimpleware()

        workflow = WorkflowConvertVTKToUSD(
            segmenter=segmenter,
        )
        workflow.set_appearance("anatomy")
        workflow.set_label_names({1: "left_ventricle", 5: "myocardium"})
        result = workflow.process(
            input_meshes=frames, usd_project_name="pm0001", output_directory=tmp_path
        )

        stage = Usd.Stage.Open(result["usd_file"])
        ventricle_path = "/World/pm0001/heart/left_ventricle"
        myocardium_path = "/World/pm0001/heart/myocardium"

        # "left_ventricle" matches no material of its own, so it lands on the
        # heart group's; "myocardium" has one.
        assert _bound_material_path(stage, ventricle_path).endswith("OmniSurface_Heart")
        assert _bound_material_path(stage, myocardium_path).endswith(
            "OmniSurface_Myocardium"
        )

        for mesh_path in (ventricle_path, myocardium_path):
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(mesh_path))
            assert mesh.GetPointsAttr().GetTimeSamples() == [0.0, 1.0, 2.0]

    def test_per_cell_labels_are_found_without_label_names(
        self, tmp_path: Path
    ) -> None:
        """The ids on the meshes are enough; the taxonomy supplies the names."""
        workflow = WorkflowConvertVTKToUSD(
            segmenter=SegmentHeartSimpleware(),
        )
        workflow.set_appearance("anatomy")
        result = workflow.process(
            input_meshes=[_two_structure_frame(8), _two_structure_frame(9)],
            usd_project_name="pm0002",
            output_directory=tmp_path,
        )

        stage = Usd.Stage.Open(result["usd_file"])
        assert stage.GetPrimAtPath("/World/pm0002/heart/left_ventricle").IsValid()
        assert stage.GetPrimAtPath("/World/pm0002/heart/myocardium").IsValid()

    def test_static_merge_splits_a_labeled_mesh_by_structure(
        self, tmp_path: Path
    ) -> None:
        """One merged surface must not collapse onto a single static prim."""
        workflow = WorkflowConvertVTKToUSD(
            segmenter=SegmentHeartSimpleware(),
        )
        workflow.set_appearance("anatomy")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=[_two_structure_frame(8)],
            usd_project_name="patient",
            output_directory=tmp_path,
        )

        stage = Usd.Stage.Open(result["usd_file"])
        assert stage.GetPrimAtPath("/World/patient/heart/left_ventricle").IsValid()
        assert stage.GetPrimAtPath("/World/patient/heart/myocardium").IsValid()
        assert not stage.GetPrimAtPath("/World/patient/patient_0_object1").IsValid(), (
            "Per-object naming used despite the per-cell label array"
        )

    def test_unlabeled_meshes_still_name_per_object(self, tmp_path: Path) -> None:
        """Without the per-cell array, naming falls back to the old path."""
        workflow = WorkflowConvertVTKToUSD(
            segmenter=SegmentHeartSimpleware(),
        )
        workflow.set_appearance("anatomy")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=[_labeled_sphere((0.0, 0.0, 0.0), "highres_myocardium")],
            usd_project_name="heart",
            output_directory=tmp_path,
        )

        stage = Usd.Stage.Open(result["usd_file"])
        material = _bound_material_path(
            stage, "/World/heart/highres_myocardium_object1"
        )
        assert material.endswith("OmniSurface_Myocardium")

    def test_nameless_labels_fall_back_to_per_object(self, tmp_path: Path) -> None:
        """Without a segmenter the ids name nothing, so splitting on them would
        replace "scan_0" with "label_1" and gain nothing."""
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("anatomy")
        workflow.set_anatomy_type("heart")
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=[_two_structure_frame(8)],
            usd_project_name="scan",
            output_directory=tmp_path,
        )

        stage = Usd.Stage.Open(result["usd_file"])
        assert stage.GetPrimAtPath("/World/scan/scan_0_object1").IsValid()
        assert not stage.GetPrimAtPath("/World/scan/heart/label_1").IsValid()

    def test_several_labeled_static_meshes_raise(self, tmp_path: Path) -> None:
        """Two static objects holding the same labels would collide on one path."""
        workflow = WorkflowConvertVTKToUSD(
            segmenter=SegmentHeartSimpleware(),
        )
        workflow.set_appearance("anatomy")
        workflow.set_static_merge(True)
        with pytest.raises(ValueError, match="static_merge with mask_ids"):
            workflow.process(
                input_meshes=[_two_structure_frame(8), _two_structure_frame(9)],
                usd_project_name="pm0003",
                output_directory=tmp_path,
            )


class TestSolidAppearance:
    """Edits made on the converter's stage reach the file once it is saved."""

    def test_solid_color_is_saved_to_file(self, tmp_path: Path) -> None:
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("solid")
        workflow.set_solid_color((0.0, 1.0, 0.0))
        workflow.set_static_merge(True)
        result = workflow.process(
            input_meshes=[_labeled_sphere((0.0, 0.0, 0.0), "blob")],
            usd_project_name="solid",
            output_directory=tmp_path,
        )

        stage = ProcessUSD().open_stage(result["usd_file"])
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/World/solid/blob_object1"))
        colors = np.asarray(mesh.GetDisplayColorPrimvar().Get())
        assert np.allclose(colors, [0.0, 1.0, 0.0])


class TestProgress:
    """Progress runs from 0 to 1, conversion first and one step per mesh."""

    def test_progress_sees_conversion_and_each_mesh(self, tmp_path: Path) -> None:
        calls: list[tuple[float, str]] = []
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_appearance("solid")
        workflow.set_static_merge(True)
        workflow.set_progress_callback(
            lambda fraction, message: calls.append((fraction, message))
        )
        workflow.process(
            input_meshes=[
                _labeled_sphere((0.0, 0.0, 0.0), "a"),
                _labeled_sphere((5.0, 0.0, 0.0), "b"),
            ],
            usd_project_name="progress",
            output_directory=tmp_path,
        )

        fractions = [fraction for fraction, _ in calls]
        assert fractions == sorted(fractions)
        assert fractions[0] == 0.0
        assert fractions[-1] == 1.0
        messages = [message for _, message in calls]
        assert messages[0].startswith("converting 2 mesh(es)")
        assert sum(m.startswith("solid appearance: /World/") for m in messages) == 2


class TestSettings:
    """Settings are validated when set and kept across process() calls."""

    def test_invalid_settings_raise(self, tmp_path: Path) -> None:
        workflow = WorkflowConvertVTKToUSD()
        with pytest.raises(ValueError, match="appearance"):
            workflow.set_appearance(cast(Any, "glossy"))
        with pytest.raises(ValueError, match="frames_per_second"):
            workflow.set_frames_per_second(0.0)
        workflow.set_separate_by_cell_type(True)
        with pytest.raises(ValueError, match="cannot both be True"):
            workflow.process(
                input_meshes=[pv.Sphere()],
                usd_project_name="both",
                output_directory=tmp_path,
            )

    def test_one_workflow_converts_several_inputs(self, tmp_path: Path) -> None:
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_static_merge(True)
        first = workflow.process(
            input_meshes=[pv.Sphere()],
            usd_project_name="first",
            output_directory=tmp_path,
        )
        second = workflow.process(
            input_meshes=[pv.Cube()],
            usd_project_name="second.usda",
            output_directory=tmp_path,
        )
        assert Path(first["usd_file"]).name == "first.usd"
        assert Path(second["usd_file"]).name == "second.usda"


def _box(size: int = 3, /, **arrays: Any) -> pv.ImageData:
    """A grid of 3 x 3 points, *size* times, 10 mm apart, with arrays at them."""
    grid = pv.ImageData(dimensions=(3, 3, size), spacing=(10.0, 10.0, 10.0))
    for name, values in arrays.items():
        grid.point_data[name] = values
    return grid


def _tetrahedra(**arrays: NDArray[Any]) -> pv.UnstructuredGrid:
    """The same points as the corners of tetrahedra."""
    return cast(
        pv.UnstructuredGrid, _box(**arrays).cast_to_unstructured_grid().triangulate()
    )


def _uniform(*vector: float, count: int = 27) -> NDArray[np.float32]:
    """One vector at each of the points."""
    return np.tile(np.array(vector, np.float32), (count, 1))


def _convert(
    workflow: WorkflowConvertVTKToUSD,
    meshes: list[Any],
    folder: Path,
    time_codes: Optional[list[float]] = None,
) -> Usd.Stage:
    result = workflow.process(
        input_meshes=meshes,
        usd_project_name="scene.usda",
        output_directory=folder,
        time_codes=time_codes,
    )
    return Usd.Stage.Open(result["usd_file"])


def _field(stage: Usd.Stage, name: str, field: str, time: float = 0.0) -> Any:
    """The vectors of a field, in the axes of the file."""
    primvars = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(f"/World/Fields/{name}"))
    return np.asarray(primvars.GetPrimvar(f"physio:{field}").Get(time))


class TestFields:
    """A velocity or displacement is kept as a field, unless that is turned off."""

    @pytest.mark.parametrize(
        ("array", "field", "factor"),
        [
            ("velocity_m_s", "velocity_m_s", 1.0),
            ("Velocity (mm/s)", "velocity_m_s", 1e-3),
            ("velocity", "velocity_m_s", 1.0),
            ("displacement_m", "displacement_m", 1.0),
            ("displacement", "displacement_m", 1e-3),
        ],
    )
    def test_the_unit_of_an_image_follows_from_the_name(
        self, tmp_path: Path, array: str, field: str, factor: float
    ) -> None:
        """An image gives the field alone, without the surface of its box."""
        grid = _box(**{array: _uniform(1.0, 2.0, 3.0)})
        stage = _convert(WorkflowConvertVTKToUSD(), [grid], tmp_path)
        np.testing.assert_allclose(
            _field(stage, "scene", field),
            factor * np.tile([1.0, 3.0, -2.0], (27, 1)),
            rtol=1e-6,
        )
        prim = stage.GetPrimAtPath("/World/Fields/scene")
        assert tuple(read_attributes(prim, "PhysioGridAPI")["dimensions"]) == (3, 3, 3)
        assert not [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Gprim)]

    def test_tetrahedra_give_their_surface_and_their_field(
        self, tmp_path: Path
    ) -> None:
        """The surface is the one that is written without fields."""
        frames = [_tetrahedra(velocity_m_s=_uniform(v, 0.0, 0.0)) for v in (1.0, 2.0)]
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_frames_per_second(10.0)
        stage = _convert(workflow, frames, tmp_path / "with", [0.0, 5.0])
        prim = stage.GetPrimAtPath("/World/Fields/scene")
        assert prim.IsA(UsdGeom.TetMesh)
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:velocity_m_s")
        assert primvar.GetTimeSamples() == [0.0, 5.0]
        for time, speed in ((0.0, 1.0), (5.0, 2.0)):
            np.testing.assert_array_equal(
                _field(stage, "scene", "velocity_m_s", time), _uniform(speed, 0.0, 0.0)
            )
        workflow.set_export_fields(False)
        plain = _convert(workflow, frames, tmp_path / "without", [0.0, 5.0])
        assert not plain.GetPrimAtPath("/World/Fields")
        assert plain.GetTimeCodesPerSecond() == stage.GetTimeCodesPerSecond() == 10.0
        for one in (stage, plain):
            assert (one.GetStartTimeCode(), one.GetEndTimeCode()) == (0.0, 5.0)

        def surfaces(stage: Usd.Stage) -> str:
            project = "/World/scene"
            layer = stage.GetRootLayer()
            assert layer.GetPrimAtPath(project).nameChildren
            return str(layer.GetPrimAtPath(project).GetAsText())

        assert surfaces(stage) == surfaces(plain)

    def test_an_image_without_fields_is_converted_as_its_box(
        self, tmp_path: Path
    ) -> None:
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_export_fields(False)
        grid = _box(velocity_m_s=_uniform(1.0, 0.0, 0.0))
        stage = _convert(workflow, [grid], tmp_path)
        assert not stage.GetPrimAtPath("/World/Fields")
        assert [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)]

    def test_a_surface_with_a_velocity_has_no_field(self, tmp_path: Path) -> None:
        sphere = pv.Sphere()
        sphere.point_data["velocity_m_s"] = np.ones((sphere.n_points, 3), np.float32)
        stage = _convert(WorkflowConvertVTKToUSD(), [sphere], tmp_path)
        assert not stage.GetPrimAtPath("/World/Fields")

    def test_an_array_of_any_name_can_be_the_field(self, tmp_path: Path) -> None:
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_field("U", "velocity", 0.01)
        frames = [_box(U=_uniform(0.0, 0.0, v)) for v in (100.0, 300.0)]
        stage = _convert(workflow, frames, tmp_path, [0.0, 1.0])
        np.testing.assert_allclose(
            _field(stage, "scene", "velocity_m_s", 1.0), _uniform(0.0, 3.0, 0.0)
        )
        with pytest.raises(ValueError, match="No image or mesh of tetrahedra has"):
            _convert(workflow, [_box(V=_uniform(1.0, 0.0, 0.0))], tmp_path)
        with pytest.raises(ValueError, match="quantity"):
            workflow.set_field("U", "pressure")
        with pytest.raises(ValueError, match="factor"):
            workflow.set_field("U", "velocity", 0.0)

    def test_each_object_of_a_static_merge_has_its_own_field(
        self, tmp_path: Path
    ) -> None:
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_static_merge(True)
        meshes = [
            _box(displacement_mm=_uniform(5.0, 0.0, 0.0)),
            pv.Sphere(),
            _tetrahedra(velocity_m_s=_uniform(0.0, 0.0, 1.0)),
        ]
        for mesh, name in zip(meshes, ("flow", "wall", "lumen")):
            mesh.field_data["SegmentationLabelNames"] = np.array([name])
        stage = _convert(workflow, meshes, tmp_path)
        fields = stage.GetPrimAtPath("/World/Fields").GetChildren()
        assert [prim.GetName() for prim in fields] == ["flow", "lumen"]
        np.testing.assert_allclose(
            _field(stage, "flow", "displacement_m"), _uniform(0.005, 0.0, 0.0)
        )
        np.testing.assert_allclose(
            _field(stage, "lumen", "velocity_m_s"), _uniform(0.0, 1.0, 0.0)
        )
        surfaces = {
            prim.GetName().removesuffix("_object1")
            for prim in stage.Traverse()
            if prim.IsA(UsdGeom.Mesh)
        }
        assert surfaces == {"wall", "lumen"}

    def test_a_series_of_images_has_the_clock_of_the_workflow(
        self, tmp_path: Path
    ) -> None:
        """No surface is converted that would set it."""
        frames = [_box(velocity_m_s=_uniform(v, 0.0, 0.0)) for v in (1.0, 2.0, 3.0)]
        stage = _convert(WorkflowConvertVTKToUSD(), frames, tmp_path)
        assert stage.GetTimeCodesPerSecond() == 60.0
        assert (stage.GetStartTimeCode(), stage.GetEndTimeCode()) == (0.0, 2.0)
        prim = stage.GetPrimAtPath("/World/Fields/scene")
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("physio:velocity_m_s")
        assert primvar.GetTimeSamples() == [0.0, 1.0, 2.0]

    @pytest.mark.parametrize(
        ("case", "reason"),
        [
            ("missing", "in every frame"),
            ("one slice", "two points or more"),
            ("sizes", "differ in size"),
            ("kinds", "mix grids and tetrahedra"),
            ("quantities", "in every frame"),
            ("times", "different times"),
            ("gap", "not finite"),
            ("zero", "zero everywhere"),
        ],
    )
    def test_what_cannot_be_a_field_is_converted_as_without_fields(
        self,
        case: str,
        reason: str,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A warning says why there is no field."""
        velocity = _uniform(1.0, 0.0, 0.0)
        gap = velocity.copy()
        gap[3] = np.nan
        box = _box(velocity_m_s=velocity)
        frames: list[Any] = {
            "missing": [_tetrahedra(velocity_m_s=velocity), _tetrahedra()],
            "one slice": [_box(1, velocity_m_s=velocity[:9])],
            "sizes": [box, _box(2, velocity_m_s=velocity[:18])],
            "kinds": [box, _tetrahedra(velocity_m_s=velocity)],
            "quantities": [box, _box(displacement_mm=velocity)],
            "times": [box, box.copy()],
            "gap": [_box(velocity_m_s=gap)],
            "zero": [_box(velocity_m_s=0.0 * velocity)],
        }[case]
        times = [1.0, 1.0] if case == "times" else None
        written = []
        for export_fields in (True, False):
            workflow = WorkflowConvertVTKToUSD()
            workflow.set_export_fields(export_fields)
            workflow.logger.addHandler(caplog.handler)
            try:
                stage = _convert(workflow, frames, tmp_path / str(export_fields), times)
            finally:
                workflow.logger.removeHandler(caplog.handler)
            written.append(stage.GetRootLayer().ExportToString())
        assert written[0] == written[1]
        (line, *_) = [x for x in caplog.messages if "Writing no field" in x]
        assert reason in line

    def test_a_chosen_field_that_cannot_be_written_is_an_error(
        self, tmp_path: Path
    ) -> None:
        """It is found before the file of that name is replaced."""
        workflow = WorkflowConvertVTKToUSD()
        _convert(workflow, [_box(U=_uniform(1.0, 0.0, 0.0))], tmp_path)
        before = (tmp_path / "scene.usda").read_bytes()
        workflow.set_field("U", "velocity")
        for values, reason in (
            (_uniform(np.nan, 0.0, 0.0), "not finite"),
            (np.ones(27, np.float32), "has the vectors U"),
        ):
            with pytest.raises(ValueError, match=reason):
                _convert(workflow, [_box(U=values)], tmp_path)
        assert (tmp_path / "scene.usda").read_bytes() == before

    def test_a_project_with_fields_cannot_take_their_place(
        self, tmp_path: Path
    ) -> None:
        """A field would replace the surface of the same name."""
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_static_merge(True)
        workflow.set_separate_by_connectivity(False)
        mesh = _tetrahedra(velocity_m_s=_uniform(1.0, 0.0, 0.0))
        with pytest.raises(ValueError, match="cannot be called Fields"):
            workflow.process([mesh], "Fields.usd", tmp_path)
        assert not list(tmp_path.iterdir())
        for static_merge, export_fields in ((True, False), (False, True)):
            workflow.set_static_merge(static_merge)
            workflow.set_export_fields(export_fields)
            folder = tmp_path / str(static_merge)
            path = workflow.process([mesh], "Fields.usd", folder)["usd_file"]
            stage = Usd.Stage.Open(path)
            kinds = [prim.GetTypeName() for prim in stage.Traverse()]
            assert kinds.count("Mesh") == 1
            assert kinds.count("TetMesh") == int(export_fields)

    def test_the_objects_of_a_static_merge_keep_their_names(
        self, tmp_path: Path
    ) -> None:
        """The place of an object in the input names it if nothing else does."""
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_static_merge(True)
        workflow.set_separate_by_connectivity(False)
        flow = _box(velocity_m_s=_uniform(1.0, 0.0, 0.0))

        def names(meshes: list[Any], given: Optional[list[str]] = None) -> list[str]:
            result = workflow.process(
                meshes, "Chest-CT_pred.usda", tmp_path, object_names=given
            )
            stage = Usd.Stage.Open(result["usd_file"])
            fields = stage.GetPrimAtPath("/World/Fields")
            found = [*fields.GetChildren()] if fields else []
            found += [prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)]
            return [prim.GetName() for prim in found]

        spheres = [pv.Sphere(), pv.Sphere(center=(9.0, 0.0, 0.0))]
        assert names(spheres) == ["Chest_CT_pred_0", "Chest_CT_pred_1"]
        assert names([flow, *spheres]) == [f"Chest_CT_pred_{i}" for i in range(3)]
        assert names([flow, pv.Sphere()], ["a", "b"]) == ["a", "b"]
        with pytest.raises(ValueError, match="object_names length"):
            names([flow, pv.Sphere()], ["a"])
        # Names that USD allows stay as they are.
        assert names([flow, flow.copy()], ["a", "a_"]) == ["a", "a_"]
        with pytest.raises(ValueError, match="Several fields would be named a_b"):
            names([flow, flow.copy()], ["a-b", "a_b"])

    def test_a_field_does_not_rename_the_surfaces(self, tmp_path: Path) -> None:
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_static_merge(True)
        workflow.set_separate_by_connectivity(False)
        meshes = [_box(velocity_m_s=_uniform(1.0, 0.0, 0.0)), pv.Sphere()]
        for export in (True, False):
            workflow.set_export_fields(export)
            result = workflow.process(meshes, "Heart__CT", tmp_path / str(export))
            stage = Usd.Stage.Open(result["usd_file"])
            assert stage.GetPrimAtPath("/World/Heart__CT/Heart__CT_1")

    def test_a_merge_with_a_bad_name_or_array_keeps_the_old_file(
        self, tmp_path: Path
    ) -> None:
        """The first object is right in both cases."""
        old = tmp_path / "scene.usd"
        old.write_text("old")
        workflow = WorkflowConvertVTKToUSD()
        workflow.set_static_merge(True)
        workflow.set_field("U", "velocity")
        vectors = _box(U=_uniform(1.0, 0.0, 0.0))
        scalars = _box(U=_uniform(1.0, 0.0, 0.0))
        scalars.point_data["U"] = np.ones(scalars.n_points)
        with pytest.raises(ValueError, match="U"):
            workflow.process([vectors, scalars], "scene", tmp_path)
        with pytest.raises(ValueError, match="'!!!' has no character"):
            workflow.process(
                [vectors, vectors.copy()], "scene", tmp_path, object_names=["a", "!!!"]
            )
        assert old.read_text() == "old"

    def test_times_that_decrease_are_refused(self, tmp_path: Path) -> None:
        """Also if no frame has a surface."""
        flow = _box(velocity_m_s=_uniform(1.0, 0.0, 0.0))
        with pytest.raises(ValueError, match="non-decreasing order"):
            WorkflowConvertVTKToUSD().process(
                [flow, flow.copy()], "flow", tmp_path, time_codes=[1.0, 0.0]
            )
        assert not list(tmp_path.iterdir())

    def test_the_command_line_offers_the_choices(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "box.vtu"
        _tetrahedra(U=_uniform(100.0, 0.0, 0.0)).save(source)

        def run(*options: str) -> Usd.Stage:
            output = tmp_path / f"out{len(options)}.usd"
            arguments = [str(source), "-o", str(output), *options]
            monkeypatch.setattr("sys.argv", ["convert", *arguments])
            assert convert_vtk_to_usd.main() == 0
            return Usd.Stage.Open(str(output))

        assert not run().GetPrimAtPath("/World/Fields")
        chosen = ["--field", "U", "--field-quantity", "velocity"]
        stage = run(*chosen, "--field-scale", "0.01")
        np.testing.assert_allclose(
            _field(stage, "out6", "velocity_m_s"), _uniform(1.0, 0.0, 0.0)
        )
        assert not run("--no-fields").GetPrimAtPath("/World/Fields")
        for wrong in (
            ["--field", "U"],
            ["--field-scale", "0.01"],
            [*chosen, "--no-fields"],
        ):
            with pytest.raises(SystemExit):
                run(*wrong)
