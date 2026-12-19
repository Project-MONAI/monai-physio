"""Tests for WorkflowInferMovement.

A stub stands in for the PhysicsNeMo inference workflow, so the tests exercise
the per-stage predictions, the time-series loop, the image warp, and the USD
export without a trained network.
"""

import json
import weakref
from pathlib import Path
from typing import Any, cast

import itk
import numpy as np
import pytest
import pyvista as pv

from monai_physio import ProcessPhysicsNeMo, WorkflowInferMovement
from monai_physio.process_transforms import ProcessTransforms


class _StubInference:
    """Predicts a uniform displacement proportional to the stage."""

    n_target = 3

    def __init__(self, template_mesh: pv.PolyData, model_directory: Path) -> None:
        self.template_mesh = template_mesh
        self.model_directory = model_directory

    def predict(self, coeffs: np.ndarray, stage: float) -> np.ndarray:
        displacement = np.zeros((self.template_mesh.n_points, 3), dtype=np.float32)
        displacement[:, 2] = 2.0 * stage
        return displacement


def test_process_and_predict_single_return_meshes_without_writing(
    tmp_path: Path,
) -> None:
    """Both predict meshes in memory, displaced by the stub, and write no file."""
    mesh = pv.Octahedron(radius=3)
    mesh_file = tmp_path / "fitted.vtp"
    mesh.save(str(mesh_file))
    coeff_file = tmp_path / "subject.json"
    coeff_file.write_text(json.dumps([0.0, 0.0]), encoding="utf-8")
    phase_files = []
    for index in range(2):
        phase_files.append(tmp_path / f"phase_{index}.vtp")
        mesh.save(str(phase_files[-1]))
    manifest = ProcessPhysicsNeMo.write_manifest(
        "subject_01", mesh_file, coeff_file, phase_files, [0.0, 0.5], tmp_path
    )
    files_before = sorted(tmp_path.rglob("*"))
    workflow = WorkflowInferMovement(cast(Any, _StubInference(mesh, tmp_path)))

    result = workflow.process(manifest, stages=[0.25, 1.0])
    single = workflow.predict_single(coeff_file, 0.5, mesh_file)

    assert result["subject_id"] == "subject_01"
    assert result["stages"] == [0.25, 1.0]
    for stage, stage_mesh in zip(result["stages"], result["stage_meshes"]):
        np.testing.assert_allclose(
            np.asarray(stage_mesh.points)[:, 2] - np.asarray(mesh.points)[:, 2],
            2.0 * stage,
        )
    np.testing.assert_allclose(single["stage_mesh"].points, single["predicted_points"])
    np.testing.assert_allclose(
        single["predicted_points"][:, 2] - np.asarray(mesh.points)[:, 2], 1.0
    )
    assert sorted(tmp_path.rglob("*")) == files_before


@pytest.mark.parametrize("restrict_exterior", [False, True])
def test_time_series_can_release_dense_fields_between_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restrict_exterior: bool
) -> None:
    """A 16-cubed warp checks outputs and reference lifetimes without a network."""
    # Equal-area faces give the same axis-aligned point normals across VTK versions.
    mesh = pv.Octahedron(radius=3)
    mesh_file = tmp_path / "fitted.vtp"
    mesh.save(str(mesh_file))
    coeff_file = tmp_path / "subject.json"
    coeff_file.write_text(json.dumps([0.0, 0.0]), encoding="utf-8")
    values = np.indices((16, 16, 16)).sum(axis=0).astype(np.float32)
    image = itk.image_from_array(values)
    image.SetOrigin([-8.0, -8.0, -8.0])
    mask = itk.image_from_array((values < 24).astype(np.uint8))
    mask.CopyInformation(image)
    workflow = WorkflowInferMovement(cast(Any, _StubInference(mesh, tmp_path)))
    workflow.set_smoothing_sigma_mm(2.0)
    options: dict[str, Any] = {
        "shape_parameters": coeff_file,
        "stages": [0.0, 0.5, 1.0],
        "fitted_reference_mesh": mesh_file,
        "reference_image": image,
        "exterior_mask": mask if restrict_exterior else None,
    }
    kept_progress: list[tuple[float, str]] = []
    workflow.set_progress_callback(lambda f, m: kept_progress.append((f, m)))
    retained = workflow.process_time_series(
        output_directory=tmp_path / "retained", **options
    )
    assert len(retained["transforms"]) == 3

    references: list[Any] = []
    create_field = workflow.create_deformation_field
    transform_image = ProcessTransforms.transform_image

    def track_field(**kwargs: Any) -> dict[str, Any]:
        assert all(ref() is None for ref in references)
        field = create_field(**kwargs)
        references.extend(
            weakref.ref(value)
            for value in field.values()
            if isinstance(value, itk.Image)
        )
        return field

    def track_warp(
        self: ProcessTransforms,
        image: itk.Image,
        transform: Any,
        *args: Any,
        **kwargs: Any,
    ) -> itk.Image:
        result = transform_image(self, image, transform, *args, **kwargs)
        references.extend((weakref.ref(transform), weakref.ref(result)))
        return result

    monkeypatch.setattr(workflow, "create_deformation_field", track_field)
    monkeypatch.setattr(ProcessTransforms, "transform_image", track_warp)
    released_progress: list[tuple[float, str]] = []
    workflow.set_progress_callback(lambda f, m: released_progress.append((f, m)))
    workflow.set_return_transforms(False)
    released = workflow.process_time_series(
        output_directory=tmp_path / "released", **options
    )
    assert released["transforms"] == []
    assert all(ref() is None for ref in references)
    assert released_progress == kept_progress
    for kept_mesh, released_mesh in zip(
        retained["stage_meshes"], released["stage_meshes"]
    ):
        np.testing.assert_array_equal(kept_mesh.points, released_mesh.points)
    for kept_path, released_path in zip(
        retained["warped_images"], released["warped_images"]
    ):
        kept_image = itk.imread(str(kept_path))
        released_image = itk.imread(str(released_path))
        np.testing.assert_array_equal(
            itk.array_from_image(kept_image), itk.array_from_image(released_image)
        )
        np.testing.assert_allclose(kept_image.GetOrigin(), released_image.GetOrigin())
        from monai_physio.process_tests import ProcessTests

        checks = ProcessTests(
            class_name=(
                "movement_time_series_exterior"
                if restrict_exterior
                else "movement_time_series_plain"
            ),
            results_dir=released_path.parent,
        )
        assert checks.compare_result_to_baseline_image(
            released_path.name,
            per_pixel_absolute_error_tol=1e-5,
            total_absolute_error_tol=0.05,
        )


def _octahedron_case(
    tmp_path: Path,
) -> tuple[WorkflowInferMovement, dict[str, Any], itk.Image]:
    """The 16-cubed stub warp above: a workflow, its series options, its mask."""
    mesh = pv.Octahedron(radius=3)
    mesh_file = tmp_path / "fitted.vtp"
    mesh.save(str(mesh_file))
    coeff_file = tmp_path / "subject.json"
    coeff_file.write_text(json.dumps([0.0, 0.0]), encoding="utf-8")
    values = np.indices((16, 16, 16)).sum(axis=0).astype(np.float32)
    image = itk.image_from_array(values)
    image.SetOrigin([-8.0, -8.0, -8.0])
    mask = itk.image_from_array((values < 24).astype(np.uint8))
    mask.CopyInformation(image)
    workflow = WorkflowInferMovement(cast(Any, _StubInference(mesh, tmp_path)))
    workflow.set_smoothing_sigma_mm(2.0)
    options: dict[str, Any] = {
        "shape_parameters": coeff_file,
        "stages": [0.0, 0.5, 1.0],
        "fitted_reference_mesh": mesh_file,
        "reference_image": image,
        "exterior_mask": mask,
    }
    return workflow, options, mask


@pytest.mark.parametrize("direction", ["inverse", "forward"])
def test_zero_displacement_map_covers_every_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direction: str
) -> None:
    """The shared boundary encloses what every stage displaces and the organ.

    The union the map is built from must contain the organ mask and each
    stage's own displaced voxels under the fade ratio, in the direction the
    map is built for, and the map must be zero outside that union.
    """
    workflow, options, mask = _octahedron_case(tmp_path)
    stage_options = {
        key: options[key]
        for key in (
            "shape_parameters",
            "reference_image",
            "fitted_reference_mesh",
            "exterior_mask",
        )
    }
    displaced_by_stage = [
        itk.array_from_image(
            ProcessTransforms.displaced_voxel_mask(
                workflow.stage_transform(
                    stage=stage, direction=cast(Any, direction), **stage_options
                )[0].GetDisplacementField()
            )
        )
        > 0
        for stage in options["stages"]
    ]

    unions: list[np.ndarray] = []
    interior_distance_map = ProcessTransforms.interior_distance_map

    def capture(union: itk.Image) -> itk.Image:
        unions.append(itk.array_from_image(union) > 0)
        return interior_distance_map(union)

    monkeypatch.setattr(
        ProcessTransforms, "interior_distance_map", staticmethod(capture)
    )
    progress: list[float] = []
    workflow.set_progress_callback(lambda f, m: progress.append(f))
    distance_map = workflow.create_zero_displacement_distance_map(
        direction=cast(Any, direction), **options
    )
    assert progress[-1] == 1.0
    assert len(unions) == 1
    union = unions[0]
    if direction == "forward":
        assert np.all(union[itk.array_from_image(mask) > 0])
    for displaced in displaced_by_stage:
        assert np.all(union[displaced])
    assert np.all(itk.array_from_image(distance_map)[~union] == 0.0)


def test_shared_fade_boundary_matches_an_explicit_map(tmp_path: Path) -> None:
    """``set_shared_fade_boundary(True)`` is the map built first and passed in."""
    workflow, options, _ = _octahedron_case(tmp_path)
    series_options = {key: value for key, value in options.items() if key != "stages"}
    distance_map = workflow.create_zero_displacement_distance_map(**options)
    explicit = workflow.process_time_series(
        output_directory=tmp_path / "explicit",
        zero_displacement_distance_map=distance_map,
        stages=options["stages"],
        **series_options,
    )
    progress: list[float] = []
    workflow.set_progress_callback(lambda f, m: progress.append(f))
    workflow.set_shared_fade_boundary(True)
    shared = workflow.process_time_series(
        output_directory=tmp_path / "shared",
        stages=options["stages"],
        **series_options,
    )
    assert progress == sorted(progress)
    assert progress[-1] == 1.0
    for explicit_path, shared_path in zip(
        explicit["warped_images"], shared["warped_images"]
    ):
        np.testing.assert_array_equal(
            itk.array_from_image(itk.imread(str(explicit_path))),
            itk.array_from_image(itk.imread(str(shared_path))),
        )


def test_shared_fade_boundary_rejects_conflicting_or_missing_inputs(
    tmp_path: Path,
) -> None:
    workflow, options, mask = _octahedron_case(tmp_path)
    workflow.set_shared_fade_boundary(True)
    with pytest.raises(ValueError, match="not both"):
        workflow.process_time_series(
            output_directory=tmp_path / "both",
            zero_displacement_distance_map=mask,
            **options,
        )
    without_mask: dict[str, Any] = {**options, "exterior_mask": None}
    with pytest.raises(ValueError, match="needs exterior_mask"):
        workflow.process_time_series(
            output_directory=tmp_path / "no_mask",
            **without_mask,
        )
    with pytest.raises(ValueError, match="needs a stage"):
        workflow.create_zero_displacement_distance_map(**{**options, "stages": []})


def test_process_time_series_reports_each_stage_and_usd(tmp_path: Path) -> None:
    sphere = pv.Sphere(radius=6.0, theta_resolution=16, phi_resolution=16)
    mesh_file = tmp_path / "fitted.vtp"
    sphere.save(str(mesh_file))
    coeff_file = tmp_path / "subject.json"
    coeff_file.write_text(json.dumps([0.0, 0.0]), encoding="utf-8")

    image = itk.image_from_array(np.zeros((20, 20, 20), dtype=np.float32))
    image.SetOrigin([-10.0, -10.0, -10.0])

    calls: list[tuple[float, str]] = []
    stub = cast(Any, _StubInference(sphere, tmp_path))
    workflow = WorkflowInferMovement(stub)
    workflow.set_progress_callback(
        lambda fraction, message: calls.append((fraction, message))
    )
    workflow.set_smoothing_sigma_mm(2.0)
    result = workflow.process_time_series(
        shape_parameters=coeff_file,
        stages=[0.0, 0.5],
        output_directory=tmp_path / "out",
        fitted_reference_mesh=mesh_file,
        reference_image=image,
        usd_project_name="progress",
    )

    assert result["usd_file"] is not None
    fractions = [fraction for fraction, _ in calls]
    assert fractions == sorted(fractions)
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0
    messages = [message for _, message in calls]
    assert any(m.startswith("Stage 0.000 (1/2): predicting") for m in messages)
    assert any(m.startswith("Stage 0.500 (2/2): warping image") for m in messages)
    assert any(m.startswith("USD: ") for m in messages)
    # The USD export is reported after every stage.
    first_usd = next(i for i, m in enumerate(messages) if m.startswith("USD: "))
    assert all(not m.startswith("Stage ") for m in messages[first_usd:])


def test_settings_are_validated_and_shared_by_every_pass(tmp_path: Path) -> None:
    """Bad settings raise when set; good ones reach the stage transform."""
    workflow, options, _ = _octahedron_case(tmp_path)
    for setter, value in (
        ("set_smoothing_sigma_mm", 0.0),
        ("set_slip_layer_mm", -1.0),
        ("set_normal_fade_ratio", float("nan")),
        ("set_displaced_threshold_mm", -0.1),
        ("set_warp_interpolation", "cubic"),
    ):
        with pytest.raises(ValueError):
            getattr(workflow, setter)(value)
    stage_options = {
        key: options[key]
        for key in ("shape_parameters", "reference_image", "fitted_reference_mesh")
    }
    narrow = workflow.stage_transform(stage=1.0, **stage_options)[0]
    workflow.set_smoothing_sigma_mm(4.0)
    wide = workflow.stage_transform(stage=1.0, **stage_options)[0]
    narrow_field = itk.array_from_image(narrow.GetDisplacementField())
    wide_field = itk.array_from_image(wide.GetDisplacementField())
    assert not np.allclose(narrow_field, wide_field)
