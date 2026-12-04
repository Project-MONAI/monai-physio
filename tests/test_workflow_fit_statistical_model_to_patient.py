"""Synthetic tests for model-to-patient workflow helpers."""

from __future__ import annotations

import gc
import inspect
import weakref
from pathlib import Path
from typing import Any

import itk
import numpy as np
import pytest
import pyvista as pv

from monai_physio.segment_heart_simpleware import SegmentHeartSimpleware
from monai_physio.segment_heart_simpleware_trimmed_branches import (
    SegmentHeartSimplewareTrimmedBranches,
)
from monai_physio.workflow_convert_image_to_vtk import WorkflowConvertImageToVTK
from monai_physio.workflow_fit_statistical_model_to_patient import (
    WorkflowFitStatisticalModelToPatient,
)


def test_fitting_grid_crops_before_resampling_and_preserves_labels(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """A 24-cubed grid checks constructor allocation order and label sampling."""
    values = np.zeros((24, 24, 24), dtype=np.float32)
    image = itk.image_from_array(values)
    image.SetSpacing([0.5, 0.5, 2.0])
    labels = np.zeros(values.shape, dtype=np.uint16)
    labels[8:16, 8:16, 8:16] = 301
    labels[10:14, 10:14, 10:14] = 302
    labelmap = itk.image_from_array(labels)
    labelmap.CopyInformation(image)
    model = pv.Sphere(radius=1, center=(6, 6, 24))
    from monai_physio import ProcessImages

    resample = ProcessImages.make_isotropic_image
    sizes = []

    def capture(self: ProcessImages, image: itk.Image, spacing: float = 0) -> itk.Image:
        sizes.append(tuple(itk.size(image)))
        return resample(self, image, spacing)

    monkeypatch.setattr(ProcessImages, "make_isotropic_image", capture)
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=model,
        labelmap_interior_object_ids=[302],
    )
    workflow.set_fitting_crop_margin_mm(1.0)
    workflow.set_fitting_spacing_mm(1.5)
    workflow.prepare_patient(
        patient_models=[model],
        patient_image=image,
        patient_labelmap=labelmap,
    )
    assert sizes == [(12, 12, 10)]
    assert workflow.original_patient_image is image
    assert workflow.patient_labelmap is not None
    assert tuple(workflow.patient_image.GetSpacing()) == (1.5, 1.5, 1.5)
    assert itk.size(workflow.patient_image) == itk.size(workflow.patient_labelmap)
    np.testing.assert_allclose(
        workflow.patient_image.GetOrigin(), workflow.patient_labelmap.GetOrigin()
    )
    assert set(np.unique(itk.array_view_from_image(workflow.patient_labelmap))) == {
        0,
        301,
        302,
    }
    assert workflow.labelmap_interior_object_ids == [302]
    from monai_physio.process_tests import ProcessTests

    checks = ProcessTests(class_name="fitting_grid", results_dir=tmp_path)
    checks.write_result_image(workflow.patient_labelmap, "patient_labels.mha")
    assert checks.compare_result_to_baseline_image("patient_labels.mha")


def test_expanded_fitting_grid_samples_original_labels_outside_ct(
    tmp_path: Path,
) -> None:
    """A 20-cubed labelmap keeps anatomy beyond a 12-cubed CT's extent."""
    image = itk.image_from_array(np.zeros((12, 12, 12), dtype=np.float32))
    labels = np.zeros((20, 20, 20), dtype=np.uint16)
    labels[4:10, 4:10, 8:18] = 301
    labelmap = itk.image_from_array(labels)
    model = pv.Sphere(radius=3, center=(14, 7, 7))
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=model,
    )
    workflow.set_fitting_spacing_mm(2.0)
    workflow.prepare_patient(
        patient_models=[model],
        patient_image=image,
        patient_labelmap=labelmap,
    )
    workflow.set_mask_dilation_mm(2.0)
    reference = workflow._fitting_reference_image(model)
    fitting_labels = workflow._resample_fitting_labelmap(reference)
    sample = fitting_labels.TransformPhysicalPointToIndex([16.0, 6.0, 6.0])
    assert fitting_labels.GetPixel(sample) == 301
    assert itk.size(labelmap) == (20, 20, 20)
    from monai_physio.process_tests import ProcessTests

    checks = ProcessTests(class_name="fitting_grid", results_dir=tmp_path)
    checks.write_result_image(fitting_labels, "expanded_patient_labels.mha")
    assert checks.compare_result_to_baseline_image("expanded_patient_labels.mha")


def test_fitting_registration_grid_contains_aligned_surfaces_and_margin() -> None:
    """A 12-cubed oblique grid must expand for an aligned template outside it."""
    image = itk.image_from_array(np.zeros((12, 12, 12), dtype=np.float32))
    image.SetDirection(
        itk.matrix_from_array(
            np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        )
    )
    patient = pv.Sphere(radius=2, center=(-6, 6, 6))
    aligned = pv.Sphere(radius=3, center=(-14, 6, 6))
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=aligned,
    )
    workflow.set_fitting_spacing_mm(2.0)
    workflow.prepare_patient(
        patient_models=[patient],
        patient_image=image,
    )
    workflow.set_mask_dilation_mm(2.0)
    reference = workflow._fitting_reference_image(aligned)
    points = np.vstack((patient.points, aligned.points))
    direction = itk.array_from_matrix(reference.GetDirection())
    indices = (
        (points - np.asarray(reference.GetOrigin())) @ np.linalg.inv(direction).T
    ) / np.asarray(reference.GetSpacing())
    assert np.all(indices.min(axis=0) >= 10 / 2)
    assert np.all(indices.max(axis=0) <= np.asarray(itk.size(reference)) - 1 - 10 / 2)


def test_pca_distance_map_uses_selected_grid_and_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 16-cubed labelmap exercises real distance-map preparation before PCA."""
    image = itk.image_from_array(np.zeros((16, 16, 16), dtype=np.float32))
    labels = np.zeros((16, 16, 16), dtype=np.uint16)
    labels[4:12, 4:12, 4:12] = 301
    labels[6:10, 6:10, 6:10] = 302
    labelmap = itk.image_from_array(labels)
    model = pv.Sphere(radius=3, center=(8, 8, 8))
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=model,
        labelmap_interior_object_ids=[302],
    )
    workflow.set_fitting_crop_margin_mm(1.0)
    workflow.set_fitting_spacing_mm(2.0)
    workflow.prepare_patient(
        patient_models=[model],
        patient_image=image,
        patient_labelmap=labelmap,
    )
    workflow.icp_template_model_surface = model
    workflow.set_mask_dilation_mm(2.0)
    workflow.set_use_pca_registration(
        True,
        pca_model={"eigenvalues": [1.0], "components": [[0.0]]},
        number_of_pca_components=1,
        use_surface=False,
    )
    captured: dict[str, Any] = {}
    create_distance_map = workflow.labelmap_tools.create_distance_map

    def capture_distance(labels: itk.Image, **kwargs: Any) -> itk.Image:
        captured["exclude_labels"] = kwargs["exclude_labels"]
        return create_distance_map(labels, **kwargs)

    def capture_registrar(**kwargs: Any) -> None:
        captured.update(kwargs)
        raise RuntimeError("configuration captured")

    from monai_physio import workflow_fit_statistical_model_to_patient as module

    monkeypatch.setattr(
        workflow.labelmap_tools, "create_distance_map", capture_distance
    )
    monkeypatch.setattr(
        module.RegisterModelsPCA, "from_pca_model", staticmethod(capture_registrar)
    )
    with pytest.raises(RuntimeError, match="configuration captured"):
        workflow.register_model_to_model_pca()
    distance = captured["fixed_distance_map"]
    reference = captured["reference_image"]
    assert tuple(distance.GetSpacing()) == (2.0, 2.0, 2.0)
    assert itk.size(distance) == itk.size(reference)
    np.testing.assert_allclose(distance.GetOrigin(), reference.GetOrigin())
    assert captured["exclude_labels"] == [302]


@pytest.mark.parametrize("spacing", [0.0, -1.0, np.nan, np.inf])
def test_fitting_grid_rejects_invalid_spacing(spacing: float) -> None:
    model = pv.Sphere()
    workflow = WorkflowFitStatisticalModelToPatient(template_model=model)
    with pytest.raises(ValueError, match="fitting_spacing_mm"):
        workflow.set_fitting_spacing_mm(spacing)


@pytest.mark.parametrize("use_pca", [False, True])
def test_template_labels_survive_leaving_and_reentering_fitting_crop(
    use_pca: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Labels on a 16-cubed grid leave a 3-cubed crop before returning via L2L."""
    from monai_physio import workflow_fit_statistical_model_to_patient as module
    from monai_physio.process_tests import ProcessTests

    image = itk.image_from_array(np.zeros((16, 16, 16), dtype=np.float32))
    patient_labels = np.zeros((16, 16, 16), dtype=np.uint16)
    patient_labels[4:7, 4:7, 4:7] = 301
    template_labels = np.zeros_like(patient_labels)
    template_labels[4:7, 4:7, 9:12] = 301
    template_labelmap = itk.image_from_array(template_labels)
    template = pv.Cube(center=(10, 5, 5), x_length=2, y_length=2, z_length=2)
    patient = pv.Cube(center=(5, 5, 5), x_length=2, y_length=2, z_length=2)
    identity = itk.AffineTransform[itk.D, 3].New()
    identity.SetIdentity()
    forward = itk.AffineTransform[itk.D, 3].New()
    forward.SetIdentity()
    forward.SetTranslation([-5, 0, 0])
    inverse = itk.AffineTransform[itk.D, 3].New()
    inverse.SetIdentity()
    inverse.SetTranslation([5, 0, 0])

    class _AcceptsSettings:
        """Ignores the set_* calls a real registrar would be configured with."""

        def __init__(self, **kwargs: Any) -> None:
            pass

        def __getattr__(self, name: str) -> Any:
            if name.startswith("set_"):
                return lambda *args, **kwargs: None
            raise AttributeError(name)

    class FakeICP(_AcceptsSettings):
        def register(self, moving_model: Any) -> dict[str, Any]:
            return {
                "moving_to_fixed_transform": identity,
                "fixed_to_moving_transform": identity,
                "registered_model": template,
            }

    class FakePCA:
        def register(self) -> dict[str, Any]:
            return {"pca_coefficients": np.zeros(1), "registered_model": template}

        def compute_pca_transforms(self, **kwargs: Any) -> dict[str, Any]:
            return {
                "moving_to_fixed_transform": identity,
                "fixed_to_moving_transform": identity,
            }

    class FakeL2L(_AcceptsSettings):
        def register(self, moving_model: Any) -> dict[str, Any]:
            return {
                "moving_to_fixed_transform": forward,
                "fixed_to_moving_transform": inverse,
                "registered_model": patient,
            }

    monkeypatch.setattr(module, "RegisterModelsICPITK", FakeICP)
    monkeypatch.setattr(module, "RegisterModelsDistanceMaps", FakeL2L)
    monkeypatch.setattr(
        module.RegisterModelsPCA,
        "from_pca_model",
        staticmethod(lambda **kwargs: FakePCA()),
    )
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=template,
        template_labelmap=template_labelmap,
    )
    workflow.set_fitting_crop_margin_mm(0)
    workflow.set_fitting_spacing_mm(1)
    workflow.prepare_patient(
        patient_models=[patient],
        patient_image=image,
        patient_labelmap=itk.image_from_array(patient_labels),
    )
    workflow.set_mask_dilation_mm(2)
    if use_pca:
        workflow.set_use_pca_registration(
            True,
            pca_model={"eigenvalues": [1.0], "components": [[0.0]]},
            number_of_pca_components=1,
            use_surface=True,
        )
    for stage in (
        workflow.register_model_to_model_icp,
        workflow.register_model_to_model_pca,
    ):
        labels = stage()["fitted_reference_labelmap"]
        index = labels.TransformPhysicalPointToIndex([10.0, 5.0, 5.0])
        assert labels.GetLargestPossibleRegion().IsInside(index)
        assert labels.GetPixel(index) == 301
    workflow.register_labelmap_to_labelmap()
    labels = workflow.fitted_reference_labelmap
    assert labels is not None
    assert all(
        a > b for a, b in zip(itk.size(labels), itk.size(workflow.patient_image))
    )
    index = labels.TransformPhysicalPointToIndex([5.0, 5.0, 5.0])
    assert labels.GetPixel(index) == 301
    checks = ProcessTests(class_name="fitting_grid", results_dir=tmp_path)
    checks.write_result_image(labels, "template_labels_returned_to_crop.mha")
    assert checks.compare_result_to_baseline_image(
        "template_labels_returned_to_crop.mha"
    )


def test_transform_model_applies_staged_transform() -> None:
    """Transform helper updates mesh points with image shape (Z, Y, X) = (3, 3, 3)."""
    image = itk.image_from_array(np.zeros((3, 3, 3), dtype=np.float32))
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    model = pv.PolyData(points)
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=model,
    )
    workflow.prepare_patient(
        patient_models=[model],
        patient_image=image,
    )

    transform = itk.AffineTransform[itk.D, 3].New()
    transform.SetIdentity()
    transform.SetTranslation((1.0, 2.0, 3.0))
    workflow.icp_moving_to_fixed_transform = transform
    workflow.pca_coefficients = None
    workflow.use_l2l_registration = False
    workflow.use_l2i_registration = False

    output = workflow.transform_model()

    assert output is not None
    np.testing.assert_allclose(output.points, points + np.array([1.0, 2.0, 3.0]))


def test_transform_model_releases_the_transformed_points(monkeypatch: Any) -> None:
    """The fitted model owns its points instead of viewing the transformed ones.

    A view keeps the transformed model's VTK points array alive with the
    fitted model, and VTK debug builds (3D Slicer's) report it as a leak.
    """
    image = itk.image_from_array(np.zeros((3, 3, 3), dtype=np.float32))
    model = pv.PolyData(np.eye(3, dtype=np.float64))
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=model,
    )
    workflow.prepare_patient(
        patient_models=[model],
        patient_image=image,
    )
    transform = itk.AffineTransform[itk.D, 3].New()
    transform.SetTranslation((1.0, 2.0, 3.0))
    workflow.icp_moving_to_fixed_transform = transform
    workflow.pca_coefficients = None
    workflow.use_l2l_registration = False
    workflow.use_l2i_registration = False

    transformed_arrays: list[Any] = []
    transform_model_dataset = workflow._transform_model_dataset

    def keep_points_array(*args: Any, **kwargs: Any) -> pv.DataSet:
        transformed = transform_model_dataset(*args, **kwargs)
        transformed_arrays.append(transformed.GetPoints().GetData())
        return transformed

    monkeypatch.setattr(workflow, "_transform_model_dataset", keep_points_array)
    output = workflow.transform_model()
    released = [weakref.ref(array) for array in transformed_arrays]
    transformed_arrays.clear()
    gc.collect()

    assert output is not None
    assert released
    assert all(array() is None for array in released)


def test_fit_workflow_default_segmentation_method_is_trimmed_branches() -> None:
    """Default segmentation_method is None; see
    test_fit_workflow_routes_default_to_image_to_vtk_with_trimmed_branches for
    confirmation that the None default resolves to
    SegmentHeartSimplewareTrimmedBranches, matching the KCL-Heart-Model fit
    contract."""
    default = (
        inspect.signature(WorkflowFitStatisticalModelToPatient.__init__)
        .parameters["segmentation_method"]
        .default
    )
    assert default is None


def test_fit_workflow_routes_default_to_image_to_vtk_with_trimmed_branches(
    monkeypatch: Any,
) -> None:
    """When patient_models is omitted, the workflow must invoke
    WorkflowConvertImageToVTK with a SegmentHeartSimplewareTrimmedBranches
    instance."""
    image = itk.image_from_array(np.zeros((3, 3, 3), dtype=np.float32))
    template = pv.PolyData(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    heart_surface = pv.PolyData(
        np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )

    captured: dict[str, Any] = {}

    class _FakeConvertImageToVTK:
        def __init__(self, **kwargs: Any) -> None:
            captured["init_kwargs"] = kwargs

        def process(self, **kwargs: Any) -> dict[str, Any]:
            captured["process_kwargs"] = kwargs
            return {"surfaces": {"heart": heart_surface}}

    monkeypatch.setattr(
        "monai_physio.workflow_fit_statistical_model_to_patient."
        "WorkflowConvertImageToVTK",
        _FakeConvertImageToVTK,
    )

    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=template,
    )
    workflow.prepare_patient(
        patient_image=image,
    )

    assert isinstance(
        captured["init_kwargs"]["segmentation_method"],
        SegmentHeartSimplewareTrimmedBranches,
    )
    assert captured["process_kwargs"]["anatomy_groups"] == ["heart"]
    assert workflow.patient_models == [heart_surface]


def test_image_to_vtk_segmenter_uses_supplied_instance() -> None:
    """WorkflowConvertImageToVTK must use whatever segmenter instance it's
    given as-is: a SegmentHeartSimplewareTrimmedBranches instance stays a
    SegmentHeartSimplewareTrimmedBranches, and a plain SegmentHeartSimpleware
    instance stays a SegmentHeartSimpleware (not upgraded to the trimmed
    subclass)."""
    trimmed = WorkflowConvertImageToVTK(
        segmentation_method=SegmentHeartSimplewareTrimmedBranches()
    )._segmenter
    assert isinstance(trimmed, SegmentHeartSimplewareTrimmedBranches)

    plain_instance = SegmentHeartSimpleware()
    plain = WorkflowConvertImageToVTK(segmentation_method=plain_instance)._segmenter
    assert plain is plain_instance
    assert not isinstance(plain, SegmentHeartSimplewareTrimmedBranches)


def test_transform_model_preserves_unstructured_grid_topology() -> None:
    """Transform helper preserves cells with image shape (Z, Y, X) = (3, 3, 3)."""
    image = itk.image_from_array(np.zeros((3, 3, 3), dtype=np.float32))
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cells = np.array([4, 0, 1, 2, 3])
    celltypes = np.array([pv.CellType.TETRA])
    model = pv.UnstructuredGrid(cells, celltypes, points)
    model.cell_data["label"] = np.array([3], dtype=np.uint8)
    model.point_data["weights"] = np.arange(model.n_points, dtype=np.float64)
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=model,
    )
    workflow.prepare_patient(
        patient_models=[model],
        patient_image=image,
    )

    transform = itk.AffineTransform[itk.D, 3].New()
    transform.SetIdentity()
    transform.SetTranslation((1.0, 2.0, 3.0))
    workflow.icp_moving_to_fixed_transform = transform
    workflow.pca_coefficients = None
    workflow.use_l2l_registration = False
    workflow.use_l2i_registration = False

    output = workflow.transform_model()

    assert isinstance(output, pv.UnstructuredGrid)
    assert output.n_cells == model.n_cells
    np.testing.assert_array_equal(output.celltypes, model.celltypes)
    np.testing.assert_array_equal(output.cell_data["label"], model.cell_data["label"])
    np.testing.assert_array_equal(
        output.point_data["weights"], model.point_data["weights"]
    )
    np.testing.assert_allclose(output.points, points + np.array([1.0, 2.0, 3.0]))


def test_fit_icp_transform_type_defaults_to_affine_and_validates() -> None:
    """The fit must align the way the model was built, so this is tunable."""
    image = itk.image_from_array(np.zeros((3, 3, 3), dtype=np.float32))
    model = pv.PolyData(np.zeros((3, 3), dtype=np.float64))
    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=model,
    )
    workflow.prepare_patient(
        patient_models=[model],
        patient_image=image,
    )
    assert workflow.icp_transform_type == "Affine"

    workflow.set_icp_transform_type("Rigid")
    assert workflow.icp_transform_type == "Rigid"

    with pytest.raises(ValueError, match="Invalid ICP transform"):
        workflow.set_icp_transform_type("Deformable")


def _fit_workflow_for_pca() -> WorkflowFitStatisticalModelToPatient:
    """A minimal fit workflow, for exercising the PCA configuration only."""
    image = itk.image_from_array(np.zeros((3, 3, 3), dtype=np.float32))
    model = pv.PolyData(np.zeros((3, 3), dtype=np.float64))
    fit_workflow = WorkflowFitStatisticalModelToPatient(template_model=model)
    fit_workflow.prepare_patient(patient_models=[model], patient_image=image)
    return fit_workflow


def test_requested_pca_components_drop_to_what_the_model_carries() -> None:
    """A model built from a small population carries fewer modes than asked for.

    WorkflowCreateStatisticalModel caps a model at one fewer mode than it had
    samples, so a count configured for a full population is too large for a
    model built from a handful of cases.  Asking the optimizer for modes that
    do not exist raises partway through the fit, so the count is reduced here.
    """
    workflow = _fit_workflow_for_pca()
    pca_model = {"eigenvalues": [4.0, 1.0], "components": [[0.0], [0.0]]}

    workflow.set_use_pca_registration(
        use_pca_registration=True,
        pca_model=pca_model,
        number_of_pca_components=5,
    )

    assert workflow.number_of_pca_components == 2


def test_requested_pca_components_are_kept_when_the_model_carries_them() -> None:
    """Reducing the count must not touch a request the model can satisfy."""
    workflow = _fit_workflow_for_pca()
    pca_model = {
        "eigenvalues": [4.0, 2.0, 1.0],
        "components": [[0.0], [0.0], [0.0]],
    }

    workflow.set_use_pca_registration(
        use_pca_registration=True,
        pca_model=pca_model,
        number_of_pca_components=2,
    )

    assert workflow.number_of_pca_components == 2


def test_pca_component_count_of_zero_still_means_every_mode() -> None:
    """0 is the documented "use all" sentinel and must survive the reduction."""
    workflow = _fit_workflow_for_pca()
    pca_model = {"eigenvalues": [4.0, 1.0], "components": [[0.0], [0.0]]}

    workflow.set_use_pca_registration(
        use_pca_registration=True,
        pca_model=pca_model,
        number_of_pca_components=0,
    )

    assert workflow.number_of_pca_components == 0


def test_empty_pca_model_reduces_a_positive_request_to_zero() -> None:
    """A model carrying no modes must not leave a positive request standing.

    ``RegisterModelsPCA`` raises when asked for more modes than it holds, so a
    request that survived an empty model would fail inside the optimizer rather
    than here.  Zero is the documented "use every mode" sentinel, which for an
    empty model is zero modes.
    """
    workflow = _fit_workflow_for_pca()

    workflow.set_use_pca_registration(
        use_pca_registration=True,
        pca_model={"eigenvalues": [], "components": []},
        number_of_pca_components=5,
    )

    assert workflow.number_of_pca_components == 0


def test_clamped_component_count_reaches_the_pca_registrar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reduced count must be what register_model_to_model_pca passes on.

    Reducing the stored count would be pointless if the registrar were built
    from the originally requested one.
    """
    captured: dict[str, Any] = {}

    def _capture(**kwargs: Any) -> None:
        captured.update(kwargs)
        raise RuntimeError("stop after capturing the registrar configuration")

    workflow = _fit_workflow_for_pca()
    workflow.set_use_pca_registration(
        use_pca_registration=True,
        pca_model={"eigenvalues": [4.0, 1.0], "components": [[0.0], [0.0]]},
        number_of_pca_components=5,
    )

    from monai_physio import workflow_fit_statistical_model_to_patient as module

    monkeypatch.setattr(
        module.RegisterModelsPCA, "from_pca_model", staticmethod(_capture)
    )
    with pytest.raises(RuntimeError):
        workflow.register_model_to_model_pca()

    assert captured["pca_number_of_modes"] == 2


def test_prepare_patient_clears_the_previous_patients_results() -> None:
    """A reused workflow does not apply one patient's PCA fit to the next."""
    image = itk.image_from_array(np.zeros((3, 3, 3), dtype=np.float32))
    model = pv.PolyData(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    workflow = WorkflowFitStatisticalModelToPatient(template_model=model)
    workflow.prepare_patient(patient_models=[model], patient_image=image)
    workflow.pca_coefficients = np.ones(2)
    workflow.icp_moving_to_fixed_transform = itk.AffineTransform[itk.D, 3].New()
    workflow.fitted_reference_model = model

    workflow.prepare_patient(patient_models=[model], patient_image=image)

    results = vars(workflow)
    for name in (
        "pca_coefficients",
        "pca_registrar",
        "icp_moving_to_fixed_transform",
        "fitted_reference_model",
    ):
        assert results[name] is None, name
