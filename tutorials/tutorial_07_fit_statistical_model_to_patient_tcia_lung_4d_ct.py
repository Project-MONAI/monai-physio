"""
Tutorial 7 (Lung): Fit Statistical Shape Model to Patient Data

Purpose
-------
Lung counterpart of
``tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes.py``.
The lung PCA model built by
``tutorial_06_create_statistical_model_tcia_lung_4d_ct.py`` is fitted to the
lungs segmented from a single patient chest CT.

Data Required
-------------
PCA model: Tutorial 6 output
(``output/tutorial_06_create_statistical_model_tcia_lung_4d_ct/pca_model.json``,
``pca_mean_surface.vtp``)
Patient image: an ungated 3D chest CT,
``data/Chest-CT/Chest-CT.mha``, downloaded with
``monai-physio-download-data Chest-CT --directory data/Chest-CT``
(see ``data/Chest-CT/README.md`` for the data source and required citation)
ICON weights: ``tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py`` output
(``network_weights/icon_tcia_4dlung_distancemap/
icon_tcia_4dlung_distancemap_model/checkpoints/network_weights_final.trch``),
optional -- the stock uniGradICON weights are used when it is absent.
"""

# Imports
from __future__ import annotations

import contextlib
import json
import logging
from pathlib import Path
from typing import Any, Optional, cast

import itk
import pyvista as pv
from parameters_tcia_lung_4d_ct import TCIA_LUNG_4D_CT

from monai_physio import (
    ProcessSurfaceMesh,
    ProcessTests,
    WorkflowConvertImageToVTK,
    WorkflowFitStatisticalModelToPatient,
)

# Only run if this script is not imported as a module

# nnUNetv2 (used by TotalSegmentator inside several workflows) spawns a
# multiprocessing.Pool. On Windows the spawn start method re-imports this
# script in each child; without the __name__ == "__main__" guard around
# top-level work, that re-import fires the segmenter again and Python's
# spawn-cascade detector raises RuntimeError.
if __name__ == "__main__":
    # Data directory specification
    repo_root = Path(__file__).resolve().parent.parent

    project_name = "tutorial_07_fit_statistical_model_to_patient_tcia_lung_4d_ct"

    test_mode = ProcessTests.running_as_test()

    output_dir = TCIA_LUNG_4D_CT.output_directory(test_mode) / project_name
    weights_dir = TCIA_LUNG_4D_CT.weights_directory(test_mode)

    baselines_dir = repo_root / "tests" / "baselines"

    # PCA model + mean surface produced by Tutorial 6 (lung).
    pca_json = TCIA_LUNG_4D_CT.pca_model_file(test_mode)
    pca_mean_file = TCIA_LUNG_4D_CT.pca_mean_surface_file(test_mode)

    number_of_pca_components = TCIA_LUNG_4D_CT.pca_components(test_mode)

    # The study Tutorial 6 leaves out of the model, so this fit is out of sample.
    patient_image_file = (
        TCIA_LUNG_4D_CT.hold_out_directory(test_mode) / TCIA_LUNG_4D_CT.hold_out_case
    )

    # Distance-map weights finetuned on TCIA-4DLung by
    # tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py; see
    # WorkflowFinetuneICONRegistration.expected_weights_path().
    icon_weights_path = (
        weights_dir
        / "icon_tcia_4dlung_distancemap"
        / "icon_tcia_4dlung_distancemap_model"
        / "checkpoints"
        / "network_weights_final.trch"
    )

    log_level = logging.INFO

    # The same segmenter and surface-extraction workflow used by Tutorial 6, so
    # the patient surface matches the topology the PCA model was built from.
    segmentation_method = TCIA_LUNG_4D_CT.segmenter(test_mode, log_level=log_level)
    segmentation_workflow = WorkflowConvertImageToVTK(
        segmentation_method=segmentation_method, log_level=log_level
    )

    # Directory setup and data reading

    output_dir.mkdir(parents=True, exist_ok=True)

    if not pca_mean_file.exists():
        raise FileNotFoundError(
            f"Tutorial 6 PCA mean surface not found: {pca_mean_file}\n"
            "Run tutorials/tutorial_06_create_statistical_model_tcia_lung_4d_ct.py "
            "first."
        )
    pca_mean = cast(pv.DataSet, pv.read(str(pca_mean_file)))

    pca_model: Optional[dict[str, Any]] = None
    if pca_json.exists():
        with pca_json.open(encoding="utf-8") as f:
            pca_model = json.load(f)

    if not patient_image_file.exists():
        raise FileNotFoundError(
            f"Patient chest CT not found: {patient_image_file}\n"
            "Run: monai-physio-download-data Chest-CT --directory data/Chest-CT"
        )
    patient_image = itk.imread(str(patient_image_file))

    segmentation_workflow.set_surface_reduction_rate(
        TCIA_LUNG_4D_CT.surface_reduction_rate
    )
    segmentation_workflow.set_extract_label_surfaces(True)
    segmentation_workflow.set_extract_group_surfaces(False)
    segmentation_result = segmentation_workflow.process(
        input_image=patient_image,
        anatomy_groups=[TCIA_LUNG_4D_CT.anatomy_group],
    )
    lung_surface = ProcessSurfaceMesh.combine_surfaces(
        segmentation_result["label_surfaces"]
    )
    lung_labelmap = segmentation_result["labelmap"]

    # Workflow initialization. To evaluate a smaller lung fitting grid, pass
    # fitting_crop_margin_mm=40.0 and fitting_spacing_mm=1.5 here. Validate the
    # fitted surface, coefficients and motion before adopting these settings.

    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=pca_mean,
        # Only the lungs: every other structure in the segmenter's labelmap
        # would score as on-target in the fit's distance map.
        log_level=log_level,
    )
    if pca_model is not None:
        workflow.set_use_pca_registration(
            use_pca_registration=True,
            pca_model=pca_model,
            number_of_pca_components=number_of_pca_components,
            use_surface=False,
        )

    workflow.set_icp_transform_type(TCIA_LUNG_4D_CT.icp_transform_type)
    workflow.set_mask_dilation_mm(TCIA_LUNG_4D_CT.mask_dilation_mm)
    workflow.set_distance_squared_max(TCIA_LUNG_4D_CT.distancemap_squared_max)

    # The labelmap-to-labelmap stage registers distance maps, not intensities,
    # so it uses the distance-map-finetuned weights when they exist; without
    # them the tutorial still runs, on the stock uniGradICON weights.
    if icon_weights_path.exists():
        workflow.set_labelmap_to_labelmap_icon_weights_path(str(icon_weights_path))
    else:
        workflow.log_warning(
            "Finetuned distance-map ICON weights not found at %s; fitting with "
            "the stock uniGradICON weights. Run "
            "tutorials/tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py to "
            "create "
            "them.",
            icon_weights_path,
        )

    # Workflow execution
    workflow_results = workflow.process(
        patient_models=[lung_surface],
        patient_image=patient_image,
        patient_labelmap=segmentation_method.create_anatomy_group_labelmaps(
            lung_labelmap
        )[TCIA_LUNG_4D_CT.anatomy_group],
    )

    # Result saving
    registered_coefficients = workflow.pca_coefficients
    if registered_coefficients is not None:
        registered_coefficients_path = (
            output_dir / f"{project_name}_registered_coefficients.json"
        )
        with registered_coefficients_path.open(mode="w", encoding="utf-8") as f:
            json.dump(registered_coefficients.tolist(), f)

    # The lung PCA model from Tutorial 6 is built from surfaces only, so the
    # model *is* a surface: the volume mesh and its bounding surface are the
    # same geometry and only the .vtp surfaces are written.
    template_surface = workflow.pca_template_model_surface
    assert template_surface is not None, (
        "pca_template_model_surface must be set after process()"
    )
    template_surface.save(str(output_dir / f"{project_name}_template_surface.vtp"))

    registered_surface = workflow_results["fitted_reference_mesh"]
    registered_surface.save(
        str(output_dir / f"{project_name}_template_surface_registered.vtp")
    )

    # Testing
    ProcessTests(
        class_name=project_name,
        results_dir=output_dir,
        baselines_dir=baselines_dir,
        log_level=log_level,
    )

    with contextlib.suppress(Exception):
        pv.start_xvfb()

    screenshots: list[Path] = []

    before_path = output_dir / f"{project_name}_model_before_registration.png"
    plotter = pv.Plotter(off_screen=True, window_size=[800, 600])
    plotter.add_mesh(pca_mean, color="dodgerblue", opacity=0.6)
    plotter.add_mesh(lung_surface, color="tomato", opacity=0.6)
    plotter.camera_position = "iso"
    plotter.screenshot(str(before_path))
    plotter.close()
    screenshots.append(before_path)

    after_path = output_dir / f"{project_name}_model_after_registration.png"
    plotter = pv.Plotter(off_screen=True, window_size=[800, 600])
    plotter.add_mesh(registered_surface, color="limegreen", opacity=0.7)
    plotter.add_mesh(lung_surface, color="tomato", opacity=0.4)
    plotter.camera_position = "iso"
    plotter.screenshot(str(after_path))
    plotter.close()
    screenshots.append(after_path)

    tutorial_results = {
        "registered_surface": registered_surface,
        "screenshots": screenshots,
    }
