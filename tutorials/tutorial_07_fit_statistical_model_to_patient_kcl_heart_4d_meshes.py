"""
Tutorial 7 (KCL Heart): Fit Statistical Shape Model to Patient Data

Purpose
-------
Fit a generic anatomical template mesh to one or more patient-like surface
meshes. If Tutorial 6 has already written ``pca_model.json``, the workflow uses
that model to constrain the fitted shape.

Data Required
-------------
PCA model: Tutorial 6 (KCL Heart) output
(``output/tutorial_06_create_statistical_model_kcl_heart_4d_meshes``)
Patient image: ``data/DirLab-4DCT`` (test: ``data/test/DirLab-4DCT``)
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
from parameters_kcl_heart_4d_meshes import KCL_HEART_4D_MESHES

from monai_physio import (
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

    project_name = "tutorial_07_fit_statistical_model_to_patient_kcl_heart_4d_meshes"

    test_mode = ProcessTests.running_as_test()

    output_dir = KCL_HEART_4D_MESHES.output_directory(test_mode) / project_name
    weights_dir = KCL_HEART_4D_MESHES.weights_directory(test_mode)

    baselines_dir = repo_root / "tests" / "baselines"

    # PCA model + mean surface produced by Tutorial 6.
    pca_json = KCL_HEART_4D_MESHES.pca_model_file(test_mode)
    pca_mean_file = KCL_HEART_4D_MESHES.pca_mean_surface_file(test_mode)

    data_dir = KCL_HEART_4D_MESHES.hold_out_directory(test_mode)
    # The case Tutorial 6 leaves out of the model, so this fit is out of sample.
    patient_image_file = data_dir / f"{KCL_HEART_4D_MESHES.hold_out_case}_T70.mha"

    # Distance-map weights finetuned by
    # tutorial_02_finetune_icon_distancemap_duke_heart_4d_labelmaps.py.  The
    # heart has its own finetuning run rather than reusing the lung one's: the
    # heart registration mask is far tighter, so heart distance maps saturate
    # over a shorter radius and do not share an intensity distribution with
    # lung ones.
    icon_weights_path = (
        weights_dir
        / "icon_duke_heart_distancemap"
        / "icon_duke_heart_distancemap_model"
        / "checkpoints"
        / "network_weights_final.trch"
    )

    log_level = logging.INFO

    segmentation_method = KCL_HEART_4D_MESHES.segmenter(test_mode, log_level=log_level)
    segmentation_workflow = WorkflowConvertImageToVTK(
        segmentation_method=segmentation_method, log_level=log_level
    )

    # Directory setup and data reading

    output_dir.mkdir(parents=True, exist_ok=True)

    if not pca_mean_file.exists():
        raise FileNotFoundError(
            f"Tutorial 6 PCA mean surface not found: {pca_mean_file}\n"
            "Run Tutorial 6 first (see data/README.md for download instructions)."
        )
    pca_mean = cast(pv.DataSet, pv.read(str(pca_mean_file)))

    pca_model: Optional[dict[str, Any]] = None
    if pca_json.exists():
        with pca_json.open(encoding="utf-8") as f:
            pca_model = json.load(f)

    if not patient_image_file.exists():
        raise FileNotFoundError(
            f"DirLab-4DCT patient image not found: {patient_image_file}\n"
            "See data/README.md for download instructions."
        )
    patient_image = itk.imread(str(patient_image_file))

    heart_surface_file = output_dir / f"{project_name}_heart_surface.vtp"
    heart_labelmap_file = output_dir / f"{project_name}_heart_labelmap.nii.gz"
    if not (heart_surface_file.exists() and heart_labelmap_file.exists()):
        segmentation_workflow.set_surface_reduction_rate(
            KCL_HEART_4D_MESHES.surface_reduction_rate
        )
        segmentation_result = segmentation_workflow.process(
            input_image=patient_image,
            anatomy_groups=[KCL_HEART_4D_MESHES.anatomy_group],
        )
        segmentation_result["surfaces"][KCL_HEART_4D_MESHES.anatomy_group].save(
            str(heart_surface_file)
        )
        # Only the heart's labels, so the fit's distance map measures to the
        # heart and not to the rest of the chest.
        heart_labelmap = segmentation_method.create_anatomy_group_labelmaps(
            segmentation_result["labelmap"]
        )[KCL_HEART_4D_MESHES.anatomy_group]
        itk.imwrite(heart_labelmap, str(heart_labelmap_file), compression=True)
    heart_surface = cast(pv.PolyData, pv.read(str(heart_surface_file)))
    heart_labelmap = itk.imread(str(heart_labelmap_file))

    # Workflow initialization

    workflow = WorkflowFitStatisticalModelToPatient(
        template_model=pca_mean,
        log_level=log_level,
        # This patient is segmented with TotalSegmentator, so its chamber ids
        # are the ones to keep out of the distance map.
        labelmap_interior_object_ids=(
            KCL_HEART_4D_MESHES.interior_object_ids_totalsegmentator
        ),
    )
    workflow.set_icp_transform_type(KCL_HEART_4D_MESHES.icp_transform_type)
    workflow.set_mask_dilation_mm(KCL_HEART_4D_MESHES.mask_dilation_mm)
    workflow.set_distance_squared_max(KCL_HEART_4D_MESHES.distancemap_squared_max)
    if pca_model is not None:
        workflow.set_use_pca_registration(
            use_pca_registration=True,
            pca_model=pca_model,
            number_of_pca_components=KCL_HEART_4D_MESHES.pca_components(test_mode),
            use_surface=False,
        )

    # The labelmap-to-labelmap stage registers distance maps, not intensities,
    # so it uses the distance-map-finetuned weights when they exist; without
    # them the tutorial still runs, on the stock uniGradICON weights.
    if icon_weights_path.exists():
        workflow.set_labelmap_to_labelmap_icon_weights_path(str(icon_weights_path))
    else:
        workflow.log_warning(
            "Finetuned distance-map ICON weights not found at %s; fitting with "
            "the stock uniGradICON weights. Run "
            "tutorials/tutorial_02_finetune_icon_distancemap_duke_heart_4d_"
            "labelmaps.py to "
            "create them.",
            icon_weights_path,
        )

    # Workflow execution
    workflow_results = workflow.process(
        patient_models=[heart_surface],
        patient_image=patient_image,
        patient_labelmap=heart_labelmap,
    )

    # Result saving
    registered_coefficients = workflow.pca_coefficients
    if registered_coefficients is not None:
        registered_coefficients_path = (
            output_dir / f"{project_name}_registered_coefficients.json"
        )
        with registered_coefficients_path.open(mode="w", encoding="utf-8") as f:
            json.dump(registered_coefficients.tolist(), f)

    template_mesh = workflow.pca_template_model
    assert template_mesh is not None, "pca_template_model must be set after process()"
    template_mesh.save(str(output_dir / f"{project_name}_template_mesh.vtp"))

    template_surface = workflow.pca_template_model_surface
    assert template_surface is not None, (
        "pca_template_model_surface must be set after process()"
    )
    template_surface.save(str(output_dir / f"{project_name}_template_surface.vtp"))

    registered_mesh = workflow_results["fitted_reference_model"]
    registered_mesh.save(
        str(output_dir / f"{project_name}_template_mesh_registered.vtp")
    )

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
    plotter.add_mesh(heart_surface, color="tomato", opacity=0.6)
    plotter.camera_position = "iso"
    plotter.screenshot(str(before_path))
    plotter.close()
    screenshots.append(before_path)

    after_path = output_dir / f"{project_name}_model_after_registration.png"
    plotter = pv.Plotter(off_screen=True, window_size=[800, 600])
    plotter.add_mesh(registered_surface, color="limegreen", opacity=0.7)
    plotter.add_mesh(heart_surface, color="tomato", opacity=0.4)
    plotter.camera_position = "iso"
    plotter.screenshot(str(after_path))
    plotter.close()
    screenshots.append(after_path)

    tutorial_results = {
        "registered_mesh": registered_mesh,
        "registered_surface": registered_surface,
        "screenshots": screenshots,
    }
