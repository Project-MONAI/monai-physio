"""
Tutorial 12 (Lung, MGN): Predict Lung Motion Straight From a 4D CT

Purpose
-------
The whole inference pipeline for one case in one script, starting at the images
in ``data/`` rather than at another tutorial's output.  Tutorial 10 predicts the
same motion but reads the fit Tutorial 8 wrote for the case; this one performs
that fit itself, so the only inputs are the case's CT, the shape model and the
trained network.

The case is ``ParametersTCIALung4DCT.mgn_hold_out_case``, held out of the
Tutorial 9 training, so the prediction measures generalization rather than
recall.

1. Read the case's gated CT sequence.  The respiratory stages come from the
   ``g{PPP}`` filenames, so the acquisition itself says what is predicted.

2. Segment the reference phase (``g070``) with ``TCIA_LUNG_4D_CT.segmenter_class``,
   the segmenter the lung shape model was built with, and extract its lung
   surface.

3. Fit the lung PCA model to that phase with
   :class:`monai_physio.WorkflowFitStatisticalModelToPatient` and PCA-based
   registration.  This is what puts the model in this patient: it yields the
   case's PCA coefficients, which the network is conditioned on, and the fitted
   SSM surface, whose points the predicted displacements are added to.

4. Predict every stage with the Tutorial 9 MeshGraphNet, carry the reference
   CT through each stage's deformation, and write the series as VTP surfaces
   and one animated USD --- :meth:`WorkflowInferMovement.process_time_series`.

No phase registration happens anywhere here.  Tutorial 8 registers every phase
to build the training targets a network needs; a trained network predicts the
motion instead, which is the point of the chain.

Data Required
-------------
  * ``data/TCIA-4DLung/<case>/<case>_g0??.nii.gz`` - the gated CT sequence
  * ``network_weights/physicsnemo_mgn_lung_motion/`` - Tutorial 9 checkpoint,
    which also carries the lung PCA model + mean surface it was trained
    against (``pca_model.json``, ``pca_mean_surface.vtp``)
  * ``network_weights/icon_tcia_4dlung_distancemap/`` - Tutorial 2 weights,
    optional; the stock uniGradICON weights are used without them

Outputs
-------
Under ``output/tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct/<case>/``,
which is deleted and rebuilt on every run: nothing is reused, so the runtimes
below are the cost of the whole pipeline from scratch.

  * ``<case>_g070_labelmap.nii.gz``      - reference segmentation
  * ``<case>_ssm_pca_coefficients.json`` - this patient's shape parameters
  * ``<case>_ssm_surface.vtp``           - the model fitted to the reference phase
  * ``<case>_ssm_pca_coefficients_s{TTT}_pred.vtp``   - predicted surface per stage
  * ``<case>_ssm_pca_coefficients_s{TTT}_warped.mha`` - CT carried to that stage
  * ``<case>_mgn_motion.usd``            - animated predicted motion
  * ``<case>_runtimes.csv``              - wall-clock seconds per pipeline step
"""

# Imports
from __future__ import annotations

import csv
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Optional, cast

import itk
import pyvista as pv
from parameters_tcia_lung_4d_ct import TCIA_LUNG_4D_CT

from monai_physio import (
    EvaluateMovementLung,
    MONAIPhysioBase,
    ProcessSurfaceMesh,
    ProcessTests,
    WorkflowConvertImageToVTK,
    WorkflowFitStatisticalModelToPatient,
    WorkflowInferMovement,
    WorkflowInferPhysicsNeMo,
)


def _record_step(times_s: dict[str, float], step: str, started: float) -> float:
    """Store the seconds elapsed since ``started`` under ``step``; return a new mark."""
    now = time.perf_counter()
    times_s[step] = now - started
    return now


# Only run if this script is not imported as a module

# nnUNetv2 and torch spawn worker processes. On Windows the spawn start method
# re-imports this script in each child; without the __name__ == "__main__" guard
# around top-level work, that re-import would restart the whole pipeline in every
# worker.
if __name__ == "__main__":
    # Data directory specification
    repo_root = Path(__file__).resolve().parent.parent

    class_name = "tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct"

    # Case to predict: the case Tutorial 9 held out of training.
    case_id = TCIA_LUNG_4D_CT.mgn_hold_out_case
    # Phase the shape model is fitted to. Tutorial 6 builds the lung PCA model
    # from the g070 surfaces and Tutorial 9 trained on displacements from that
    # phase, so the network's reference frame is this one.
    reference_phase = "g070"

    test_mode = ProcessTests.running_as_test()
    # Keep a test run out of the directories a full run reads and writes.
    weights_dir = TCIA_LUNG_4D_CT.weights_directory(test_mode)

    # Weights Tutorial 9 trained, and the checkpoint epoch to infer with; None
    # uses the final weights.
    model_dir = TCIA_LUNG_4D_CT.mgn_weights_directory(test_mode)
    epoch: Optional[int] = None
    # PCA model + mean surface Tutorial 9 trained against, shipped alongside
    # the checkpoint.
    pca_model_file = model_dir / "pca_model.json"
    pca_mean_file = model_dir / "pca_mean_surface.vtp"

    # Distance-map weights finetuned on TCIA-4DLung by
    # tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py, used by the
    # labelmap-to-labelmap stage of the SSM fit.
    icon_distancemap_weights_path = (
        weights_dir
        / "icon_tcia_4dlung_distancemap"
        / "icon_tcia_4dlung_distancemap_model"
        / "checkpoints"
        / "network_weights_final.trch"
    )

    # Gaussian sigma, in mm, that spreads the predicted surface displacements
    # into the continuous field the CT is resampled through.
    smoothing_sigma_mm = 10.0

    output_dir = (
        TCIA_LUNG_4D_CT.output_directory(test_mode)
        / "tutorial_12_infer_respiratory_motion_tcia_lung_4d_ct"
        / case_id
    )
    log_level = logging.INFO

    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # Wall-clock per step. Every run starts from an empty output directory, so
    # these are the cost of computing each step, not of re-reading it.
    step_times_s: dict[str, float] = {}
    step_start = time.perf_counter()

    data_dir = TCIA_LUNG_4D_CT.input_directory(test_mode) / case_id
    number_of_pca_components = TCIA_LUNG_4D_CT.pca_components(test_mode)

    # Directory setup and data reading

    # The run is from scratch: the output directory is emptied first so every
    # step below is computed and timed, never read back from a previous run.
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True)

    for required_file, hint in (
        (pca_model_file, "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py"),
        (pca_mean_file, "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py"),
        (
            model_dir / "mgn_stage_model.pt",
            "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct.py",
        ),
    ):
        if not required_file.exists():
            raise FileNotFoundError(
                f"Required input not found: {required_file}\n"
                f"Run tutorials/{hint} first."
            )

    frame_files = sorted(data_dir.glob(f"{case_id}_g0??.nii.gz"))
    if not frame_files:
        raise FileNotFoundError(
            f"No {case_id}_g0??.nii.gz frames found under {data_dir}.\n"
            "See data/TCIA-4DLung/README.md for download instructions."
        )
    reference_file = data_dir / f"{case_id}_{reference_phase}.nii.gz"
    if not reference_file.exists():
        raise FileNotFoundError(
            f"Reference phase not found: {reference_file}; it is the phase the "
            "shape model is fitted to and the predicted motion starts from."
        )

    pca_mean_surface = cast(pv.DataSet, pv.read(str(pca_mean_file)))
    with pca_model_file.open(encoding="utf-8") as f:
        pca_model = json.load(f)

    # The Tutorial 2 distance-map weights are used when they exist; without them
    # the tutorial still runs, on the stock uniGradICON weights.
    use_finetuned_distancemap_weights = icon_distancemap_weights_path.exists()
    if not use_finetuned_distancemap_weights:
        logger.log_warning(
            "Finetuned distance-map ICON weights not found at %s; fitting the SSM "
            "with the stock uniGradICON weights. Run "
            "tutorials/tutorial_02_finetune_icon_distancemap_tcia_lung_4d_ct.py to "
            "create "
            "them.",
            icon_distancemap_weights_path,
        )

    # Step 1: the acquisition says which stages there are to predict.
    cohort = EvaluateMovementLung(reference_phase=reference_phase, log_level=log_level)
    stages = [cohort.stage_from_filename(path) for path in frame_files]
    reference_image = itk.imread(str(reference_file))
    logger.log_info("Case %s: %d respiratory phases", case_id, len(stages))
    step_start = _record_step(step_times_s, "read_inputs", step_start)

    # Step 2: segment the lungs in the reference phase. This is the segmenter the
    # Tutorial 6 shape model was built with, so the surface the fit sees is the
    # kind of surface the model describes.
    # ``.stem`` only strips ``.gz``, leaving a stray ``.nii`` in the name, since
    # these are ``.nii.gz`` (TCIA) rather than ``.mha`` (DIR-Lab).
    reference_stem = reference_file.name.removesuffix(".nii.gz")
    lung_labelmap_file = output_dir / f"{reference_stem}_labelmap.nii.gz"
    logger.log_info("Segmenting the reference phase %s", reference_file.name)
    segmentation_method = TCIA_LUNG_4D_CT.segmenter(test_mode, log_level=log_level)
    vtk_workflow = WorkflowConvertImageToVTK(
        segmentation_method=segmentation_method,
        log_level=log_level,
    )
    vtk_workflow.set_surface_reduction_rate(TCIA_LUNG_4D_CT.surface_reduction_rate)
    vtk_workflow.set_extract_label_surfaces(True)
    vtk_workflow.set_extract_group_surfaces(False)
    segmentation_result = vtk_workflow.process(
        input_image=reference_image,
        anatomy_groups=[TCIA_LUNG_4D_CT.anatomy_group],
    )
    lung_surface = ProcessSurfaceMesh.combine_surfaces(
        segmentation_result["label_surfaces"]
    )
    lung_labelmap = segmentation_result["labelmap"]
    itk.imwrite(lung_labelmap, str(lung_labelmap_file), compression=True)
    # This tutorial owns the segmenter and will not segment another image.
    segmentation_method.release_resources(empty_cuda_cache=True)
    step_start = _record_step(step_times_s, "segment_reference", step_start)

    # Step 3: fit the shape model to the reference phase. The coefficients are
    # what the network is conditioned on; the fitted surface is what its
    # displacements are added to.
    # Optional fitting_crop_margin_mm=40.0 and fitting_spacing_mm=1.5 reduce
    # the lung fit's working volume; validate accuracy before adopting them.
    # Keep reference_image at its original resolution for the motion warp.
    fit_workflow = WorkflowFitStatisticalModelToPatient(
        template_model=pca_mean_surface,
        # Only the lungs: every other structure in the segmenter's labelmap
        # would score as on-target in the fit's distance map.
        log_level=log_level,
    )
    fit_workflow.set_use_pca_registration(
        use_pca_registration=True,
        pca_model=pca_model,
        number_of_pca_components=number_of_pca_components,
        use_surface=False,
    )
    fit_workflow.set_icp_transform_type(TCIA_LUNG_4D_CT.icp_transform_type)
    fit_workflow.set_mask_dilation_mm(TCIA_LUNG_4D_CT.mask_dilation_mm)
    fit_workflow.set_distance_squared_max(TCIA_LUNG_4D_CT.distancemap_squared_max)
    if use_finetuned_distancemap_weights:
        fit_workflow.set_labelmap_to_labelmap_icon_weights_path(
            str(icon_distancemap_weights_path)
        )
    fit_result = fit_workflow.process(
        patient_models=[lung_surface],
        patient_image=reference_image,
        patient_labelmap=segmentation_method.create_anatomy_group_labelmaps(
            lung_labelmap
        )[TCIA_LUNG_4D_CT.anatomy_group],
    )

    pca_coefficients = fit_workflow.pca_coefficients
    assert pca_coefficients is not None
    pca_coefficients_file = output_dir / f"{case_id}_ssm_pca_coefficients.json"
    with pca_coefficients_file.open(mode="w", encoding="utf-8") as f:
        json.dump(pca_coefficients.tolist(), f)

    # The lung PCA model from Tutorial 6 is built from surfaces only, so the
    # model *is* a surface here: only the .vtp is written.
    fitted_reference_mesh_file = output_dir / f"{case_id}_ssm_surface.vtp"
    fit_result["fitted_reference_mesh"].save(str(fitted_reference_mesh_file))
    logger.log_info("Fitted the lung model to %s", reference_file.name)
    step_start = _record_step(step_times_s, "fit_shape_model", step_start)

    # Step 4: predict the whole cycle, warp the reference CT through each stage's
    # deformation, and write the animated USD. -1000 HU is air, the value a CT
    # grid samples outside itself. There is no ground truth to score against: no
    # phase was registered, which is what the network replaces.
    infer_workflow = WorkflowInferPhysicsNeMo(
        model_directory=model_dir, epoch=epoch, log_level=log_level
    )
    infer_workflow.check_held_out(case_id)
    movement = WorkflowInferMovement(infer_workflow, log_level=log_level)
    movement.set_warp_interpolation("linear")
    movement.set_warp_background_value(-1000.0)
    movement.set_smoothing_sigma_mm(smoothing_sigma_mm)
    movement.set_anatomy_type("lung")
    movement.set_separate_by_connectivity(True)
    movement.set_return_transforms(False)
    infer_result = movement.process_time_series(
        shape_parameters=pca_coefficients_file,
        stages=stages,
        output_directory=output_dir,
        fitted_reference_mesh=fitted_reference_mesh_file,
        reference_image=reference_image,
        usd_project_name=f"{case_id}_mgn_motion",
    )
    logger.log_info("USD: %s", infer_result["usd_file"])
    step_start = _record_step(step_times_s, "predict_and_warp", step_start)

    tutorial_results: dict[str, Any] = dict(infer_result)
    tutorial_results["pca_coefficients_file"] = pca_coefficients_file
    tutorial_results["fitted_reference_mesh_file"] = fitted_reference_mesh_file

    # Testing: the fitted reference surface beside the first predicted stage.
    tt = ProcessTests(
        class_name=class_name,
        results_dir=output_dir,
        baselines_dir=repo_root / "tests" / "baselines" / class_name,
        log_level=log_level,
    )
    tutorial_results["screenshots"] = [
        tt.save_screenshot_mesh(
            cast(pv.DataSet, pv.read(str(fitted_reference_mesh_file))),
            "fitted_reference_surface.png",
            camera_position="iso",
            color="steelblue",
        ),
        tt.save_screenshot_mesh(
            cast(pv.DataSet, pv.read(str(infer_result["predicted_surfaces"][0]))),
            "predicted_surface.png",
            camera_position="iso",
            color="limegreen",
        ),
    ]
    step_start = _record_step(step_times_s, "screenshots", step_start)

    # Reporting: the per-step wall clock, on screen and as a CSV row per step.
    step_times_s["total"] = sum(step_times_s.values())
    runtime_file = output_dir / f"{case_id}_runtimes.csv"
    with runtime_file.open(mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "step", "seconds"])
        writer.writerows(
            [case_id, step, f"{seconds:.3f}"] for step, seconds in step_times_s.items()
        )

    logger.log_info("Runtime, seconds")
    for step, seconds in step_times_s.items():
        logger.log_info("  %-18s %8.1f", step, seconds)
    logger.log_info("Runtime CSV: %s", runtime_file)

    tutorial_results["step_times_s"] = step_times_s
    tutorial_results["runtime_file"] = runtime_file
