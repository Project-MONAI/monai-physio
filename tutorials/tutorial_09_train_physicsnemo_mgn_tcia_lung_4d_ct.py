"""
Tutorial 9 (Lung, MGN): Train a PhysicsNeMo MeshGraphNet on the Fitted Lung SSM

Purpose
-------
Runs on the public TCIA-4DLung data. A thin driver over the reusable
:class:`monai_physio.WorkflowTrainPhysicsNeMo` workflow:

1. Discover the per-phase SSM surfaces produced by Tutorial 8
   (``tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct.py``), write the
   training target for each phase, and write one JSON manifest per case. The
   target here is the per-vertex displacement from the case's reference
   surface, stored as a ``displacement`` point-data array - the workflow reads
   targets verbatim and never derives them. Respiratory stages are parsed from
   the ``g{PPP}`` phase filenames and written explicitly into the manifest (the
   workflow never parses filenames).

2. Split the cases into train and held-out test - plus an optional validation
   set, empty by default, which is what makes the intermittent validation RMSE
   read ``n/a`` - and train the MeshGraphNet (``WorkflowTrainPhysicsNeMo``
   driving ``TrainPhysicsNeMoMGN``).

3. Evaluate the held-out test cases against their ground-truth phases with
   :class:`monai_physio.WorkflowInferPhysicsNeMo` wrapped in
   :class:`monai_physio.WorkflowInferMovement`.

Why a GNN?
----------
The SSM surface has a fixed topology across all cases and lung tissue is a
continuum: adjacent vertices co-vary smoothly. MeshGraphNet encodes that prior
directly by passing messages along mesh edges, giving an explicit
continuum-deformation inductive bias the MLP must infer from coordinates alone.

Node features (per vertex):   [mean_shape_x, mean_shape_y, mean_shape_z,
                               pca_c1 ... pca_cN, stage]
Edge features (per edge):     [rel_x, rel_y, rel_z, distance]   (from the mean shape)
Output (per vertex):          [dx, dy, dz]  (displacement in mm)

Runtime
-------
Measured on the full 10-case DIR-Lab set with the Tutorial 6 lung template
(179k points, 1.07M mesh-graph edges): one training step of ``batch_size`` 4
takes ~430 ms and peaks near 43 GiB of GPU memory, giving ~9 s per epoch and
roughly 4 hours for the 1500 epochs below. The TCIA-4DLung cohort
(``ParametersTCIALung4DCT.case_ids``, less the held-out case) is about the same
size, so a full run takes about as long. Processor gradient
checkpointing is on by default below (``num_processor_checkpoint_segments``):
even the ~43 GiB unchecked peak leaves little headroom on a 96 GiB card once
driver/framework overhead is added, and on Windows a CUDA process that
exceeds dedicated VRAM silently pages the overflow into system RAM (WDDM's
shared-GPU-memory fallback) instead of raising an out-of-memory error -
training keeps running, just 10-50x slower, with no error to explain why.
Lower ``batch_size`` as a further lever if memory is still tight on a smaller
card.

Data Required
-------------
SSM surfaces: Tutorial 8 output
(``output/tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct/*_HM10395/``)
PCA mean surface: Tutorial 6 output
(``output/tutorial_06_create_statistical_model_tcia_lung_4d_ct/pca_mean_surface.vtp``,
alongside ``pca_model.json``)

Outputs
-------
Manifests, the held-out evaluation and the screenshots are written under
``output/tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct/``:

  * ``manifests_mgn/*_HM10395_manifest.json``  - per-case training manifest
  * ``manifests_mgn/*_HM10395_g0??_ssm_surface_target.vtp`` - displacement targets
  * ``eval_mgn/*_HM10395/``     - predicted surfaces per held-out case
  * ``predicted_surface.png``   - screenshot of the held-out prediction

The model lands in ``ParametersTCIALung4DCT.mgn_weights_directory``
(``network_weights/physicsnemo_mgn_lung_motion/``), where Tutorial 10 reads it:

  * ``mgn_stage_model.pt``      - trained MeshGraphNet checkpoint
  * ``mgn_stage_model_epoch_#####.pt`` - intermittent checkpoints
  * ``pca_mean_surface.vtp``, ``pca_mean_template.vtp``, ``pca_model.json``,
    ``shared_edge_index.pt``, ``shared_edge_features.pt`` and the metadata JSON
    - everything inference needs beside the weights

Everything but the checkpoints is written before the first epoch, so Tutorial 10
can be run against an intermittent checkpoint (its ``epoch`` constant) while
this training run is still going.

Resuming (see ``resume_from``) writes the model to a fresh ``..._1`` sibling of
that directory instead, which is what ``tutorial_results`` reports as
``model_directory`` and what Tutorial 10 then has to be pointed at.
"""

# Imports
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional, cast

import pyvista as pv
from parameters_tcia_lung_4d_ct import TCIA_LUNG_4D_CT

from monai_physio import (
    EvaluateMovementLung,
    MONAIPhysioBase,
    ProcessPhysicsNeMo,
    ProcessTests,
    TrainPhysicsNeMoMGN,
    WorkflowInferMovement,
    WorkflowInferPhysicsNeMo,
    WorkflowTrainPhysicsNeMo,
)


def _write_case_manifest(
    case_dir: Path,
    manifests_dir: Path,
    cohort: EvaluateMovementLung,
    logger: MONAIPhysioBase,
) -> Optional[Path]:
    """Write a per-case manifest JSON; return its path (or None if incomplete).

    A case needs a reference SSM surface, a PCA coefficient file, and at least
    two respiratory-phase surfaces. A case that is missing any of them is skipped
    with the reason logged, so a half-finished Tutorial 8 run is distinguishable
    from one that never ran.  Each phase's training target is its per-vertex
    displacement from the reference surface, and its stage is read from its
    ``g{PPP}`` filename by *cohort*.
    """
    case_id = case_dir.name
    fitted_reference_mesh_file = case_dir / f"{case_id}_ssm_surface.vtp"
    pca_file = case_dir / f"{case_id}_ssm_pca_coefficients.json"
    phase_files = sorted(case_dir.glob(f"{case_id}_g0??_ssm_surface.vtp"))
    missing = []
    if not fitted_reference_mesh_file.exists():
        missing.append(f"reference surface {fitted_reference_mesh_file.name}")
    if not pca_file.exists():
        missing.append(f"PCA coefficients {pca_file.name}")
    if len(phase_files) < 2:
        missing.append(f"at least 2 phase surfaces (found {len(phase_files)})")
    if missing:
        logger.log_warning("Skipping %s: missing %s", case_id, "; ".join(missing))
        return None

    manifest_path: Path = ProcessPhysicsNeMo.write_manifest(
        subject_id=case_id,
        fitted_reference_mesh=fitted_reference_mesh_file,
        pca_coefficients=pca_file,
        phase_meshes=phase_files,
        stages=[cohort.stage_from_filename(path) for path in phase_files],
        output_directory=manifests_dir,
    )
    return manifest_path


# Only run if this script is not imported as a module

# PhysicsNeMo and torch spawn worker processes for data loading. On Windows the
# spawn start method re-imports this script in each child; without the
# __name__ == "__main__" guard around top-level work, that re-import would
# restart training in every worker.
if __name__ == "__main__":
    # Data directory specification
    tutorials_dir = Path(__file__).resolve().parent
    test_mode = ProcessTests.running_as_test()
    # Keep a test run out of the directories a full run reads and writes.
    # Fitted SSM surfaces and PCA coefficients written by Tutorial 8 (lung).
    data_dir = (
        TCIA_LUNG_4D_CT.output_directory(test_mode)
        / "tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct"
    )
    # PCA mean surface written by Tutorial 6 (lung); pca_model.json must sit
    # beside it, which is how Tutorial 6 writes them.
    ssm_mean_surface_file = TCIA_LUNG_4D_CT.pca_mean_surface_file(test_mode)
    # Manifests, evaluation surfaces and screenshots are written here.
    output_dir = (
        TCIA_LUNG_4D_CT.output_directory(test_mode)
        / "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct"
    )
    manifests_dir = output_dir / "manifests_mgn"
    # The trained model goes to the shared weights directory Tutorial 10 loads
    # it from, beside the ICON weights the registration tutorials finetune.
    weights_dir = TCIA_LUNG_4D_CT.mgn_weights_directory(test_mode)

    # Warm-start from a previous run's checkpoint; None trains from scratch. When
    # resuming, training writes to a fresh sibling of weights_dir, e.g.
    # network_weights/physicsnemo_mgn_lung_motion_1/mgn_stage_model_epoch_00200.pt
    resume_from: Optional[Path] = None

    # Training hyperparameters
    epochs = 1500
    batch_size = 4  # mini-batch measured in (case, phase) graphs
    learning_rate = 1.0e-3
    processor_size = 3  # message-passing hops
    hidden_dim = 128
    num_layers = 2  # MLP layers inside each encoder / processor / decoder block
    # Checkpoint every processor layer (max granularity for processor_size=3);
    # see the Runtime section above.
    num_processor_checkpoint_segments = 3

    # Explicit held-out splits; every other discovered case is used for training.
    # The held-out case is the one Tutorial 10 predicts, and is also the case held
    # out of the Tutorial 2 ICON finetuning. Adding a case to val_cases spends it
    # on the intermittent validation RMSE instead of training; empty means that
    # RMSE is reported as "n/a".
    test_cases = [TCIA_LUNG_4D_CT.mgn_hold_out_case]
    val_cases: list[str] = []
    log_level = logging.INFO

    class_name = "tutorial_09_train_physicsnemo_mgn_tcia_lung_4d_ct"
    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # In test mode, train only long enough to learn the motion roughly.
    if test_mode:
        epochs = TCIA_LUNG_4D_CT.mgn_epochs_test

    if not ssm_mean_surface_file.exists():
        raise FileNotFoundError(
            f"Tutorial 6 PCA mean surface not found: {ssm_mean_surface_file}\n"
            "Run tutorials/tutorial_06_create_statistical_model_tcia_lung_4d_ct.py "
            "first."
        )

    # Step 1: build one manifest per valid case and partition into splits.
    cohort = EvaluateMovementLung(log_level=log_level)
    manifests: dict[str, Path] = {}
    # Tutorial 8's output may hold cases from earlier runs; use only case_ids.
    for case_dir in [
        data_dir / c for c in TCIA_LUNG_4D_CT.case_ids if (data_dir / c).is_dir()
    ]:
        manifest_path = _write_case_manifest(case_dir, manifests_dir, cohort, logger)
        if manifest_path is not None:
            manifests[case_dir.name] = manifest_path

    if len(manifests) < 3:
        raise RuntimeError(
            f"Found only {len(manifests)} valid case(s) under {data_dir}; need at "
            "least 3 to hold one out and still train on a population. See the "
            "skip reasons logged above, and run "
            "tutorials/tutorial_08_fit_model_to_4d_patients_tcia_lung_4d_ct.py first."
        )

    unknown = [
        case_id for case_id in test_cases + val_cases if case_id not in manifests
    ]
    if unknown:
        raise ValueError(f"Split cases not found: {unknown}")

    test_manifests = [manifests[case_id] for case_id in test_cases]
    val_manifests = [manifests[case_id] for case_id in val_cases]
    train_manifests = [
        manifest_path
        for case_id, manifest_path in manifests.items()
        if case_id not in test_cases and case_id not in val_cases
    ]
    logger.log_info(
        "Case split - train: %d, val: %d, test: %d",
        len(train_manifests),
        len(val_manifests),
        len(test_manifests),
    )

    # Step 2: train the MeshGraphNet. The training method carries the network and
    # its hyper-parameters; the workflow feeds it manifests and saves the results.
    training_method = TrainPhysicsNeMoMGN(log_level=log_level)
    training_method.set_epochs(epochs)
    training_method.set_batch_size(batch_size)
    training_method.set_learning_rate(learning_rate)
    training_method.set_processor_size(processor_size)
    training_method.set_hidden_dim(hidden_dim)
    training_method.set_num_layers(num_layers)
    training_method.set_num_processor_checkpoint_segments(
        num_processor_checkpoint_segments
    )

    train_workflow = WorkflowTrainPhysicsNeMo(
        train_manifests=train_manifests,
        val_manifests=val_manifests,
        pca_mean_mesh=ssm_mean_surface_file,
        output_directory=weights_dir,
        training_method=training_method,
        log_level=log_level,
    )
    train_workflow.set_resume_from(resume_from)
    train_result = train_workflow.process()

    # Step 3: evaluate held-out test cases against their ground-truth phases.
    # When resuming, training writes to a fresh sibling directory, so evaluate the
    # model from the directory training actually used, not the original weights_dir.
    model_directory = train_result["output_directory"]
    infer_workflow = WorkflowInferPhysicsNeMo(
        model_directory=model_directory, log_level=log_level
    )
    # The targets are displacements from each case's reference surface, so the
    # raw predictions are turned back into surfaces by the displacement decoder.
    displacement_workflow = WorkflowInferMovement(infer_workflow, log_level=log_level)

    tutorial_results: dict[str, Any] = {
        "model_directory": model_directory,
        "cases": {},
    }
    for case_id in test_cases:
        logger.log_info("Evaluating held-out case %s", case_id)
        prediction = displacement_workflow.process(manifests[case_id])
        case_dir = output_dir / "eval_mgn" / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        sid = prediction["subject_id"]
        surfaces: list[Path] = []
        for stage, mesh in zip(prediction["stages"], prediction["stage_meshes"]):
            surfaces.append(case_dir / f"{sid}_s{int(stage * 100):03d}_pred.vtp")
            mesh.save(str(surfaces[-1]))
        tutorial_results["cases"][case_id] = {
            "subject_id": sid,
            "predicted_surfaces": surfaces,
        }

    # Testing: render the first predicted surface of the last held-out case.
    tt = ProcessTests(
        class_name=class_name,
        results_dir=output_dir,
        baselines_dir=tutorials_dir.parent / "tests" / "baselines" / class_name,
        log_level=log_level,
    )
    last_case = tutorial_results["cases"][test_cases[-1]]
    tutorial_results["screenshots"] = [
        tt.save_screenshot_mesh(
            cast(pv.DataSet, pv.read(str(last_case["predicted_surfaces"][0]))),
            "predicted_surface.png",
            camera_position="iso",
            color="limegreen",
        ),
    ]
