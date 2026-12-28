"""
Tutorial 19: 1D Rigid-Wall Navier-Stokes Blood Flow in the Tutorial 13 Aorta

Purpose
-------
Simulate the pressure and flow of the aorta Tutorial 13 animated, driven by
the heart Tutorial 13 animated, with the simplest model that still has a
pulse: a rigid tube along the aorta's centerline.  It runs in seconds once
the inputs are read, and Tutorials 20 and 21 repeat it in 3D with a rigid and
an elastic wall.

1. **Geometry.** :class:`monai_physio.aorta.AortaProcessGeometry` (called by the
   workflow) cuts the aorta of the merged chest labelmap normal to its
   centerline 10 mm inside each end, finds where the brachiocephalic trunk,
   left common carotid and left subclavian arteries leave it, and measures the
   lumen area of every section along the centerline.
2. **Patient inputs.** The simulation takes three per-patient inputs, set
   in one block below: the patient's heart rate and systolic and diastolic
   blood pressure, for example a cuff measurement taken with the CT, and
   the aortic inflow derived from the CT.  The left-ventricle (LV) volume of
   each of Tutorial 13's hundred warped labelmaps is counted; with an ideal
   aortic valve the aortic inflow is the LV's volume loss while it empties.
   The series holds three beats and is retimed to the heart rate
   (:meth:`AortaProcessFlow.lv_inflow`).  The example pressures,
   112/78 mmHg, are not simulation results: replace them with your
   patient's.
3. **Outlets.** Each outlet ends in a three-element Windkessel standing for
   the vessels beyond it.  The workflow calibrates their total resistance
   and compliance so that this inflow reproduces the input systolic and
   diastolic pressures in a whole-body Windkessel, and starts them at its
   periodic pressure
   (:meth:`AortaProcessFlow.calibrated`).
4. **Flow.** :class:`monai_physio.aorta.AortaWorkflowSimulateFlow1DNS` imposes
   the outlet flow split (70% distal, 17% BCT, 8% LSA, 5% LCCA) along the
   centerline and evaluates the inertial and Poiseuille pressure drop on the
   GPU with NVIDIA Warp.

This heart is not a typical resting adult's.  Tutorial 13's LV labelmaps
give an ejection fraction of about 44% (72 to 40 mL), a stroke volume of
about 32 mL and, at 60 bpm, a cardiac output of 1.9 L/min, under two fifths
of a resting adult's (the experiments' USD LV mesh of the same heart gives
36 mL).  Ejection is long, about 0.5 s, so the peak inflow, about 140 mL/s,
and the aortic speeds, about 0.55 m/s, are well below adult values (several
hundred mL/s and about 1 m/s).  Adult pressures with this low flow need a
total outlet resistance of about 3.8e8 Pa s/m^3, more than twice a resting
adult's (about 1.65e8), and its proximal 6% then carries most of the pulse:
the proximal resistance times the peak inflow is about 24 of the 33 mmHg,
so the root pressure follows the shape of the inflow.

The model is educational: no wall motion, no convective acceleration and a
flow split fixed by assumption rather than computed.  Expect a simulated root
pressure within a few mmHg of the input pressure (it adds the pressure drop
along the aorta), section-mean velocities around half a meter per second and
a root-to-distal difference of a few mmHg.

Prerequisites
-------------
Tutorial 13, whose output this tutorial reads.  A CUDA GPU.

Data Required
-------------
Requires the ``[aorta]`` extra (``monai-physio[aorta]``).  The label ids,
patient inputs and run settings come from ``parameters_chest_3d_ct.py``.

  * ``data/Chest-CT/Chest-CT.mha`` - the chest CT of Tutorial 13, which the USD
    file shows behind the aorta

Under ``output/tutorial_13_combine_heart_and_lung_motion_chest_3d_ct/``:

  * ``chest_ct_merged_labelmap.mha`` - the aorta and its branches
  * ``combined_labelmap_000.mha`` ... ``combined_labelmap_099.mha`` - the
    warped labelmaps whose LV volume gives the inflow

When run as a test, the reference LV volume curve
``CHEST_3D_CT.reference_lv_volumes_ml`` (``parameters_chest_3d_ct.py``)
replaces theirs: the test-mode Tutorial 13 heart, from a 3 mm copy of the
scan and a briefly trained network, barely moves.  The aorta is still the
test-mode Tutorial 13 one.

Outputs
-------
Under ``output/tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct/``:

  * ``aorta_flow.usd``     - the last beat's pressure, velocity and flow along
    the centerline and on the lumen surface, with the chest CT, for
    ``monai-physio-view``
  * ``steps.npz``          - every time x section field, and the root and outlet
    series
  * ``summary.json``       - last-beat pressures, flows and velocities
  * ``inflow.json``        - LV volume per frame and the derived inflow
  * ``pressure_flow.png``  - root and distal pressure and the outlet flows
  * ``lumen_surface.png``  - the prepared lumen
  * ``velocity_last_beat.mp4`` - the last beat's section-mean velocity along
    the centerline, with the inflow curve (``save_movie``; skipped with a
    warning when imageio-ffmpeg is not installed)

To explore the fields interactively, open the USD file and choose the field
that colors the centerline::

  monai-physio-view OUTPUT_DIR/aorta_flow.usd

This needs ``pip install monai-physio[view]``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import time

import itk
from parameters_chest_3d_ct import CHEST_3D_CT

from monai_physio import MONAIPhysioBase, ProcessTests
from monai_physio.aorta import (
    AortaProcessFlow,
    AortaVisualizeFlowNS,
    AortaWorkflowSimulateFlow1DNS,
)
from monai_physio.view import RecordUSD

if __name__ == "__main__":
    log_level = logging.INFO
    class_name = "tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct"
    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # ---- Inputs ------------------------------------------------------------
    test_mode = ProcessTests.running_as_test()
    tutorial_13_dir = CHEST_3D_CT.tutorial_13_directory(test_mode)
    labelmap_file = CHEST_3D_CT.merged_labelmap_file(test_mode)
    frame_files = CHEST_3D_CT.lv_frame_files(test_mode)
    # Tutorial 13 writes its merged labelmap under the ids of this segmenter,
    # whose taxonomy names the aorta, its branches and the left ventricle.
    taxonomy = CHEST_3D_CT.segmenter(log_level).taxonomy
    output_dir = CHEST_3D_CT.output_directory(test_mode) / class_name

    # ---- Parameters --------------------------------------------------------
    # Heart beats simulated; the summary reports the last one.  The outlets
    # start at their calibrated periodic pressure, so the beats barely drift.
    beats = CHEST_3D_CT.flow_1d_ns_beats
    # Record the last beat's velocity as an MP4 (needs imageio-ffmpeg and the
    # viewer of monai-physio[view]).
    save_movie = True

    if save_movie and not all(
        importlib.util.find_spec(name) for name in ("imageio_ffmpeg", "newton")
    ):
        logger.log_warning(
            "imageio-ffmpeg or monai-physio[view] is not installed; "
            "the movie is skipped"
        )
        save_movie = False

    if not CHEST_3D_CT.chest_ct_file(test_mode).exists():
        raise FileNotFoundError(
            f"Chest CT not found: {CHEST_3D_CT.chest_ct_file(test_mode)}\n"
            "Run: monai-physio-download-data Chest-CT --directory data/Chest-CT"
        )
    if not labelmap_file.exists() or not frame_files:
        raise FileNotFoundError(
            f"Tutorial 13 output not found in {tutorial_13_dir}\n"
            "Run tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py first."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # ---- Per-patient inputs ------------------------------------------------
    # The patient's heart rate and blood pressure (e.g. a cuff measurement
    # with the CT) are user inputs, not simulation results; CHEST_3D_CT holds
    # example values (60 bpm, 112/78 mmHg; typical adult rest: 60-100 bpm,
    # about 120/80 mmHg).  The outlet Windkessels are calibrated to them.
    flow_parameters = CHEST_3D_CT.flow_parameters()
    # The aortic inflow from the CT: the LV volume loss of Tutorial 13's
    # labelmaps, read one frame at a time (a hundred full-resolution
    # labelmaps do not fit in memory together).  A test run's Tutorial 13
    # heart, from a 3 mm copy of the scan and a briefly trained network,
    # barely moves (about 2 mL), so a reference curve of this heart's LV
    # volume stands in for it.
    if test_mode:
        logger.log_info(
            "Test mode: the reference LV volume curve replaces Tutorial 13's, "
            "whose test-mode heart barely moves"
        )
    lv_volume_ml = CHEST_3D_CT.lv_volumes_ml(test_mode, taxonomy)
    inflow_m3_s, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_ml, flow_parameters.heart_rate_bpm
    )
    cardiac_output_l_min = float(inflow_m3_s.mean()) * 6.0e4
    logger.log_info(
        "Patient inputs: blood pressure %.0f/%.0f mmHg, heart rate %.0f bpm; "
        "LV volume %.1f-%.1f mL over %d frames, %.3f s per frame, "
        "cardiac output %.2f L/min",
        flow_parameters.systolic_pressure_mmhg,
        flow_parameters.diastolic_pressure_mmhg,
        flow_parameters.heart_rate_bpm,
        lv_volume_ml.min(),
        lv_volume_ml.max(),
        len(lv_volume_ml),
        interval_s,
        cardiac_output_l_min,
    )

    # ---- Simulate ----------------------------------------------------------
    workflow = AortaWorkflowSimulateFlow1DNS(flow_parameters, log_level=log_level)
    workflow.set_aorta_label_ids(CHEST_3D_CT.aorta_label_ids(taxonomy))
    workflow.set_branch_label_ids(CHEST_3D_CT.branch_label_ids(taxonomy))
    workflow.set_beats(beats)
    result = workflow.process(
        itk.imread(str(labelmap_file)),
        inflow_m3_s=inflow_m3_s,
        inflow_interval_s=interval_s,
    )
    # The workflow writes no files; the visualize class writes its result.
    visualize = AortaVisualizeFlowNS(log_level=log_level)
    saved = visualize.save_series(result, str(output_dir))
    # The aorta and the CT are in the file, or in a case that the flow tutorials
    # share when CHEST_3D_CT.share_case says so.
    case_file = CHEST_3D_CT.flow_case_file(result, test_mode)
    saved["flow_usd"] = visualize.save_flow_usd_1d(
        result,
        str(output_dir / "aorta_flow.usd"),
        frame_interval_s=CHEST_3D_CT.frame_interval_s,
        case_usd_file=case_file,
    )
    if case_file is None:
        # The coronal slice of the CT just behind the lumen.
        CHEST_3D_CT.add_chest_ct(
            saved["flow_usd"], result["geometry"]["surface"].bounds[3], test_mode
        )
    plot_file = visualize.save_plots(result, str(output_dir))
    with open(output_dir / "inflow.json", "w", encoding="utf-8") as file:
        json.dump(
            {
                "lv_volume_ml": lv_volume_ml.tolist(),
                "interval_s": interval_s,
                "inflow_m3_s": inflow_m3_s.tolist(),
                "cardiac_output_l_min": cardiac_output_l_min,
            },
            file,
            indent=2,
        )
    logger.log_info("Tutorial 19 took %.1f s", time.perf_counter() - started)

    summary = result["summary"]
    logger.log_info(
        "Input pressure %.0f/%.0f mmHg (mean %.1f); simulated root pressure "
        "%.1f/%.1f mmHg (mean %.1f, %+.2f mmHg from the beat before); "
        "stroke volume %.1f mL; peak velocity %.2f m/s",
        summary["input_systolic_mmhg"],
        summary["input_diastolic_mmhg"],
        summary["input_mean_mmhg"],
        summary["root_systolic_mmhg"],
        summary["root_diastolic_mmhg"],
        summary["root_mean_mmhg"],
        summary["mean_pressure_change_mmhg"],
        summary["stroke_volume_ml"],
        summary["peak_velocity_m_s"],
    )

    # ---- Last-beat movie ---------------------------------------------------
    # The camera of Tutorials 20-23, with the centerline as thick as the lumen.
    if save_movie:
        with RecordUSD(
            saved["flow_usd"],
            caption=(
                "Rigid wall; 1D section means; RCR outlets\n"
                "Demonstration: not validated physiology"
            ),
        ) as record:
            record.set_camera(azimuth=30, elevation=25)
            movie = record.record_movie(output_dir / "velocity_last_beat.mp4")
        logger.log_info("Movie: %s", movie)

    # Testing: the prepared lumen and the pressure and flow curves.
    tt = ProcessTests(
        class_name=class_name,
        results_dir=output_dir,
        log_level=log_level,
    )
    screenshots = [
        tt.save_screenshot_mesh(
            result["geometry"]["surface"],
            "lumen_surface.png",
            camera_position="xz",
            color="lightcoral",
        ),
        output_dir / "pressure_flow.png",
    ]

    tutorial_results = {
        "summary": summary,
        "files": {**saved, "plot": plot_file},
        "screenshots": screenshots,
    }
