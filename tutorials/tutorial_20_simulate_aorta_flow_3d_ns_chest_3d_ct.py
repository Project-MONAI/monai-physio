"""
Tutorial 20: 3D Rigid-Wall Navier-Stokes Blood Flow in the Tutorial 13 Aorta

Purpose
-------
Repeat Tutorial 19 in three dimensions: the same aorta, the same inflow and
the same outlets, but the full velocity and pressure fields of the lumen
instead of section means along its centerline.  The wall is still rigid;
Tutorial 21 lets it move.

1. **Geometry.** :class:`monai_physio.aorta.AortaProcessGeometry` (called by the
   workflow) cuts the aorta of the merged chest labelmap normal to its
   centerline 10 mm inside each end and opens the brachiocephalic trunk,
   left common carotid and left subclavian arteries as outlets, exactly as
   in Tutorial 19.  Netgen then fills the lumen alone with tetrahedra about
   2 mm across, refined to eight elements across each narrow outlet.
2. **Patient inputs.** As in Tutorial 19, set in one block below: the
   patient's heart rate and systolic and diastolic blood pressure (for
   example a cuff measurement; the example 112/78 mmHg are inputs, not
   results) and the CT-derived inflow, the left-ventricle (LV) volume loss
   of Tutorial 13's hundred warped labelmaps retimed to the heart rate.  The
   inflow enters through the root with a blunt profile.
3. **Outlets.** As in Tutorial 19, each outlet ends in a three-element
   Windkessel from :class:`AortaProcessFlow`, whose totals the workflow
   calibrates to the input pressures and this inflow
   (:meth:`AortaProcessFlow.calibrated`).  In 3D the flow split is
   computed: each outlet takes what its Windkessel and the lumen let
   through.
4. **Flow.** :class:`monai_physio.aorta.AortaWorkflowSimulateFlow3DNS` solves
   the incompressible Navier-Stokes equations with quadratic velocity and linear
   pressure on the GPU (NVIDIA Warp FEM, cuDSS preconditioner), 5 ms steps
   for three beats, and keeps the fields of the last beat.

Tutorial 13's heart ejects about 32 mL per beat over about 0.5 s (ejection
fraction about 44%, 1.9 L/min, under two fifths of a resting adult's
output), so the peak inflow, about 140 mL/s, and the speeds are below adult
values, and the outlet resistance fitted to adult pressures is more than
twice an adult's; see Tutorial 19.

The model is educational: a rigid wall, a Newtonian fluid and outlet
parameters assumed rather than measured; time and mesh convergence are not
established.  Expect simulated root pressures within a few mmHg of the
input pressures, root pressures and flow shares within a few mmHg and a
fraction of a percent of Tutorial 19's, and peak speeds in the arch of
about 0.5-1 m/s; the small branch caps are faster.

Prerequisites
-------------
Tutorial 13, whose output this tutorial reads.  A CUDA GPU and NVIDIA cuDSS
(the ``nvidia-cudss-cu13`` or ``-cu12`` wheel, or ``CUDSS_LIBRARY`` set to
the library file).  Tutorial 19 is optional; when its ``summary.json`` is
present the two models are compared.

Data Required
-------------
Requires the ``[aorta]`` and ``[view]`` extras (``monai-physio[aorta,view]``;
the viewer renders the screenshots and the movie).  The label ids,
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
Under ``output/tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct/``:

  * ``aorta_flow.usd``     - the last beat's velocity and pressure in the lumen,
    with the chest CT, for ``monai-physio-view``
  * ``steps.npz``          - root, outlet and solver series of every step
  * ``run.json``           - solver settings and timings
  * ``summary.json``       - last-beat pressures, flows and speeds
  * ``inflow.json``        - LV volume per frame and the derived inflow
  * ``comparison_1d.json`` - differences from Tutorial 19, when present
  * ``pressure_flow.png``  - root and distal pressure and the outlet flows
  * ``peak_systole_pressure.png`` / ``peak_systole_speed.png`` - the
    pressure on the lumen, colored over its values at that time, and the
    streamlines of the flow at peak inflow
  * ``pressure_last_beat.mp4`` / ``velocity_last_beat.mp4`` - the last beat's
    pressure and speed (``save_movie``; skipped with a warning when
    imageio-ffmpeg is not installed)

To explore the fields interactively, open the USD file; the panels of the
window choose the field, its range and how the flow is shown::

  monai-physio-view OUTPUT_DIR/aorta_flow.usd

This needs ``pip install monai-physio[view]``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import time
from pathlib import Path

import itk
from parameters_chest_3d_ct import CHEST_3D_CT

from monai_physio import MONAIPhysioBase, ProcessTests
from monai_physio.aorta import (
    AortaProcessFlow,
    AortaVisualizeFlowNS,
    AortaWorkflowSimulateFlow3DNS,
)
from monai_physio.view import RecordUSD

# Summary values compared with Tutorial 19's 1D model.
COMPARED_KEYS = (
    "root_systolic_mmhg",
    "root_diastolic_mmhg",
    "root_mean_mmhg",
    "root_pulse_pressure_mmhg",
    "root_to_distal_max_mmhg",
    "root_to_distal_min_mmhg",
    "stroke_volume_ml",
)

if __name__ == "__main__":
    log_level = logging.INFO
    class_name = "tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct"
    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # ---- Inputs ------------------------------------------------------------
    test_mode = ProcessTests.running_as_test()
    tutorial_13_dir = CHEST_3D_CT.tutorial_13_directory(test_mode)
    labelmap_file = CHEST_3D_CT.merged_labelmap_file(test_mode)
    frame_files = CHEST_3D_CT.lv_frame_files(test_mode)
    # Tutorial 13 writes its merged labelmap under the ids of this segmenter,
    # whose taxonomy names the aorta, its branches and the left ventricle.
    taxonomy = CHEST_3D_CT.segmenter(log_level).taxonomy
    tutorial_19_summary = (
        CHEST_3D_CT.output_directory(test_mode)
        / "tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct"
        / "summary.json"
    )
    output_dir = CHEST_3D_CT.output_directory(test_mode) / class_name

    # ---- Parameters --------------------------------------------------------
    # Heart beats simulated; the summary reports the last one.  The outlets
    # start at their calibrated periodic pressure, so the beats barely drift.
    beats = CHEST_3D_CT.flow_3d_ns_beats
    # Solver step, lumen element size and the interval of the saved fields.
    dt_s = CHEST_3D_CT.flow_3d_ns_dt_s
    element_size_mm = CHEST_3D_CT.element_size_mm
    frame_interval_s = CHEST_3D_CT.frame_interval_s
    # Record the last beat's pressure and speed as MP4s (needs imageio-ffmpeg).
    save_movie = True

    # The screenshots at the end are rendered by the viewer: say so before
    # the simulation, not after it.
    if importlib.util.find_spec("newton") is None:
        raise ImportError(
            'The screenshots need the viewer: pip install "monai-physio[view]"'
        )
    if save_movie and importlib.util.find_spec("imageio_ffmpeg") is None:
        logger.log_warning("imageio-ffmpeg is not installed; the movie is skipped")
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
    workflow = AortaWorkflowSimulateFlow3DNS(flow_parameters, log_level=log_level)
    workflow.set_aorta_label_ids(CHEST_3D_CT.aorta_label_ids(taxonomy))
    workflow.set_branch_label_ids(CHEST_3D_CT.branch_label_ids(taxonomy))
    workflow.set_beats(beats)
    workflow.set_dt_s(dt_s)
    workflow.set_element_size_mm(element_size_mm)
    workflow.set_frame_interval_s(frame_interval_s)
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
    saved["flow_usd"] = visualize.save_flow_usd(
        result, str(output_dir / "aorta_flow.usd"), case_usd_file=case_file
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

    summary = result["summary"]
    logger.log_info(
        "Input pressure %.0f/%.0f mmHg (mean %.1f); simulated root pressure "
        "%.1f/%.1f mmHg (mean %.1f, %+.2f mmHg from the beat before); "
        "stroke volume %.1f mL; peak speed %.2f m/s more than %.0f mm from "
        "the outlets",
        summary["input_systolic_mmhg"],
        summary["input_diastolic_mmhg"],
        summary["input_mean_mmhg"],
        summary["root_systolic_mmhg"],
        summary["root_diastolic_mmhg"],
        summary["root_mean_mmhg"],
        summary["mean_pressure_change_mmhg"],
        summary["stroke_volume_ml"],
        summary["peak_speed_away_from_outlets_m_s"],
        AortaWorkflowSimulateFlow3DNS.OUTLET_EXCLUSION_MM,
    )

    # ---- Compare with Tutorial 19 ------------------------------------------
    if tutorial_19_summary.exists():
        with open(tutorial_19_summary, encoding="utf-8") as file:
            summary_1d = json.load(file)
        comparison = {
            key: {
                "1d": summary_1d[key],
                "3d": summary[key],
                "3d_minus_1d": summary[key] - summary_1d[key],
            }
            for key in COMPARED_KEYS
        }
        comparison["outlet_flow_shares"] = {
            name: {
                "1d": summary_1d["outlet_flow_shares"][name],
                "3d": share,
                "3d_minus_1d": share - summary_1d["outlet_flow_shares"][name],
            }
            for name, share in summary["outlet_flow_shares"].items()
        }
        with open(output_dir / "comparison_1d.json", "w", encoding="utf-8") as file:
            json.dump(comparison, file, indent=2)
        for key in COMPARED_KEYS:
            logger.log_info(
                "%-26s 1D %8.2f  3D %8.2f  3D-1D %+7.2f",
                key,
                comparison[key]["1d"],
                comparison[key]["3d"],
                comparison[key]["3d_minus_1d"],
            )
        for name, values in comparison["outlet_flow_shares"].items():
            logger.log_info(
                "%-26s 1D %7.2f%%  3D %7.2f%%  3D-1D %+6.2f points",
                f"flow share {name}",
                100 * values["1d"],
                100 * values["3d"],
                100 * values["3d_minus_1d"],
            )
    else:
        logger.log_info("No Tutorial 19 summary at %s to compare", tutorial_19_summary)
        (output_dir / "comparison_1d.json").unlink(missing_ok=True)

    # ---- Peak-systole views ------------------------------------------------
    # The pictures are made from the USD file, which opens at the frame of peak
    # inflow.  The camera starts anterior, with the patient's left on the right
    # of the image, turns 30 degrees about the vertical to open the arch and
    # tilts 25 degrees.  Pressure is shown on the lumen, and the flow as
    # streamlines colored by speed inside it.
    views = (
        ("pressure_pa", "pressure", "pressure"),
        ("velocity_m_s", "speed", "velocity"),
    )
    view_files = []
    with RecordUSD(
        saved["flow_usd"],
        caption=(
            "Rigid wall; P2/P1 Warp FEM; RCR outlets\n"
            "Demonstration: time and mesh convergence not established"
        ),
    ) as record:
        record.set_camera(azimuth=30, elevation=25)
        for field, picture, movie_name in views:
            if field == "velocity_m_s":
                record.show_flow("streamlines")
            else:
                record.show_field(field)
            view_files.append(output_dir / f"peak_systole_{picture}.png")
            record.screenshot(view_files[-1])
            if save_movie:
                movie = record.record_movie(output_dir / f"{movie_name}_last_beat.mp4")
                logger.log_info("Movie: %s", movie)
    logger.log_info("Tutorial 20 took %.1f s", time.perf_counter() - started)

    # Testing: the pressure and flow curves and the peak-systole views.
    screenshots = [Path(plot_file), *view_files]

    tutorial_results = {
        "summary": summary,
        "files": {**saved, "plot": plot_file},
        "screenshots": screenshots,
    }
