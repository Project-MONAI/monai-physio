"""
Tutorial 22: 3D Rigid-Wall Lattice-Boltzmann Blood Flow in the Tutorial 13 Aorta

Purpose
-------
Repeat Tutorial 20 with a lattice-Boltzmann (LB) solver: the same aorta,
inflow, outlets and patient inputs, but weakly compressible flow on a
lattice of the lumen's voxels instead of incompressible Navier-Stokes flow
on a tetrahedral mesh.  LB needs no mesh and no linear solve, so each time
step is a fixed number of local GPU updates.

1. **Geometry.** :class:`monai_physio.aorta.AortaProcessGeometry` (called by
   the workflow) cuts and opens the aorta exactly as in Tutorials 19 and 20.
   The lattice is the 1 mm grid of points inside the closed lumen surface,
   aligned with the CT axes; each link that crosses the surface finds the
   wall or port triangle it crosses, so the oblique ports and the curved
   wall are resolved below a voxel.
2. **Patient inputs.** As in Tutorial 20: the heart rate and the systolic
   and diastolic blood pressure, and the CT-derived inflow through the root
   with a blunt profile.
3. **Outlets.** As in Tutorial 20, each outlet ends in a three-element
   Windkessel calibrated to the input pressures; the LB solver advances it
   every lattice step.  The lattice blood is slightly compressible (a 20 m/s
   artificial sound speed), and the calibration counts its small compliance
   in front of the outlets.
4. **Flow.** :class:`monai_physio.aorta.AortaWorkflowSimulateFlow3DLB` steps
   :class:`monai_physio.WarpFlowLB` (D3Q19, regularized BGK with a
   Smagorinsky eddy viscosity and two relaxation times beside the wall,
   NVIDIA Warp) for three beats, recording every 1 ms, and keeps the fields
   of the last beat.

The model is educational: a rigid wall, a Newtonian fluid and outlet
parameters assumed rather than measured; lattice convergence is not
established.  Expect root pressures and flow shares within a few mmHg and
percentage points of Tutorial 20's, and peak speeds in the arch of about
0.5-1 m/s.

Prerequisites
-------------
Tutorial 13, whose output this tutorial reads, and a CUDA GPU.  Tutorial 20
is optional; when its ``summary.json`` is present the two solvers are
compared.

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
replaces theirs, as in Tutorial 20.

Outputs
-------
Under ``output/tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct/``:

  * ``aorta_flow.usd``     - the last beat's velocity and pressure at the lattice
    nodes inside the lumen, with the chest CT, for ``monai-physio-view``
  * ``steps.npz``          - root, outlet and solver series of every step
  * ``run.json``           - lattice settings and timings
  * ``summary.json``       - last-beat pressures, flows and speeds
  * ``inflow.json``        - LV volume per frame and the derived inflow
  * ``comparison_ns.json`` - differences from Tutorial 20, when present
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
    AortaVisualizeFlowLB,
    AortaWorkflowSimulateFlow3DLB,
)
from monai_physio.view import RecordUSD

# Summary values compared with Tutorial 20's Navier-Stokes model.
COMPARED_KEYS = (
    "root_systolic_mmhg",
    "root_diastolic_mmhg",
    "root_mean_mmhg",
    "root_pulse_pressure_mmhg",
    "root_to_distal_max_mmhg",
    "root_to_distal_min_mmhg",
    "peak_speed_away_from_outlets_m_s",
    "stroke_volume_ml",
)

if __name__ == "__main__":
    log_level = logging.INFO
    class_name = "tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct"
    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # ---- Inputs ------------------------------------------------------------
    test_mode = ProcessTests.running_as_test()
    tutorial_13_dir = CHEST_3D_CT.tutorial_13_directory(test_mode)
    labelmap_file = CHEST_3D_CT.merged_labelmap_file(test_mode)
    frame_files = CHEST_3D_CT.lv_frame_files(test_mode)
    taxonomy = CHEST_3D_CT.segmenter(log_level).taxonomy
    tutorial_20_summary = (
        CHEST_3D_CT.output_directory(test_mode)
        / "tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct"
        / "summary.json"
    )
    output_dir = CHEST_3D_CT.output_directory(test_mode) / class_name

    # ---- Parameters --------------------------------------------------------
    # Heart beats simulated; the summary reports the last one.
    beats = CHEST_3D_CT.flow_3d_lb_beats
    # Interval of the recorded series and inflow samples (each holds many
    # lattice steps), the lattice spacing and the interval of the saved
    # fields.
    dt_s = CHEST_3D_CT.flow_3d_lb_dt_s
    spacing_mm = CHEST_3D_CT.lattice_spacing_mm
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
    # As in Tutorial 20: the patient's heart rate and blood pressure are user
    # inputs, and the inflow is the LV volume loss of Tutorial 13's
    # labelmaps (a reference curve in test mode).
    flow_parameters = CHEST_3D_CT.flow_parameters()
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
        "LV volume %.1f-%.1f mL over %d frames, cardiac output %.2f L/min",
        flow_parameters.systolic_pressure_mmhg,
        flow_parameters.diastolic_pressure_mmhg,
        flow_parameters.heart_rate_bpm,
        lv_volume_ml.min(),
        lv_volume_ml.max(),
        len(lv_volume_ml),
        cardiac_output_l_min,
    )

    # ---- Simulate ----------------------------------------------------------
    workflow = AortaWorkflowSimulateFlow3DLB(flow_parameters, log_level=log_level)
    workflow.set_aorta_label_ids(CHEST_3D_CT.aorta_label_ids(taxonomy))
    workflow.set_branch_label_ids(CHEST_3D_CT.branch_label_ids(taxonomy))
    workflow.set_beats(beats)
    workflow.set_dt_s(dt_s)
    workflow.set_spacing_mm(spacing_mm)
    workflow.set_frame_interval_s(frame_interval_s)
    result = workflow.process(
        itk.imread(str(labelmap_file)),
        inflow_m3_s=inflow_m3_s,
        inflow_interval_s=interval_s,
    )
    # The workflow writes no files; the visualize class writes its result.
    visualize = AortaVisualizeFlowLB(log_level=log_level)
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
    run = result["run"]
    logger.log_info(
        "Input pressure %.0f/%.0f mmHg (mean %.1f); simulated root pressure "
        "%.1f/%.1f mmHg (mean %.1f, %+.2f mmHg from the beat before); "
        "peak speed %.2f m/s more than %.0f mm from the outlets; largest Mach "
        "number %.3f; %d lattice nodes stepped in %.1f s",
        summary["input_systolic_mmhg"],
        summary["input_diastolic_mmhg"],
        summary["input_mean_mmhg"],
        summary["root_systolic_mmhg"],
        summary["root_diastolic_mmhg"],
        summary["root_mean_mmhg"],
        summary["mean_pressure_change_mmhg"],
        summary["peak_speed_away_from_outlets_m_s"],
        AortaWorkflowSimulateFlow3DLB.OUTLET_EXCLUSION_MM,
        summary["max_mach"],
        run["lattice_nodes"],
        run["stepping_seconds"],
    )

    # ---- Compare with Tutorial 20 ------------------------------------------
    if tutorial_20_summary.exists():
        with open(tutorial_20_summary, encoding="utf-8") as file:
            summary_ns = json.load(file)
        comparison = {
            key: {
                "ns": summary_ns[key],
                "lb": summary[key],
                "lb_minus_ns": summary[key] - summary_ns[key],
            }
            for key in COMPARED_KEYS
        }
        comparison["outlet_flow_shares"] = {
            name: {
                "ns": summary_ns["outlet_flow_shares"][name],
                "lb": share,
                "lb_minus_ns": share - summary_ns["outlet_flow_shares"][name],
            }
            for name, share in summary["outlet_flow_shares"].items()
        }
        with open(output_dir / "comparison_ns.json", "w", encoding="utf-8") as file:
            json.dump(comparison, file, indent=2)
        for key in COMPARED_KEYS:
            logger.log_info(
                "%-34s NS %8.2f  LB %8.2f  LB-NS %+7.2f",
                key,
                comparison[key]["ns"],
                comparison[key]["lb"],
                comparison[key]["lb_minus_ns"],
            )
        for name, values in comparison["outlet_flow_shares"].items():
            logger.log_info(
                "%-34s NS %7.2f%%  LB %7.2f%%  LB-NS %+6.2f points",
                f"flow share {name}",
                100 * values["ns"],
                100 * values["lb"],
                100 * values["lb_minus_ns"],
            )
    else:
        logger.log_info("No Tutorial 20 summary at %s to compare", tutorial_20_summary)
        (output_dir / "comparison_ns.json").unlink(missing_ok=True)

    # ---- Peak-systole views ------------------------------------------------
    # The views of Tutorial 20, from the USD file: the frame of peak inflow and
    # the same camera.
    views = (
        ("pressure_pa", "pressure", "pressure"),
        ("velocity_m_s", "speed", "velocity"),
    )
    view_files = []
    with RecordUSD(
        saved["flow_usd"],
        caption=(
            "Rigid wall; D3Q19 lattice Boltzmann (Warp); RCR outlets\n"
            "Demonstration: time and lattice convergence not established"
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
    logger.log_info("Tutorial 22 took %.1f s", time.perf_counter() - started)

    # Testing: the pressure and flow curves and the peak-systole views.
    screenshots = [Path(plot_file), *view_files]

    tutorial_results = {
        "summary": summary,
        "files": {**saved, "plot": plot_file},
        "screenshots": screenshots,
    }
