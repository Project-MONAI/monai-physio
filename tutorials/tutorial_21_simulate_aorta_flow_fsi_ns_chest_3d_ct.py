"""
Tutorial 21: 3D Navier-Stokes Blood Flow With a Moving Wall in the Tutorial 13 Aorta

Purpose
-------
Repeat Tutorial 20 with an elastic wall: the blood pressure pushes the aortic
wall outward and the moving wall changes the blood flow (two-way
fluid-structure interaction, FSI).  The aorta, inflow and patient inputs are
those of Tutorials 19 and 20.

1. **Geometry.** :class:`monai_physio.aorta.AortaProcessGeometry` (called by the
   workflow) cuts the aorta and opens its three arch branches as in
   Tutorials 19 and 20, on a 1.25 mm grid, and adds a wall shell around the
   lumen.  Netgen fills the lumen and the wall together so that they share
   every interface triangle.
2. **Patient inputs.** As in Tutorials 19 and 20, set in one block below:
   the patient's heart rate and systolic and diastolic blood pressure (the
   example 112/78 mmHg are inputs, not results) and the CT-derived inflow,
   the left-ventricle (LV) volume loss of Tutorial 13's hundred warped
   labelmaps retimed to the heart rate.
3. **Wall.** A Neo-Hookean wall, by default 1.5 mm thick with Young's
   modulus 1 MPa (:class:`AortaFlowParameters`), prestressed so that the
   imaged aorta is its shape at the calibrated pressure where the
   simulation starts, clamped around every outlet and held by weak springs
   standing in for the surrounding tissue.  Netgen needs a shell at
   least three grid spacings thick, so on the 1.25 mm grid the wall is
   meshed 3.75 mm thick at 0.4 MPa, the same modulus times thickness.
4. **Outlets.** As in Tutorials 19 and 20 the outlets end in Windkessels
   calibrated to the input pressures, except that the wall now stores part
   of each stroke in front of them: the workflow measures the wall's
   compliance with a static wall solve (prestressed at the diastolic and
   loaded with the systolic input) and calibrates the outlets with it (much
   less outlet compliance than in Tutorials 19 and 20).
5. **Flow and wall.** :class:`monai_physio.aorta.AortaWorkflowSimulateFlowFSINS`
   couples the 3D blood flow of Tutorial 20 to the wall on the GPU (NVIDIA
   Warp FEM, cuDSS), 2.5 ms steps for three beats, iterating blood and wall to
   agreement every step, and keeps the fields and wall displacement of the
   last beat.

Tutorial 13's heart ejects about 32 mL per beat over about 0.5 s (ejection
fraction about 44%, 1.9 L/min, under two fifths of a resting adult's
output), so the peak inflow, about 140 mL/s, and the speeds are below adult
values, and the outlet resistance fitted to adult pressures is more than
twice an adult's; see Tutorial 19.

The model is educational: a massless wall of uniform thickness and
stiffness, a Newtonian fluid and outlet parameters assumed rather than
measured; time and mesh convergence are not established.  The 3.75 mm,
0.4 MPa surrogate wall is somewhat more compliant than the 1.5 mm, 1 MPa
wall it stands for (keeping modulus times thickness is a thin-wall
approximation), and the wall motion, strain, distensibility and wave speed
reported are the surrogate's.  Expect the root diastolic pressure near the
input and the systolic a few mmHg below it (about 3 mmHg in a reference
run).  Most of that is the lumen being more compliant in the flow than in
the static solve its compliance is measured with (the summary's
``lumen_compliance_m3_pa``, 2.47e-9 m^3/Pa in the reference run, against
the static 2.17e-9 m^3/Pa); the run also starts at the outlet capacitor
pressure (89.5 mmHg) rather than the periodic root pressure of the lumped
model at that phase (92.1 mmHg).  The mean pressure rises by about
0.5 mmHg per beat: the lumped model's own transient plus the three slightly
unequal beats of the inflow (31.67, 31.96 and 31.89 mL), not numerical
leakage, since each beat's volume balance closes within about 0.01 mL.
With the wall in front of the outlets the pressure waveform is rounder, so
the same systolic and diastolic pressures come with a higher mean than in
Tutorials 19 and 20 (about 94 against 92 mmHg).  Expect a wall that bulges about half a millimetre, a lumen
volume change of several percent over the beat and a pulse-wave speed of a
few metres per second.  The run takes about 45-60 minutes.

The blood and wall agree in every step within the coupling tolerances of
:attr:`AortaWorkflowSimulateFlowFSINS.COUPLING`.  Its absolute tolerance,
10 nm, is looser than the FSI experiment's 1 nm: the interface moves only
micrometres per step, so the absolute term decides convergence in nearly
every step, and on a 1 mm netgen mesh of this aorta the float32 blood solve
held the residual near 5-10 nm, so 1 nm capped many steps.  With 10 nm the
inflow minus the outflow and the lumen's volume change stays within about
0.4% of the peak inflow; the summary reports the largest RMS coupling
residual (``max_coupling_residual_m``).

Prerequisites
-------------
Tutorial 13, whose output this tutorial reads.  A CUDA GPU and NVIDIA cuDSS
(the ``nvidia-cudss-cu13`` or ``-cu12`` wheel, or ``CUDSS_LIBRARY`` set to
the library file).  Tutorials 19 and 20 are optional; when their
``summary.json`` files are present the models are compared.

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
Under ``output/tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct/``:

  * ``aorta_flow.usd``     - the last beat's velocity and pressure in the moving
    lumen and the displacement of its wall, with the chest CT, for
    ``monai-physio-view``
  * ``steps.npz``          - root, outlet, wall and solver series of every
    step
  * ``run.json``           - solver settings, compliances and timings
  * ``summary.json``       - last-beat pressures, flows, speeds and wall
    motion
  * ``inflow.json``        - LV volume per frame and the derived inflow
  * ``comparison.json``    - differences from Tutorials 19 and 20, when
    present
  * ``pressure_flow.png``  - root and distal pressure, the flows and the wall
    motion
  * ``peak_systole_pressure.png`` / ``peak_systole_speed.png`` /
    ``peak_systole_displacement.png`` - the pressure on the lumen,
    colored over its values at that time, the streamlines of the flow and the
    wall displacement at peak inflow
  * ``pressure_last_beat.mp4`` / ``velocity_last_beat.mp4`` /
    ``displacement_last_beat.mp4`` - the last beat's pressure, speed and wall
    displacement (``save_movie``; skipped with a warning when imageio-ffmpeg
    is not installed)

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
    AortaWorkflowSimulateFlowFSINS,
)
from monai_physio.view import RecordUSD

# Summary values compared with Tutorials 19 and 20.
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
    class_name = "tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct"
    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # ---- Inputs ------------------------------------------------------------
    test_mode = ProcessTests.running_as_test()
    tutorial_13_dir = CHEST_3D_CT.tutorial_13_directory(test_mode)
    labelmap_file = CHEST_3D_CT.merged_labelmap_file(test_mode)
    frame_files = CHEST_3D_CT.lv_frame_files(test_mode)
    # Tutorial 13 writes its merged labelmap under the ids of this segmenter,
    # whose taxonomy names the aorta, its branches and the left ventricle.
    taxonomy = CHEST_3D_CT.segmenter(log_level).taxonomy
    earlier_summaries = {
        "1d": CHEST_3D_CT.output_directory(test_mode)
        / "tutorial_19_simulate_aorta_flow_1d_ns_chest_3d_ct"
        / "summary.json",
        "3d": CHEST_3D_CT.output_directory(test_mode)
        / "tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct"
        / "summary.json",
    }
    output_dir = CHEST_3D_CT.output_directory(test_mode) / class_name

    # ---- Parameters --------------------------------------------------------
    # Heart beats simulated; the summary reports the last one, the same
    # LV beat as Tutorials 19 and 20 report.
    beats = CHEST_3D_CT.fsi_ns_beats
    # Solver step, grid spacing (which sets the mesh size), largest interior
    # element and the interval of the saved fields.
    dt_s = CHEST_3D_CT.fsi_ns_dt_s
    spacing_mm = CHEST_3D_CT.fsi_ns_spacing_mm
    element_size_mm = CHEST_3D_CT.element_size_mm
    frame_interval_s = CHEST_3D_CT.frame_interval_s
    # Record the last beat's pressure, speed and wall displacement as MP4s
    # (needs imageio-ffmpeg).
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
    # about 120/80 mmHg).  The outlet Windkessels are calibrated to them.  The
    # wall keeps the defaults of AortaFlowParameters (young_modulus_pa,
    # poisson_ratio, wall_thickness_mm, tether_stiffness_pa_m).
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
    workflow = AortaWorkflowSimulateFlowFSINS(flow_parameters, log_level=log_level)
    workflow.set_aorta_label_ids(CHEST_3D_CT.aorta_label_ids(taxonomy))
    workflow.set_branch_label_ids(CHEST_3D_CT.branch_label_ids(taxonomy))
    workflow.set_beats(beats)
    workflow.set_dt_s(dt_s)
    workflow.set_spacing_mm(spacing_mm)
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
        "compliance total %.3g = wall %.3g + outlets %.3g m^3/Pa",
        summary["input_systolic_mmhg"],
        summary["input_diastolic_mmhg"],
        summary["input_mean_mmhg"],
        summary["root_systolic_mmhg"],
        summary["root_diastolic_mmhg"],
        summary["root_mean_mmhg"],
        summary["mean_pressure_change_mmhg"],
        summary["total_compliance_m3_pa"],
        summary["wall_compliance_m3_pa"],
        summary["outlet_total_compliance_m3_pa"],
    )
    logger.log_info(
        "Wall: peak displacement %.2f mm (outward %.2f mm), lumen volume "
        "strain %.1f%%, diameter strain %.1f%%, distensibility %.2e /mmHg, "
        "Bramwell-Hill wave speed %.1f m/s; coupling %.1f iterations per "
        "step, %d unconverged steps",
        summary["peak_wall_displacement_mm"],
        summary["peak_outward_wall_displacement_mm"],
        summary["volume_strain_percent"],
        summary["diameter_strain_percent"],
        summary["distensibility_per_mmhg"],
        summary["bramwell_hill_wave_speed_m_s"],
        summary["mean_coupling_iterations"],
        summary["unconverged_coupling_steps"],
    )

    # ---- Compare with Tutorials 19 and 20 ----------------------------------
    comparison: dict[str, dict[str, dict[str, float]]] = {}
    for model, summary_file in earlier_summaries.items():
        if not summary_file.exists():
            logger.log_info("No %s summary at %s to compare", model, summary_file)
            continue
        with open(summary_file, encoding="utf-8") as file:
            earlier = json.load(file)
        comparison[model] = {
            key: {model: earlier[key], "fsi": summary[key]} for key in COMPARED_KEYS
        }
        comparison[model].update(
            {
                f"flow share {name}": {
                    model: earlier["outlet_flow_shares"][name],
                    "fsi": share,
                }
                for name, share in summary["outlet_flow_shares"].items()
            }
        )
        for key, values in comparison[model].items():
            values[f"fsi_minus_{model}"] = values["fsi"] - values[model]
            logger.log_info(
                "%-26s %s %8.3f  FSI %8.3f  FSI-%s %+7.3f",
                key,
                model.upper(),
                values[model],
                values["fsi"],
                model.upper(),
                values[f"fsi_minus_{model}"],
            )
    if comparison:
        with open(output_dir / "comparison.json", "w", encoding="utf-8") as file:
            json.dump(comparison, file, indent=2)
    else:
        (output_dir / "comparison.json").unlink(missing_ok=True)

    # ---- Peak-systole views ------------------------------------------------
    # The views of Tutorial 20, from the USD file: the frame of peak inflow and
    # the same camera, with the displacement of the wall besides.  The lumen is
    # shown moved by the wall at true scale.
    views = (
        ("pressure_pa", "pressure", "pressure"),
        ("velocity_m_s", "speed", "velocity"),
        ("displacement_m", "displacement", "displacement"),
    )
    view_files = []
    with RecordUSD(
        saved["flow_usd"],
        caption=(
            "Neo-Hookean wall; P2/P1 Warp FEM; RCR outlets; true-scale motion\n"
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
    logger.log_info("Tutorial 21 took %.1f s", time.perf_counter() - started)

    # Testing: the pressure, flow and wall curves and the peak-systole views.
    screenshots = [Path(plot_file), *view_files]

    tutorial_results = {
        "summary": summary,
        "files": {**saved, "plot": plot_file},
        "screenshots": screenshots,
    }
