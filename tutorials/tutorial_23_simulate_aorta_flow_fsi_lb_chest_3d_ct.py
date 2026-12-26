"""
Tutorial 23: 3D Lattice-Boltzmann Blood Flow With a Moving Wall in the Tutorial 13 Aorta

Purpose
-------
Repeat Tutorial 21 with the lattice-Boltzmann (LB) blood of Tutorial 22: the
same aorta, inflow, outlets, patient inputs and elastic wall, but the blood
is weakly compressible flow on a lattice instead of incompressible
Navier-Stokes flow on a tetrahedral mesh.

1. **Geometry.** As in Tutorial 21: the aorta and its three arch branches
   on a 1.25 mm grid with a wall shell around the lumen, meshed together by
   netgen.  The lattice is the 1 mm grid of Tutorial 22 inside the lumen
   surface of that mesh, extended 2 mm outside it so that the wall can move
   into it.
2. **Patient inputs.** As in Tutorials 19-22: the heart rate, the systolic
   and diastolic blood pressure and the CT-derived inflow.
3. **Wall.** The prestressed Neo-Hookean wall of Tutorial 21 (meshed
   3.75 mm thick at 0.4 MPa).
4. **Outlets.** As in Tutorial 21 the outlets are calibrated with the wall's
   static compliance in front of them, plus the lattice blood's own small
   compliance (Tutorial 22).
5. **Flow and wall.** :class:`monai_physio.aorta.AortaWorkflowSimulateFlowFSILB`
   couples :class:`monai_physio.WarpFlowLB` to the wall with
   :class:`monai_physio.WarpFluidStructureLB` in 2.5 ms steps for three
   beats.  Each step moves the lattice's wall once, refilling lattice nodes
   that the wall uncovers, and iterates blood and wall to agreement.  The
   wall load is the lattice pressure on the wall triangles.

The model is educational, with the assumptions of Tutorials 21 and 22;
time and lattice convergence are not established.  The lattice blood's
compressibility slows the pulse wave a little (1/c^2 adds 1/c_s^2 with the
20 m/s lattice sound speed c_s), and the coupling relaxation is set from it
(:class:`monai_physio.WarpFluidStructureLB`).  Expect root pressures and
wall motion close to Tutorial 21's.

Prerequisites
-------------
Tutorial 13, whose output this tutorial reads.  A CUDA GPU and NVIDIA cuDSS
(for the wall).  Tutorials 21 and 22 are optional; when their
``summary.json`` files are present the models are compared.

Data Required
-------------
Requires the ``[aorta]`` and ``[view]`` extras (``monai-physio[aorta,view]``;
the viewer renders the screenshots and the movie).  The label ids,
patient inputs and run settings come from ``parameters_chest_3d_ct.py``.

Under ``output/tutorial_13_combine_heart_and_lung_motion_chest_3d_ct/``:

  * ``chest_ct_merged_labelmap.mha`` - the aorta and its branches
  * ``combined_labelmap_000.mha`` ... ``combined_labelmap_099.mha`` - the
    warped labelmaps whose LV volume gives the inflow

When run as a test, the reference LV volume curve
``CHEST_3D_CT.reference_lv_volumes_ml`` (``parameters_chest_3d_ct.py``)
replaces theirs, as in Tutorial 21.

Outputs
-------
Under ``output/tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct/``, a
:class:`monai_physio.view.VisualizeFlowFieldsLB` results folder:

  * ``lattice.npz``, ``time.npz``, ``velocity_m_s.npy``, ``pressure_pa.npy``,
    ``fluid_nodes.npy``, ``wall_displacement_m.npy`` - the lattice, the last
    beat's fields at its nodes, which nodes are fluid and the displacement of
    the lumen surface
  * ``steps.npz``          - root, outlet, wall and solver series of every
    step
  * ``run.json``           - solver settings, compliances and timings
  * ``summary.json``       - last-beat pressures, flows, speeds and wall
    motion
  * ``inflow.json``        - LV volume per frame and the derived inflow
  * ``comparison.json``    - differences from Tutorials 21 and 22, when
    present
  * ``pressure_flow.png``  - root and distal pressure, the flows and the wall
    motion
  * ``peak_systole_pressure.png`` / ``peak_systole_speed.png`` - the fields
    at peak inflow on the voxels that stay fluid all beat
  * ``peak_systole_displacement.png`` - the wall displacement at peak
    inflow on the lumen surface
  * ``pressure_last_beat.mp4`` / ``velocity_last_beat.mp4`` - the last beat's
    pressure and speed (``save_movie``; skipped with a warning when
    imageio-ffmpeg is not installed)

To explore the fields interactively::

  from pathlib import Path
  from monai_physio.view import VisualizeFlowFieldsLB
  from monai_physio.view.viewer_newton import ViewerNewton
  visualize = VisualizeFlowFieldsLB(Path(OUTPUT_DIR))
  visualize.set_streamlines(True)
  ViewerNewton([visualize]).run()

This needs ``pip install monai-physio[view]``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import time
from pathlib import Path
from typing import Any

import itk
import numpy as np
import pyvista as pv
from parameters_chest_3d_ct import CHEST_3D_CT

from monai_physio import MONAIPhysioBase, ProcessTests
from monai_physio.aorta import (
    AortaProcessFlow,
    AortaVisualizeFlowLB,
    AortaWorkflowSimulateFlowFSILB,
)
from monai_physio.view import VisualizeFlowFieldsLB

# Summary values compared with Tutorials 21 and 22.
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
# Wall values compared with Tutorial 21.
WALL_KEYS = (
    "peak_wall_displacement_mm",
    "peak_outward_wall_displacement_mm",
    "volume_strain_percent",
    "lumen_compliance_m3_pa",
    "bramwell_hill_wave_speed_m_s",
)

if __name__ == "__main__":
    log_level = logging.INFO
    class_name = "tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct"
    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # ---- Inputs ------------------------------------------------------------
    test_mode = ProcessTests.running_as_test()
    tutorial_13_dir = CHEST_3D_CT.tutorial_13_directory(test_mode)
    labelmap_file = CHEST_3D_CT.merged_labelmap_file(test_mode)
    frame_files = CHEST_3D_CT.lv_frame_files(test_mode)
    taxonomy = CHEST_3D_CT.segmenter(log_level).taxonomy
    earlier_summaries = {
        "fsi_ns": CHEST_3D_CT.output_directory(test_mode)
        / "tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct"
        / "summary.json",
        "3d_lb": CHEST_3D_CT.output_directory(test_mode)
        / "tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct"
        / "summary.json",
    }
    output_dir = CHEST_3D_CT.output_directory(test_mode) / class_name

    # ---- Parameters --------------------------------------------------------
    # Heart beats simulated; the summary reports the last one.
    beats = CHEST_3D_CT.fsi_lb_beats
    # Coupling step (each holds many lattice steps), the geometry spacing and
    # wall element size of Tutorial 21, the lattice spacing of Tutorial 22
    # and the interval of the saved fields.
    dt_s = CHEST_3D_CT.fsi_lb_dt_s
    geometry_spacing_mm = CHEST_3D_CT.fsi_ns_spacing_mm
    element_size_mm = CHEST_3D_CT.element_size_mm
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

    if not labelmap_file.exists() or not frame_files:
        raise FileNotFoundError(
            f"Tutorial 13 output not found in {tutorial_13_dir}\n"
            "Run tutorial_13_combine_heart_and_lung_motion_chest_3d_ct.py first."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # ---- Per-patient inputs ------------------------------------------------
    # As in Tutorial 21: the patient's heart rate and blood pressure are user
    # inputs, the wall keeps the defaults of AortaFlowParameters, and the
    # inflow is the LV volume loss of Tutorial 13's labelmaps (a reference
    # curve in test mode).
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
    workflow = AortaWorkflowSimulateFlowFSILB(flow_parameters, log_level=log_level)
    workflow.set_aorta_label_ids(CHEST_3D_CT.aorta_label_ids(taxonomy))
    workflow.set_branch_label_ids(CHEST_3D_CT.branch_label_ids(taxonomy))
    workflow.set_beats(beats)
    workflow.set_dt_s(dt_s)
    workflow.set_geometry_spacing_mm(geometry_spacing_mm)
    workflow.set_element_size_mm(element_size_mm)
    workflow.set_spacing_mm(spacing_mm)
    workflow.set_frame_interval_s(frame_interval_s)
    result = workflow.process(
        itk.imread(str(labelmap_file)),
        inflow_m3_s=inflow_m3_s,
        inflow_interval_s=interval_s,
    )
    # The workflow writes no files; the visualize class writes its result.
    visualize = AortaVisualizeFlowLB(log_level=log_level)
    saved = visualize.save_results_3d(result, str(output_dir))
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
        "compliance total %.3g = wall %.3g + lattice %.3g + outlets %.3g m^3/Pa",
        summary["input_systolic_mmhg"],
        summary["input_diastolic_mmhg"],
        summary["input_mean_mmhg"],
        summary["root_systolic_mmhg"],
        summary["root_diastolic_mmhg"],
        summary["root_mean_mmhg"],
        summary["mean_pressure_change_mmhg"],
        summary["total_compliance_m3_pa"],
        summary["wall_compliance_m3_pa"],
        run["lattice_compliance_m3_pa"],
        summary["outlet_total_compliance_m3_pa"],
    )
    logger.log_info(
        "Wall: peak displacement %.2f mm (outward %.2f mm), lumen volume "
        "strain %.1f%%, Bramwell-Hill wave speed %.1f m/s; coupling %.1f "
        "iterations per step (relaxation %.3f), %d unconverged steps; largest "
        "Mach number %.3f; %d lattice nodes stepped in %.1f s",
        summary["peak_wall_displacement_mm"],
        summary["peak_outward_wall_displacement_mm"],
        summary["volume_strain_percent"],
        summary["bramwell_hill_wave_speed_m_s"],
        summary["mean_coupling_iterations"],
        run["coupling"]["relaxation"],
        summary["unconverged_coupling_steps"],
        summary["max_mach"],
        run["lattice_nodes"],
        run["stepping_seconds"],
    )

    # ---- Compare with Tutorials 21 and 22 ----------------------------------
    comparison: dict[str, dict[str, dict[str, float]]] = {}
    for model, summary_file in earlier_summaries.items():
        if not summary_file.exists():
            logger.log_info("No %s summary at %s to compare", model, summary_file)
            continue
        with open(summary_file, encoding="utf-8") as file:
            earlier = json.load(file)
        keys = COMPARED_KEYS + (WALL_KEYS if model == "fsi_ns" else ())
        comparison[model] = {
            key: {model: earlier[key], "fsi_lb": summary[key]} for key in keys
        }
        comparison[model].update(
            {
                f"flow share {name}": {
                    model: earlier["outlet_flow_shares"][name],
                    "fsi_lb": share,
                }
                for name, share in summary["outlet_flow_shares"].items()
            }
        )
        for key, values in comparison[model].items():
            values[f"fsi_lb_minus_{model}"] = values["fsi_lb"] - values[model]
            logger.log_info(
                "%-34s %s %10.4g  FSI LB %10.4g  difference %+10.4g",
                key,
                model.upper(),
                values[model],
                values["fsi_lb"],
                values[f"fsi_lb_minus_{model}"],
            )
    if comparison:
        with open(output_dir / "comparison.json", "w", encoding="utf-8") as file:
            json.dump(comparison, file, indent=2)
    else:
        (output_dir / "comparison.json").unlink(missing_ok=True)

    # ---- Peak-systole views ------------------------------------------------
    # The views of Tutorials 21 and 22: the saved frame of peak inflow, the
    # axial slice 10 mm above the root center and the same camera.  The
    # lattice viewer shows the voxels that stay fluid all beat; the wall
    # displacement is shown on the lumen surface it moves.
    camera = (30, 25)
    viewer = VisualizeFlowFieldsLB(
        output_dir,
        caption=(
            "Neo-Hookean wall; D3Q19 lattice Boltzmann (Warp); RCR outlets\n"
            "Demonstration: time and lattice convergence not established"
        ),
    )
    root_z_m = result["geometry"]["ports"]["root"]["center_mm"][2] * 1e-3
    low_m, high_m = viewer.grid.bounds[4:6]
    viewer.set_slice("z", (root_z_m + 0.010 - low_m) / (high_m - low_m))
    viewer.set_vectors(True)
    view_files = []
    for field, filename in (
        ("pressure", "peak_systole_pressure.png"),
        ("velocity", "peak_systole_speed.png"),
    ):
        viewer.set_field(field)
        viewer.screenshot(output_dir / filename)
        view_files.append(output_dir / filename)
    logger.log_info("Peak-systole view: %s", viewer.snapshot())
    if save_movie:
        for field, filename in (
            ("pressure", "pressure_last_beat.mp4"),
            ("velocity", "velocity_last_beat.mp4"),
        ):
            viewer.set_field(field)
            movie = viewer.record_movie(output_dir / filename)
            logger.log_info("Movie: %s", movie)

    # The lumen surface moved by the wall at peak inflow, at true scale, with
    # the color range of the whole beat.
    lattice = result["lattice"]
    frames = result["frames"]
    peak = int(np.argmax(frames["inlet_flow_m3_s"]))
    displacement_m = frames["wall_displacement_m"]
    surface = pv.PolyData.from_regular_faces(
        lattice["surface_points_mm"] * 1e-3 + displacement_m[peak],
        lattice["surface_faces"],
    )
    surface["Wall displacement (mm)"] = 1e3 * np.linalg.norm(
        displacement_m[peak], axis=1
    )
    plotter: Any = pv.Plotter(off_screen=True, window_size=[1100, 800])
    try:
        plotter.set_background("#101c2b")
        plotter.add_mesh(
            surface,
            scalars="Wall displacement (mm)",
            cmap="viridis",
            clim=(0.0, 1e3 * float(np.linalg.norm(displacement_m, axis=2).max())),
            smooth_shading=True,
            # The layout of the pressure and speed views' bar.
            scalar_bar_args={
                "color": "white",
                "vertical": True,
                "position_x": 0.84,
                "position_y": 0.22,
                "width": 0.1,
                "height": 0.5,
                "title_font_size": 13,
                "label_font_size": 12,
                "n_labels": 5,
                "fmt": "%.2f",
            },
        )
        center = np.asarray(surface.center)
        plotter.camera_position = [
            tuple(center - [0.0, 1.0, 0.0]),
            tuple(center),
            (0.0, 0.0, 1.0),
        ]
        plotter.reset_camera()
        plotter.camera.Zoom(0.85)
        plotter.camera.Azimuth(camera[0])
        plotter.camera.Elevation(camera[1])
        plotter.reset_camera_clipping_range()
        plotter.add_text(
            f"t = {frames['times_s'][peak]:.3f} s\nWall displacement (mm)",
            position="upper_left",
            font_size=11,
            color="white",
        )
        plotter.screenshot(str(output_dir / "peak_systole_displacement.png"))
        view_files.append(output_dir / "peak_systole_displacement.png")
    finally:
        plotter.close()
    logger.log_info("Tutorial 23 took %.1f s", time.perf_counter() - started)

    # Testing: the pressure, flow and wall curves and the peak-systole views.
    screenshots = [Path(plot_file), *view_files]

    tutorial_results = {
        "summary": summary,
        "files": {**saved, "plot": plot_file},
        "screenshots": screenshots,
    }
