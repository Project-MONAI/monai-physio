"""
Tutorial 24: Navier-Stokes Against Lattice Boltzmann in the Tutorial 13 Aorta

Purpose
-------
Compare the two 3D blood-flow solvers of Tutorials 20-23 on the same aorta,
inflow, outlets and patient inputs, for accuracy and for speed: the
incompressible Navier-Stokes (NS) finite elements of Tutorials 20 (rigid
wall) and 21 (moving wall) against the lattice Boltzmann (LB) of Tutorials
22 (rigid wall) and 23 (moving wall).

1. **Agreement.** For each pair (rigid: 20 and 22; moving wall: 21 and 23)
   the last beat's root and outlet pressures and outlet flows, the pressure
   and speed along the centerline at peak inflow and, for the moving wall,
   the wall motion.  The NS result is the reference of the differences;
   neither solver is converged, so they measure agreement, not error
   against the true flow.
2. **Flow balance.** The inflow over the last beat against the outflow and
   the lumen's volume change, for every model.
3. **Speed.** From each tutorial's run record and per-step timings: the
   NS mesh, the solver setup (with the LB lattice) and the stepping, an
   end-to-end time that adds the three, wall-clock per step, per simulated
   millisecond and per
   beat (measured over the last beat, after two beats of warm-up), and the
   GPU memory each tutorial's solver held (not recorded for the coarser
   lattices run here).  The LB-over-NS speedup is reported two
   ways:

   - *at the tutorial defaults*, each solver as its tutorial runs it;
   - *at matched agreement*, LB on the coarsest lattice whose systolic,
     diastolic and mean root pressures and flow shares reproduce Tutorial
     20's NS result within :data:`MATCH_TOLERANCES`.  This tutorial runs the
     rigid LB model on the coarser lattices of :data:`LATTICE_LADDER_MM` to
     find it; the moving-wall pair is compared at the defaults only, since a
     coupled LB run takes most of an hour.

   Matched agreement is not matched accuracy: Tutorial 20's 2 mm mesh is
   itself about 0.3 mmHg from the converged NS root pressures.  A
   refinement study on this aorta
   (``experiments/BloodFlow-3D-NS-LB-Refinement``: rigid walls; NS elements
   from 7 to 1 mm with the time step refined with them, LB lattices from 2
   to 0.5 mm; errors in systolic pressure, pulse pressure and the largest
   root-to-distal drop against the NS solution extrapolated to zero element
   size and time step) found LB faster down to a 0.5 mmHg target.  For
   errors up to 2 mmHg LB took 1.3 s per beat (2 mm lattice) and NS 1.9 s
   (6 mm mesh); at 1 mmHg LB took 1.9 s and NS 4.1 s; at 0.5 mmHg 6.1 s and
   11.8 s; at 0.25 mmHg 33.5 s and 29.8 s.  The tested lattices did not
   reach 0.15 mmHg: at its default 20 m/s sound speed the LB solution
   extrapolates to about 0.5 mmHg from the NS limit, and a faster sound
   raised the error on the 1 mm lattice.  A parameter of the LB wall collision
   was chosen on this aorta, and each run fits its own outlets, so other
   aortas may compare differently.  At each target LB held 14 to 22 times
   less GPU memory.

Timings are comparable only on one GPU with nothing else running on it:
run Tutorials 20-23 and this one on the same machine.  The summary records
each run's device and whether they agree.

Prerequisites
-------------
Tutorials 20, 21, 22 and 23, whose outputs this tutorial reads, run with
this version (for the GPU memory and mesh time records), and Tutorial 13, whose aorta gives
the centerline and the coarser LB runs.  A CUDA GPU.

Data Required
-------------
Requires the ``[aorta]`` extra (``monai-physio[aorta]``).  The label ids,
patient inputs and run settings come from ``parameters_chest_3d_ct.py``.

Outputs
-------
Under ``output/tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct/``:

  * ``summary.json``                  - every comparison, balance and speed
    metric below
  * ``comparison_rigid.png`` / ``comparison_fsi.png`` - the last beat's
    pressures and outlet flows of each pair
  * ``centerline_peak_systole.png``   - pressure and speed along the
    centerline at peak inflow, all four models
  * ``wall_displacement.png``         - the moving-wall pair's wall motion
  * ``speed.png``                     - wall-clock per beat of every model
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import itk
import matplotlib
import numpy as np
from matplotlib.figure import Figure
from parameters_chest_3d_ct import CHEST_3D_CT
from pxr import Usd, UsdGeom
from scipy.spatial import cKDTree

from monai_physio import MONAIPhysioBase, ProcessFlowBoundaries, ProcessTests
from monai_physio.aorta import (
    AortaProcessFlow,
    AortaProcessGeometry,
    AortaVisualizeFlow,
    AortaWorkflowSimulateFlow3DLB,
)
from monai_physio.convert_vtk_to_usd import lps_points_to_usd
from monai_physio.usd_schema import (
    FIELD_PREFIX,
    attribute_name,
    read_attributes,
    read_regions,
)

MMHG = ProcessFlowBoundaries.MMHG_PA
# The tutorials compared: model -> output folder.
TUTORIALS = {
    "rigid_ns": "tutorial_20_simulate_aorta_flow_3d_ns_chest_3d_ct",
    "rigid_lb": "tutorial_22_simulate_aorta_flow_3d_lb_chest_3d_ct",
    "fsi_ns": "tutorial_21_simulate_aorta_flow_fsi_ns_chest_3d_ct",
    "fsi_lb": "tutorial_23_simulate_aorta_flow_fsi_lb_chest_3d_ct",
}
# Each pair: (NS reference, LB).
PAIRS = {"rigid": ("rigid_ns", "rigid_lb"), "fsi": ("fsi_ns", "fsi_lb")}
# Summary values whose LB - NS differences are reported.
SUMMARY_KEYS = (
    "root_systolic_mmhg",
    "root_diastolic_mmhg",
    "root_mean_mmhg",
    "root_pulse_pressure_mmhg",
    "root_to_distal_max_mmhg",
    "root_to_distal_min_mmhg",
    "peak_speed_away_from_outlets_m_s",
    "speed_99_9_percentile_m_s",
)
WALL_KEYS = (
    "peak_wall_displacement_mm",
    "peak_outward_wall_displacement_mm",
    "volume_strain_percent",
    "lumen_compliance_m3_pa",
    "bramwell_hill_wave_speed_m_s",
)
# Matched agreement: the largest LB - NS root pressure difference (mmHg) and
# flow share difference (fraction) allowed.
MATCH_TOLERANCES = {"root_pressure_mmhg": 1.0, "flow_share": 0.01}
# Coarser rigid LB lattices tried for matched agreement, coarsest first;
# Tutorial 22's lattice follows them.
LATTICE_LADDER_MM = (2.0, 1.5, 1.25)
# Field points averaged at each centerline point.
NEIGHBORS = 8


def last_beat(times_s: np.ndarray, beat_s: float) -> np.ndarray:
    """Return which evenly spaced samples fall in the last beat."""
    count = round(beat_s / float(times_s[1] - times_s[0]))
    last = np.zeros(len(times_s), dtype=bool)
    last[-count:] = True
    return last


def load_model(directory: Path) -> dict[str, Any]:
    """Read a 3D flow tutorial's results and its fields at peak inflow.

    The fields come from its ``aorta_flow.usd``, whose clock starts at the first
    saved frame of the simulation: the pressure and speed at the vertices of the
    NS mesh or at the LB lattice nodes, where they are at that time, and the
    displacement of the moving wall at its points in the imaged lumen.
    Positions and vectors are in the axes of the USD file, in metres.
    """
    with open(directory / "summary.json", encoding="utf-8") as file:
        summary = json.load(file)
    with open(directory / "run.json", encoding="utf-8") as file:
        run = json.load(file)
    stage = Usd.Stage.Open(str(directory / "aorta_flow.usd"))
    simulation = stage.GetPrimAtPath("/World/aorta_flow")
    root = stage.GetPrimAtPath("/World/aorta_flow/Conditions/root")
    inflow = root.GetAttribute(attribute_name("PhysioConditionAPI", "flow_m3_s"))
    peak = max(inflow.GetTimeSamples(), key=inflow.Get)
    start_s = read_attributes(simulation, "PhysioSimulationAPI")["start_time_s"]

    def at_peak(prim: str, field: str) -> np.ndarray:
        primvars = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(f"/World/aorta_flow/{prim}"))
        return np.asarray(primvars.GetPrimvar(f"{FIELD_PREFIX}{field}").Get(peak))

    def points(prim: str) -> np.ndarray:
        mesh = UsdGeom.PointBased(stage.GetPrimAtPath(f"/World/aorta_flow/{prim}"))
        return np.asarray(mesh.GetPointsAttr().Get(peak))

    model: dict[str, Any] = {
        "summary": summary,
        "run": run,
        "series": AortaVisualizeFlow.load_series(str(directory / "steps.npz")),
        "peak_s": start_s + peak / stage.GetTimeCodesPerSecond(),
        "pressure": (points("Mesh"), at_peak("Mesh", "pressure_pa")),
        "speed": (
            points("Mesh"),
            np.linalg.norm(at_peak("Mesh", "velocity_m_s"), axis=1),
        ),
    }
    lumen = UsdGeom.Mesh(stage.GetPrimAtPath("/World/aorta_flow/Lumen"))
    if UsdGeom.PrimvarsAPI(lumen).HasPrimvar(f"{FIELD_PREFIX}displacement_m"):
        faces = np.asarray(lumen.GetFaceVertexIndicesAttr().Get(peak)).reshape(-1, 3)
        vertices = np.unique(faces[read_regions(lumen)["wall"]])
        moved = at_peak("Lumen", "displacement_m")
        model["wall"] = ((points("Lumen") - moved)[vertices], moved[vertices])
    return model


def along(field: tuple[np.ndarray, np.ndarray], targets_m: np.ndarray) -> np.ndarray:
    """Return the inverse-distance mean of the nearest field values."""
    points, values = field
    distance, index = cKDTree(points).query(targets_m, k=NEIGHBORS)
    weights = 1.0 / np.maximum(distance, 1e-6)
    return np.asarray(np.sum(weights * values[index], axis=1) / np.sum(weights, axis=1))


def compare_series(
    ns: dict[str, Any], lb: dict[str, Any], beat_s: float
) -> dict[str, float]:
    """Return the last beat's LB - NS pressure and flow differences.

    The LB series are interpolated to the NS times, shifted by the whole
    beats between the two runs' ends so that their last beats line up when
    the runs have different beat counts.  NS reports each outlet flow at
    the end of its step and LB the mean over its step, so the LB flows are
    placed at the middle of their steps.  Pressures are in mmHg
    (``_relative``: over the NS pulse range), flows over the peak inflow.
    """
    last = last_beat(ns["times_s"], beat_s)
    beats = round((lb["times_s"][-1] - ns["times_s"][-1]) / beat_s)
    times = ns["times_s"] + beats * beat_s
    peak_inflow = float(ns["inlet_flow_m3_s"][last].max())
    traces = {"root_pressure": (ns["root_pressure_pa"], lb["root_pressure_pa"])}
    traces.update(
        {
            f"{name}_pressure": (values, lb["outlet_pressure_pa"][name])
            for name, values in ns["outlet_pressure_pa"].items()
        }
    )
    differences: dict[str, float] = {}
    for name, (reference, other) in traces.items():
        reference = reference[last] / MMHG
        difference = np.interp(times[last], lb["times_s"], other) / MMHG - reference
        differences[f"{name}_rms_mmhg"] = float(np.sqrt(np.mean(difference**2)))
        differences[f"{name}_max_abs_mmhg"] = float(np.abs(difference).max())
        differences[f"{name}_rms_relative"] = float(
            np.sqrt(np.mean(difference**2)) / np.ptp(reference)
        )
    lb_dt_s = float(lb["times_s"][1] - lb["times_s"][0])
    flow_times = lb["times_s"] - 0.5 * lb_dt_s
    for name, values in ns["outlet_flow_m3_s"].items():
        other = np.interp(times[last], flow_times, lb["outlet_flow_m3_s"][name])
        difference = other - values[last]
        differences[f"{name}_flow_rms_relative"] = float(
            np.sqrt(np.mean(difference**2)) / peak_inflow
        )
    return differences


def flow_balance(series: dict[str, Any], beat_s: float) -> dict[str, Any]:
    """Return the last beat's inflow, outflow and lumen volume change in mL."""
    times = series["times_s"]
    last = last_beat(times, beat_s)
    dt_s = float(times[1] - times[0])
    inflow = float(np.sum(series["inlet_flow_m3_s"][last]) * dt_s)
    outflow = {
        name: float(np.sum(values[last]) * dt_s)
        for name, values in series["outlet_flow_m3_s"].items()
    }
    stored = 0.0
    if "volume_m3" in series:
        volume = series["volume_m3"]
        stored = float(volume[-1] - volume[~last][-1])
    imbalance = inflow - sum(outflow.values()) - stored
    return {
        "inflow_ml": inflow * 1e6,
        "outflow_ml": {name: value * 1e6 for name, value in outflow.items()},
        "lumen_volume_change_ml": stored * 1e6,
        "imbalance_relative": imbalance / inflow,
    }


def speed(model: dict[str, Any], beat_s: float) -> dict[str, Any]:
    """Return the setup, stepping and warm per-step, per-ms and per-beat times.

    ``end_to_end_seconds`` adds the domain (NS mesh), solver setup (LB
    lattice) and stepping times; the shared geometry preparation is not
    counted.
    """
    run, series = model["run"], model["series"]
    warm = series["step_seconds"][last_beat(series["times_s"], beat_s)]
    dt_s = float(run["dt_s"])
    timing = {
        "device": run["device"],
        "dt_s": dt_s,
        "steps": run["steps"],
        "domain_seconds": run["domain_seconds"],
        "setup_seconds": run["setup_seconds"],
        "stepping_seconds": run["stepping_seconds"],
        "end_to_end_seconds": run["domain_seconds"]
        + run["setup_seconds"]
        + run["stepping_seconds"],
        "first_step_seconds": float(series["step_seconds"][0]),
        "seconds_per_step": float(warm.mean()),
        "seconds_per_simulated_ms": float(warm.mean() / (dt_s * 1e3)),
        "seconds_per_beat": float(warm.sum()),
        "peak_gpu_memory_gb": run.get("peak_gpu_memory_gb"),
    }
    if "lattice_steps_per_step" in run:
        timing["lattice_nodes"] = run["lattice_nodes"]
        timing["seconds_per_lattice_step"] = timing["seconds_per_step"] / float(
            run["lattice_steps_per_step"]
        )
    if "mean_coupling_iterations" in model["summary"]:
        timing["mean_coupling_iterations"] = model["summary"][
            "mean_coupling_iterations"
        ]
    # The coupled LB step's split between the blood and the wall.
    for part in ("lattice", "wall"):
        if f"{part}_seconds" in series:
            timing[f"{part}_fraction"] = float(
                series[f"{part}_seconds"][last_beat(series["times_s"], beat_s)].sum()
                / warm.sum()
            )
    return timing


def agreement(ns: dict[str, Any], lb: dict[str, Any]) -> dict[str, float]:
    """Return the largest root pressure and flow share differences."""
    return {
        "root_pressure_mmhg": max(
            abs(lb[key] - ns[key])
            for key in ("root_systolic_mmhg", "root_diastolic_mmhg", "root_mean_mmhg")
        ),
        "flow_share": max(
            abs(share - ns["outlet_flow_shares"][name])
            for name, share in lb["outlet_flow_shares"].items()
        ),
    }


if __name__ == "__main__":
    log_level = logging.INFO
    class_name = "tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct"
    logger = MONAIPhysioBase(class_name=class_name, log_level=log_level)

    # ---- Inputs ------------------------------------------------------------
    test_mode = ProcessTests.running_as_test()
    root = CHEST_3D_CT.output_directory(test_mode)
    labelmap_file = CHEST_3D_CT.merged_labelmap_file(test_mode)
    taxonomy = CHEST_3D_CT.segmenter(log_level).taxonomy
    output_dir = root / class_name
    missing = [
        name
        for name in TUTORIALS.values()
        if not (root / name / "aorta_flow.usd").is_file()
    ]
    if missing or not labelmap_file.exists():
        raise FileNotFoundError(
            f"Outputs of {missing or 'Tutorial 13'} not found under {root}\n"
            "Run Tutorials 13 and 20-23 first."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    models = {model: load_model(root / name) for model, name in TUTORIALS.items()}
    flow_parameters = CHEST_3D_CT.flow_parameters()
    beat_s = 60.0 / flow_parameters.heart_rate_bpm
    devices = {model: values["run"]["device"] for model, values in models.items()}
    if len(set(devices.values())) > 1:
        logger.log_warning("The runs used different GPUs: %s", devices)

    # ---- Agreement ---------------------------------------------------------
    # The centerline of the prepared aorta, in the frame of the USD files.
    geometry = AortaProcessGeometry(log_level=log_level).prepare(
        itk.imread(str(labelmap_file)),
        aorta_label_ids=CHEST_3D_CT.aorta_label_ids(taxonomy),
        branch_label_ids=CHEST_3D_CT.branch_label_ids(taxonomy),
    )
    centerline = geometry["centerline"]
    centerline_m = np.asarray(lps_points_to_usd(np.asarray(centerline.points)))
    arc_mm = np.asarray(centerline.point_data["arc_length_mm"])
    profiles = {
        model: {
            "pressure_mmhg": along(values["pressure"], centerline_m) / MMHG,
            "speed_m_s": along(values["speed"], centerline_m),
        }
        for model, values in models.items()
    }
    summary: dict[str, Any] = {
        "devices": devices,
        "same_device": len(set(devices.values())) == 1,
        "flow_balance": {
            model: flow_balance(values["series"], beat_s)
            for model, values in models.items()
        },
    }
    for pair, (ns_name, lb_name) in PAIRS.items():
        ns, lb = models[ns_name], models[lb_name]
        keys = SUMMARY_KEYS + (WALL_KEYS if pair == "fsi" else ())
        comparison: dict[str, Any] = {
            "summary": {
                key: {
                    "ns": ns["summary"][key],
                    "lb": lb["summary"][key],
                    "lb_minus_ns": lb["summary"][key] - ns["summary"][key],
                    "relative": (lb["summary"][key] - ns["summary"][key])
                    / abs(ns["summary"][key]),
                }
                for key in keys
            },
            "flow_shares": {
                name: {
                    "ns": share,
                    "lb": lb["summary"]["outlet_flow_shares"][name],
                    "lb_minus_ns": lb["summary"]["outlet_flow_shares"][name] - share,
                }
                for name, share in ns["summary"]["outlet_flow_shares"].items()
            },
            "series": compare_series(ns["series"], lb["series"], beat_s),
            "centerline": {},
        }
        for field, unit in (("pressure_mmhg", "mmhg"), ("speed_m_s", "m_s")):
            reference = profiles[ns_name][field]
            difference = profiles[lb_name][field] - reference
            comparison["centerline"][f"{field.split('_')[0]}_rms_{unit}"] = float(
                np.sqrt(np.mean(difference**2))
            )
            comparison["centerline"][f"{field.split('_')[0]}_rms_relative"] = float(
                np.sqrt(np.mean(difference**2)) / np.ptp(reference)
            )
        if pair == "fsi":
            # Each LB wall vertex against the nearest NS one (the two netgen
            # meshes of the same geometry nearly share their vertices).
            ns_points, ns_moved = ns["wall"]
            lb_points, lb_moved = lb["wall"]
            distance, nearest = cKDTree(ns_points).query(lb_points)
            reference = np.linalg.norm(ns_moved[nearest], axis=1)
            difference = np.linalg.norm(lb_moved, axis=1) - reference
            comparison["wall"] = {
                "vertex_match_max_mm": float(np.max(distance) * 1e3),
                "displacement_rms_mm": float(np.sqrt(np.mean(difference**2)) * 1e3),
                "displacement_rms_relative": float(
                    np.sqrt(np.mean(difference**2)) / reference.max()
                ),
            }
        summary[pair] = comparison
        logger.log_info(
            "%s: root pressure LB - NS RMS %.2f mmHg (max %.2f); centerline "
            "pressure RMS %.2f mmHg, speed RMS %.3f m/s",
            pair,
            comparison["series"]["root_pressure_rms_mmhg"],
            comparison["series"]["root_pressure_max_abs_mmhg"],
            comparison["centerline"]["pressure_rms_mmhg"],
            comparison["centerline"]["speed_rms_m_s"],
        )

    # ---- Speed at the tutorial defaults ------------------------------------
    timings = {model: speed(values, beat_s) for model, values in models.items()}
    summary["speed"] = timings
    summary["speedup_lb_over_ns"] = {
        "tutorial_defaults": {
            pair: {
                "per_beat": timings[ns_name]["seconds_per_beat"]
                / timings[lb_name]["seconds_per_beat"],
                "end_to_end": timings[ns_name]["end_to_end_seconds"]
                / timings[lb_name]["end_to_end_seconds"],
            }
            for pair, (ns_name, lb_name) in PAIRS.items()
        }
    }

    # ---- Speed at matched agreement (rigid) --------------------------------
    # Tutorial 22's inputs and settings on coarser lattices, after Tutorial
    # 22's own lattice.
    lv_volume_ml = CHEST_3D_CT.lv_volumes_ml(test_mode, taxonomy)
    inflow_m3_s, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_ml, flow_parameters.heart_rate_bpm
    )
    rigid_ns = models["rigid_ns"]
    ladder: dict[str, Any] = {}
    for spacing_mm in LATTICE_LADDER_MM:
        workflow = AortaWorkflowSimulateFlow3DLB(flow_parameters, log_level=log_level)
        workflow.set_beats(CHEST_3D_CT.flow_3d_lb_beats)
        workflow.set_dt_s(CHEST_3D_CT.flow_3d_lb_dt_s)
        workflow.set_frame_interval_s(CHEST_3D_CT.frame_interval_s)
        workflow.set_spacing_mm(spacing_mm)
        result = workflow.process(
            geometry=geometry, inflow_m3_s=inflow_m3_s, inflow_interval_s=interval_s
        )
        coarse = {
            "summary": result["summary"],
            "run": result["run"],
            "series": result["series"],
        }
        timing = speed(coarse, beat_s)
        # Each run here reuses the GPU memory the previous one freed, so the
        # device's free memory does not measure it.
        del timing["peak_gpu_memory_gb"]
        ladder[f"{spacing_mm:g}"] = {
            "agreement": agreement(rigid_ns["summary"], result["summary"]),
            "speed": timing,
        }
    ladder[f"{CHEST_3D_CT.lattice_spacing_mm:g}"] = {
        "agreement": agreement(rigid_ns["summary"], models["rigid_lb"]["summary"]),
        "speed": timings["rigid_lb"],
    }
    matched = next(
        (
            spacing
            for spacing, values in ladder.items()
            if all(
                values["agreement"][key] <= tolerance
                for key, tolerance in MATCH_TOLERANCES.items()
            )
        ),
        None,
    )
    summary["matched_agreement"] = {
        "tolerances": MATCH_TOLERANCES,
        "lattices": ladder,
        "rigid_lattice_spacing_mm": matched,
    }
    summary["speedup_lb_over_ns"]["matched_agreement"] = {
        "rigid": None
        if matched is None
        else {
            "per_beat": timings["rigid_ns"]["seconds_per_beat"]
            / ladder[matched]["speed"]["seconds_per_beat"],
        }
    }
    for pair, values in summary["speedup_lb_over_ns"]["tutorial_defaults"].items():
        logger.log_info(
            "%s: LB over NS speedup %.1fx per beat, %.1fx end to end",
            pair,
            values["per_beat"],
            values["end_to_end"],
        )
    logger.log_info(
        "Rigid LB agreeing with Tutorial 20 within %s (agreement, not accuracy): "
        "%s mm lattice, %s",
        MATCH_TOLERANCES,
        matched,
        summary["speedup_lb_over_ns"]["matched_agreement"]["rigid"],
    )
    with open(output_dir / "summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    # ---- Plots -------------------------------------------------------------
    # Axis limits at round numbers, not a margin beyond the data: the axes
    # then stay where they are when a rerun moves a curve slightly.
    with matplotlib.rc_context({"axes.autolimit_mode": "round_numbers"}):
        visualize = AortaVisualizeFlow(log_level=log_level)
        plot_files = [
            Path(
                visualize.save_overlay_plot(
                    {"NS": models[ns_name]["series"], "LB": models[lb_name]["series"]},
                    beat_s,
                    str(output_dir / f"comparison_{pair}.png"),
                )
            )
            for pair, (ns_name, lb_name) in PAIRS.items()
        ]

        figure = Figure(figsize=(9.0, 7.0))
        pressure_axis, speed_axis = figure.subplots(2, 1, sharex=True)
        for k, (model, profile) in enumerate(profiles.items()):
            style = {"color": f"C{k // 2}", "linestyle": "-" if k % 2 == 0 else "--"}
            label = f"{model} (t = {models[model]['peak_s']:.2f} s)"
            pressure_axis.plot(arc_mm, profile["pressure_mmhg"], label=label, **style)
            speed_axis.plot(arc_mm, profile["speed_m_s"], label=label, **style)
        pressure_axis.set_ylabel("Pressure (mmHg)")
        speed_axis.set_ylabel("Speed (m/s)")
        speed_axis.set_ylim(bottom=0.0)
        speed_axis.set_xlabel("Centerline arc length from the root (mm)")
        pressure_axis.legend(fontsize="small", loc="upper right")
        figure.suptitle("Peak inflow along the centerline")
        figure.tight_layout()
        plot_files.append(output_dir / "centerline_peak_systole.png")
        figure.savefig(plot_files[-1], dpi=100)

        figure = Figure(figsize=(9.0, 7.0))
        motion_axis, vertex_axis = figure.subplots(2, 1)
        for model, dashes in (("fsi_ns", "-"), ("fsi_lb", "--")):
            wall_series = models[model]["series"]
            last = last_beat(wall_series["times_s"], beat_s)
            # Time within the last beat, so runs of different beat counts overlay.
            in_beat = wall_series["times_s"][last] - (
                wall_series["times_s"][-1] - beat_s
            )
            motion_axis.plot(
                in_beat,
                wall_series["max_displacement_m"][last] * 1e3,
                color="C0",
                linestyle=dashes,
                label=f"{model} largest displacement (mm)",
            )
            volume = wall_series["volume_m3"][last]
            motion_axis.plot(
                in_beat,
                (volume - volume.min()) * 1e6,
                color="C1",
                linestyle=dashes,
                label=f"{model} lumen volume change (mL)",
            )
        motion_axis.set_xlabel("Time in the last beat (s)")
        motion_axis.legend(fontsize="small", loc="upper right")
        ns_points, ns_moved = models["fsi_ns"]["wall"]
        lb_points, lb_moved = models["fsi_lb"]["wall"]
        nearest = cKDTree(ns_points).query(lb_points)[1]
        vertex_axis.scatter(
            np.linalg.norm(ns_moved[nearest], axis=1) * 1e3,
            np.linalg.norm(lb_moved, axis=1) * 1e3,
            s=2,
        )
        top = 1e3 * float(np.linalg.norm(ns_moved, axis=1).max())
        vertex_axis.plot([0, top], [0, top], color="black", linewidth=0.8)
        vertex_axis.set_xlabel("NS wall displacement at peak inflow (mm)")
        vertex_axis.set_ylabel("LB (mm)")
        figure.tight_layout()
        plot_files.append(output_dir / "wall_displacement.png")
        figure.savefig(plot_files[-1], dpi=100)

        figure = Figure(figsize=(8.0, 4.5))
        axis = figure.subplots()
        bars = {model: timings[model]["seconds_per_beat"] for model in timings}
        if matched is not None and matched != f"{CHEST_3D_CT.lattice_spacing_mm:g}":
            bars[f"rigid_lb {matched} mm"] = ladder[matched]["speed"][
                "seconds_per_beat"
            ]
        axis.bar(
            list(bars), list(bars.values()), color=[f"C{k}" for k in range(len(bars))]
        )
        axis.set_yscale("log")
        axis.set_ylabel("Wall-clock per simulated beat (s)")
        figure.tight_layout()
        figure.savefig(output_dir / "speed.png", dpi=100)

    # Testing: the agreement plots; the timings vary from run to run.
    screenshots = plot_files

    tutorial_results = {
        "summary": summary,
        "files": {
            "summary": str(output_dir / "summary.json"),
            "speed": str(output_dir / "speed.png"),
        },
        "screenshots": screenshots,
    }
