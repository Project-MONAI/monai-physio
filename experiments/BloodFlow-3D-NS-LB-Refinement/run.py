"""Run the rigid-wall NS and LB refinement ladders of the Tutorial 24 aorta.

Each case is the Tutorial 20 (NS) or Tutorial 22 (LB) simulation of the
Tutorial 13 aorta with one resolution changed: the NS element size and time
step together (the reference ladder and the coarse cases), or the LB
lattice spacing and sound speed. Every case runs in
a fresh process, so its timings and peak GPU memory are its own, and writes
``RUNS/<solver>_<a>_<b>.json`` with the last-beat summary, outlet flow shares
and Tutorial 24's timing breakdown. Cases already written are skipped, so an
interrupted ladder resumes.

Usage::

  python experiments/BloodFlow-3D-NS-LB-Refinement/run.py
  python experiments/BloodFlow-3D-NS-LB-Refinement/run.py --case lb 1 20
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Union

ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
# The chest parameters and the timing breakdown are Tutorial 24's own.
sys.path.insert(0, str(REPOSITORY / "tutorials"))


def case_tag(solver: str, first: float, second: float) -> str:
    """Return the file stem of one case, e.g. ``ns_2_5`` or ``lb_1_20``."""
    return f"{solver}_{first:g}_{second:g}"


def scalars(values: dict[str, Any]) -> dict[str, Any]:
    """Keep the JSON scalars of a summary or run dictionary."""
    return {k: v for k, v in values.items() if isinstance(v, (int, float, str, bool))}


def run_case(solver: str, first: float, second: float, runs: Path) -> None:
    """Simulate one case in this process and write its record."""
    import itk
    from parameters_chest_3d_ct import CHEST_3D_CT
    from tutorial_24_compare_aorta_flow_ns_lb_chest_3d_ct import speed

    from monai_physio.aorta import (
        AortaProcessFlow,
        AortaWorkflowSimulateFlow3DLB,
        AortaWorkflowSimulateFlow3DNS,
    )

    labelmap_file = CHEST_3D_CT.merged_labelmap_file(False)
    if not labelmap_file.exists():
        raise SystemExit(f"Run Tutorial 13 first: {labelmap_file} is missing")
    taxonomy = CHEST_3D_CT.segmenter("WARNING").taxonomy
    flow_parameters = CHEST_3D_CT.flow_parameters()
    lv = CHEST_3D_CT.lv_volumes_ml(False, taxonomy)
    inflow, interval = AortaProcessFlow.lv_inflow(lv, flow_parameters.heart_rate_bpm)
    workflow: Union[AortaWorkflowSimulateFlow3DNS, AortaWorkflowSimulateFlow3DLB]
    if solver == "ns":
        workflow = AortaWorkflowSimulateFlow3DNS(flow_parameters, log_level="WARNING")
        workflow.set_beats(CHEST_3D_CT.flow_3d_ns_beats)
        workflow.set_dt_s(second * 1e-3)
        workflow.set_element_size_mm(first)
    else:
        workflow = AortaWorkflowSimulateFlow3DLB(flow_parameters, log_level="WARNING")
        workflow.set_beats(CHEST_3D_CT.flow_3d_lb_beats)
        workflow.set_dt_s(CHEST_3D_CT.flow_3d_lb_dt_s)
        workflow.set_spacing_mm(first)
        workflow.set_sound_speed_m_s(second)
    workflow.set_aorta_label_ids(CHEST_3D_CT.aorta_label_ids(taxonomy))
    workflow.set_branch_label_ids(CHEST_3D_CT.branch_label_ids(taxonomy))
    workflow.set_frame_interval_s(CHEST_3D_CT.frame_interval_s)
    labelmap = itk.imread(str(labelmap_file))

    tic = time.perf_counter()
    result = workflow.process(labelmap, inflow_m3_s=inflow, inflow_interval_s=interval)
    process_seconds = time.perf_counter() - tic

    summary, run = result["summary"], result["run"]
    beat_s = 60.0 / flow_parameters.heart_rate_bpm
    steps_per_beat = beat_s / float(run["dt_s"]) * run.get("lattice_steps_per_step", 1)
    record = {
        "solver": solver,
        "resolution_mm": first,
        "second": second,
        "steps_per_beat": round(steps_per_beat),
        "flow_shares": {k: float(v) for k, v in summary["outlet_flow_shares"].items()},
        "summary": scalars(summary),
        "run": scalars(run),
        "speed": speed(result, beat_s),
        "process_seconds": process_seconds,
    }
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / f"{case_tag(solver, first, second)}.json"
    # Written whole or not at all: a ladder skips any record that exists.
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(record, indent=1), encoding="utf-8")
    partial.replace(path)
    print(
        f"{path.stem}: {record['speed']['seconds_per_beat']:.1f} s per beat, "
        f"{process_seconds:.0f} s in all, systolic "
        f"{summary['root_systolic_mmhg']:.2f} mmHg"
    )


def all_cases() -> list[tuple[str, float, float]]:
    """Return every configured case, LB first (the cheaper ladder)."""
    lb = [("lb", a, b) for a, b in CONFIG["lb_cases_spacing_mm_sound_m_s"]]
    ns = [
        ("ns", a, b)
        for a, b in CONFIG["ns_coarse_cases_element_mm_dt_ms"]
        + CONFIG["ns_cases_element_mm_dt_ms"]
    ]
    return lb + ns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--case",
        nargs=3,
        metavar=("SOLVER", "A", "B"),
        help="Run one case in this process: 'ns ELEMENT_MM DT_MS' or "
        "'lb SPACING_MM SOUND_M_S'. Without it, run every missing case.",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        default=ROOT / "output" / "runs",
        help="Folder of the per-case JSON records.",
    )
    args = parser.parse_args()
    if args.case:
        solver, first, second = args.case[0], float(args.case[1]), float(args.case[2])
        if solver not in ("ns", "lb"):
            parser.error("SOLVER must be 'ns' or 'lb'")
        run_case(solver, first, second, args.runs)
        return
    for solver, first, second in all_cases():
        tag = case_tag(solver, first, second)
        if (args.runs / f"{tag}.json").exists():
            print(f"{tag}: already written")
            continue
        print(f"{time.strftime('%H:%M:%S')} {tag}: starting", flush=True)
        argv = [sys.executable, __file__, "--case", solver, f"{first:g}"]
        argv += [f"{second:g}", "--runs", str(args.runs)]
        subprocess.run(argv, check=True)


if __name__ == "__main__":
    main()
