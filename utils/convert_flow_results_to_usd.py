"""Convert folders of saved aortic flow fields to ``aorta_flow.usd``.

``AortaVisualizeFlowNS`` and ``AortaVisualizeFlowLB`` once wrote the fields of a
flow result as NumPy and VTK files. They now write one OpenUSD file. This script
reads such a folder and writes the file that the current classes write:

- ``mesh.npz``, ``time.npz``, ``velocity_m_s.npy``, ``pressure_pa.npy`` and
  ``displacement_m.npy``: a 3D Navier-Stokes result;
- ``lattice.npz`` with ``wall_displacement_m.npy`` and ``fluid_nodes.npy``: a 3D
  lattice-Boltzmann result;
- ``fields.npz``, ``centerline.vtp`` and ``lumen_surface.vtp``: a 1D result.

``summary.json`` and ``run.json`` give the patient's inputs and the settings.
What the folder does not hold, such as the density and viscosity of the blood,
is left out of the USD file. Nothing in the folder is changed or deleted.

Usage::

    python utils/convert_flow_results_to_usd.py FOLDER [FOLDER ...]
    python utils/convert_flow_results_to_usd.py FOLDER --output FILE.usd
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv

from monai_physio.aorta import (
    AortaFlowParameters,
    AortaVisualizeFlowLB,
    AortaVisualizeFlowNS,
)


def read_result(folder: Path) -> dict[str, Any]:
    """Return a saved folder as the result that a workflow returns."""

    def read_json(name: str) -> dict[str, Any]:
        path = folder / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    summary, run = read_json("summary.json"), read_json("run.json")
    known: dict[str, Any] = {
        field.name: None for field in dataclass_fields(AortaFlowParameters)
    }
    known.update(
        heart_rate_bpm=summary["heart_rate_bpm"],
        systolic_pressure_mmhg=summary.get("input_systolic_mmhg"),
        diastolic_pressure_mmhg=summary.get("input_diastolic_mmhg"),
        wall_thickness_mm=run.get("wall_thickness_mm"),
    )
    result: dict[str, Any] = {
        "summary": summary,
        "run": run,
        "settings": {
            name: run[name]
            for name in ("dt_s", "precision", "element_size_mm", "smagorinsky")
            if name in run
        },
        "flow_parameters": AortaFlowParameters(**known),
    }
    if (folder / "fields.npz").is_file():
        with np.load(folder / "fields.npz") as saved:
            values = dict(saved)
        result["series"] = values
        result["sections"] = {"area_m2": values["area_m2"]}
        result["geometry"] = {
            "centerline": pv.read(folder / "centerline.vtp"),
            "surface": pv.read(folder / "lumen_surface.vtp"),
        }
        return result
    with np.load(folder / "time.npz") as clock:
        result["frames"] = {
            "times_s": clock["frame_times_s"],
            "inlet_flow_m3_s": clock["frame_inlet_flow_m3_s"],
        }
    for path in folder.glob("*.npy"):
        result["frames"][path.stem] = np.load(path, mmap_mode="r")
    domain = "mesh" if (folder / "mesh.npz").is_file() else "lattice"
    with np.load(folder / f"{domain}.npz") as saved:
        result[domain] = dict(saved)
    if domain == "mesh":
        result["mesh"]["points_mm"] = 1e3 * result["mesh"]["points_m"]
    else:
        surface_m = result["lattice"]["surface_points_m"]
        result["lattice"]["surface_points_mm"] = 1e3 * surface_m
    return result


def convert(folder: Path, usd_file: Path) -> None:
    """Write the USD file of a saved folder."""
    result = read_result(folder)
    if "series" in result:
        AortaVisualizeFlowNS().save_flow_usd_1d(result, str(usd_file))
    elif "mesh" in result:
        AortaVisualizeFlowNS().save_flow_usd(result, str(usd_file))
    else:
        AortaVisualizeFlowLB().save_flow_usd(result, str(usd_file))


def main() -> None:
    """Convert the folders named on the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("folders", type=Path, nargs="+", metavar="FOLDER")
    parser.add_argument(
        "--output",
        type=Path,
        help="USD file to write, for one folder (default: FOLDER/aorta_flow.usd)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace a USD file that exists"
    )
    args = parser.parse_args()
    if args.output is not None and len(args.folders) > 1:
        parser.error("--output needs a single folder")
    for folder in args.folders:
        usd_file = args.output or folder / "aorta_flow.usd"
        if usd_file.exists() and not args.overwrite:
            parser.error(f"{usd_file} exists; give --overwrite or --output")
        convert(folder, usd_file)
        print(usd_file)


if __name__ == "__main__":
    main()
