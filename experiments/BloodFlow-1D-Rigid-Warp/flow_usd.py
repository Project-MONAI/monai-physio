"""Write and show the USD file of an aortic blood-flow experiment.

The rigid 1D, rigid 3D and FSI experiments share this module. Their results are
NumPy arrays in metres in the frame of their anatomy (Y up).
:func:`save_flow_usd_1d` and :func:`save_flow_usd_3d` write the last beat of a
results folder as the USD file of ``AortaVisualizeFlowNS``, which
``monai-physio-view`` opens. :func:`view` is the command line of the ``view.py``
scripts.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
from pxr import Gf, Usd, UsdGeom

from monai_physio.aorta import AortaFlowParameters, AortaVisualizeFlowNS
from monai_physio.convert_vtk_to_usd import lps_points_to_usd
from monai_physio.usd_schema import write_attributes

USD_FILE = "aorta_flow.usd"
ANATOMY_OPACITY = 0.2
LUMEN_GAP_M = 0.0005  # The remeshed lumen is within 0.2 mm of its source.
CUT_ABOVE_ROOT_MM = 10.0
MOVIE_ELEVATION = 35.0  # Degrees, to look down on the cross-section.
HEART_RATE_BPM = 60.0  # The source LV volume repeats every 1 s.


def to_lps(vectors: np.ndarray) -> np.ndarray:
    """Turn Y-up vectors to the patient axes: left, posterior, superior."""
    return np.stack([vectors[..., 0], -vectors[..., 2], vectors[..., 1]], axis=-1)


def flow_parameters(config: dict[str, Any]) -> AortaFlowParameters:
    """Return the settings of a run; the patient's cuff pressures are unknown."""
    known: dict[str, Any] = {field.name: None for field in fields(AortaFlowParameters)}
    known.update(
        heart_rate_bpm=HEART_RATE_BPM,
        density_kg_m3=config["density_kg_m3"],
        viscosity_pa_s=config["viscosity_pa_s"],
        inflow_smoothing_s=config["waveform_smoothing_s"],
        **{k: v for k, v in config["windkessel"].items() if k in known},
        **config.get("wall", {}),
    )
    return AortaFlowParameters(**known)


def settings(config: dict[str, Any]) -> dict[str, Any]:
    """Return the settings of a run that a USD file holds."""
    names = ("dt_s", "precision", "element_size_mm", "frame_interval_s")
    return {name: config[name] for name in names if name in config}


def save_flow_usd_1d(preparation: Path, results: Path, usd_file: Path) -> None:
    """Write the last beat of the 1D experiment, over its source anatomy."""
    run = json.loads((results / "run.json").read_text(encoding="utf-8"))
    curve_m = np.load(preparation / "geometry.npz")["centerline_m"]
    source = pv.read(preparation / "source.vtp")
    with np.load(results / "fields.npz") as saved:
        flow = saved["inlet_q_m3_s"]
        series = {
            "times_s": saved["times_s"],
            "inlet_flow_m3_s": flow,
            # A rigid tube without branches carries the inflow at every section.
            "flow_m3_s": np.repeat(flow[:, None], len(curve_m), axis=1),
            "velocity_m_s": saved["velocity_m_s"],
            "pressure_pa": saved["pressure_pa"],
        }
        area_m2 = saved["area_m2"]
    result = {
        "run": run,
        "summary": {"heart_rate_bpm": HEART_RATE_BPM},
        "flow_parameters": flow_parameters(run["config"]),
        "settings": settings(run["config"]),
        "series": series,
        "sections": {"area_m2": area_m2},
        "geometry": {
            "centerline": pv.lines_from_points(1e3 * to_lps(curve_m)),
            "surface": pv.PolyData(1e3 * to_lps(source.points), source.faces),
        },
    }
    AortaVisualizeFlowNS().save_flow_usd_1d(result, str(usd_file))


def save_flow_usd_3d(preparation: Path, results: Path, usd_file: Path) -> None:
    """Write the last beat of the rigid 3D or the FSI experiment.

    A run that ends before ``report_from_s`` is written whole, and one without a
    saved frame not at all. The file holds the
    plane of the cross-section, ``CUT_ABOVE_ROOT_MM`` above the root, and the
    source anatomy outside the lumen as a translucent surface when the preparation
    saved it.
    """
    run = json.loads((results / "run.json").read_text(encoding="utf-8"))
    ports = json.loads((preparation / "ports.json").read_text(encoding="utf-8"))
    with np.load(results / "mesh.npz") as saved:
        mesh = dict(saved)
    with np.load(results / "time.npz") as clock:
        times_s = clock["frame_times_s"]
        inflow = clock["frame_inlet_flow_m3_s"]
    if not len(times_s):
        print("The run ended before its first saved frame, so it has no USD file")
        return
    shown = np.flatnonzero(times_s >= run["config"]["report_from_s"] - 1e-9)
    if not len(shown):
        shown = np.arange(len(times_s))
    vertices = len(mesh["points_m"])

    def frames_of(name: str) -> np.ndarray:
        """The written frames of a saved field at the vertices of the mesh."""
        saved = np.load(results / f"{name}.npy", mmap_mode="r")
        return np.asarray(saved[shown[0] :, :vertices], dtype=np.float32)

    frames = {
        "times_s": times_s[shown],
        "inlet_flow_m3_s": inflow[shown],
        "velocity_m_s": to_lps(frames_of("velocity_m_s")),
        "pressure_pa": frames_of("pressure_pa"),
    }
    if (results / "displacement_m.npy").is_file():
        frames["displacement_m"] = to_lps(frames_of("displacement_m"))
    result = {
        "run": run,
        "flow_parameters": flow_parameters(run["config"]),
        "settings": settings(run["config"]),
        "geometry": {
            "ports": {
                name: {"label_id": port["region_id"], "role": port["role"]}
                for name, port in ports.items()
            }
        },
        "mesh": {**mesh, "points_mm": 1e3 * to_lps(mesh["points_m"])},
        "frames": frames,
    }
    AortaVisualizeFlowNS().save_flow_usd(result, str(usd_file))

    stage = Usd.Stage.Open(str(usd_file))
    root_mm = 1e3 * to_lps(np.array(ports["root_inlet"]["center_m"]))
    cut_mm = root_mm + (0.0, 0.0, CUT_ABOVE_ROOT_MM)
    write_attributes(
        stage.GetDefaultPrim(),
        "PhysioViewAPI",
        {"cut_origin_mm": Gf.Vec3d(*cut_mm), "cut_normal": Gf.Vec3d(0, 0, 1)},
    )
    if (preparation / "source.vtp").is_file():
        source = pv.read(preparation / "source.vtp").triangulate()
        faces = mesh["boundary_faces"]
        lumen = pv.make_tri_mesh(np.asarray(mesh["points_m"]), faces)
        distance_m = source.compute_implicit_distance(lumen)["implicit_distance"]
        # The rest coincides with the lumen, and would flicker with it.
        apart = np.abs(distance_m)[source.regular_faces].max(axis=1) > LUMEN_GAP_M
        source = source.extract_cells(apart).extract_surface(algorithm=None)
        anatomy = UsdGeom.Mesh.Define(stage, "/World/source_anatomy")
        points = lps_points_to_usd(1e3 * to_lps(np.asarray(source.points)))
        anatomy.CreatePointsAttr(points)
        anatomy.CreateFaceVertexCountsAttr(np.full(source.n_cells, 3))
        anatomy.CreateFaceVertexIndicesAttr(source.regular_faces.ravel())
        anatomy.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        anatomy.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
        anatomy.CreateDisplayColorAttr([AortaVisualizeFlowNS.LUMEN_COLOR])
        anatomy.CreateDisplayOpacityAttr([ANATOMY_OPACITY])
    stage.Save()


def view(
    description: str,
    usd_file: Path,
    caption: str,
    shown: dict[str, str],
    movie_cut: bool = False,
) -> None:
    """Open the file of a run in the viewer, or save a picture or a movie of it.

    Args:
        description: Help text of the command.
        usd_file: File to show unless the command names one.
        caption: Text at the lower left of pictures and movies.
        shown: Name on the command line -> field of the file. The first one is
            the default, and ``velocity_m_s`` is shown as streamlines.
        movie_cut: Whether a movie shows the field on the cross-section of the
            file, with velocity arrows, inside a translucent lumen.
    """
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("usd", type=Path, nargs="?", default=usd_file)
    parser.add_argument("--field", choices=sorted(shown), default=next(iter(shown)))
    parser.add_argument("--time", type=float, help="Time in the file [s]")
    parser.add_argument("--screenshot", type=Path, help="Image to save")
    parser.add_argument("--movie", type=Path, help="MP4 of the beat to save")
    args = parser.parse_args()
    # The viewer needs the "view" extra, which writing a file does not.
    from monai_physio.view import RecordUSD, launch

    field = shown[args.field]
    is_flow = field == "velocity_m_s"
    if not (args.screenshot or args.movie):
        flow, color_by = ("streamlines", None) if is_flow else ("none", field)
        window = launch(args.usd, time=args.time, flow=flow, color_by=color_by)
        raise SystemExit(window.wait())
    with RecordUSD(args.usd, caption=caption) as record:
        record.set_camera()
        if is_flow:
            record.show_flow("streamlines")
        else:
            record.show_field(field)
        for path in (args.screenshot, args.movie):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        if args.screenshot:
            record.screenshot(args.screenshot, args.time)
        if args.movie:
            if movie_cut:
                record.set_camera(elevation=MOVIE_ELEVATION)
                record.show_cut(field)
            print(json.dumps(record.record_movie(args.movie), indent=2))
