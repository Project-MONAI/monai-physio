# Migration Guide - Unreleased

Breaking changes committed since the last release, and how to update code that
depends on them.

MONAI Physio prefers compatibility: public APIs are broken only when the change
is generally beneficial to future users. When a break is unavoidable, the
project does **not** ship deprecation shims or removed-symbol stubs. Instead,
substantial changes ship with code that automates the conversion, and every
break is recorded here in the commit that introduces it.

At release time this file is renamed `migration_<version>.md` and a fresh
`migration_next.md` is started for the next cycle.

## Entry template

Append one section per breaking change, newest last, using this shape:

````markdown
## <symbol, module, or CLI flag> - <one-line summary>

**Change:** what moved, was renamed, or changed signature.

**Why:** the benefit to future users that justified the break.

**Before**

```python
old_call(argument)
```

**After**

```python
new_call(argument, required_option="value")
```

**Automated conversion:** `<path to script or CLI>`, or `None needed`.
````

## VisualizeFlowFieldsBase, VisualizeFlowFieldsNS, AortaVisualizeFlowNS.save_results_1d and save_results_3d - one USD file per flow result

**Change:** `AortaVisualizeFlowNS` writes the fields of a flow result as one
OpenUSD file, with `save_flow_usd` (3D and moving wall) or `save_flow_usd_1d`,
instead of a folder of NumPy and VTK files with `save_results_3d` and
`save_results_1d`, which are gone. The viewer classes that read such a folder,
`VisualizeFlowFieldsBase` and `VisualizeFlowFieldsNS`, are gone too, with
`create_app` and the `trame-pyvista` dependency: `monai-physio-view` shows the
file, and `monai_physio.view.RecordUSD` makes screenshots and movies of it. Both
need `pip install monai-physio[view]` and a GPU. `save_series` still writes
`steps.npz`, `run.json` and `summary.json`.

The USD file holds the velocity at the vertices of the mesh, not at the mid-edge
nodes of the quadratic elements, and single-precision values. A 1D file holds the
last beat at 0.03 s intervals; `steps.npz` keeps every time step. The areas of the
1D sections are the widths of the centerline in the file; their share of the
inflow is no longer saved.

**Why:** one file holds the fields, their units, the blood and wall properties, the
medical images and how all of it is first shown, and any OpenUSD program can open
it. One viewer shows every result.

**Before**

```python
from monai_physio import VisualizeFlowFieldsNS

visualize.save_results_3d(result, folder)
viewer = VisualizeFlowFieldsNS(folder, off_screen=True)
viewer.set_field("pressure")
viewer.screenshot(folder / "pressure.png")
```

**After**

```python
from monai_physio.view import RecordUSD

visualize.save_series(result, folder)
visualize.save_flow_usd(result, folder / "aorta_flow.usd")
with RecordUSD(folder / "aorta_flow.usd") as record:
    record.show_field("pressure_pa")
    record.screenshot(folder / "pressure.png")
```

**Automated conversion:** `python utils/convert_flow_results_to_usd.py FOLDER`
writes the USD file of a saved folder and leaves the folder as it is. Calls of the
removed methods and classes need the replacements above by hand.

## Primvars of converted VTK arrays - named `physio:<name>`

**Change:** `ConvertVTKToUSD`, `WorkflowConvertVTKToUSD` and
`monai-physio-convert-vtk-to-usd` name the primvar of a VTK array `physio:<name>`
instead of `vtk_point_<name>` or `vtk_cell_<name>`. Its interpolation says whether it
holds values per point or per face. A per-face array that shares its name with a
per-point array is named `physio:<name>_face`. `ConversionSettings` has no
`point_array_prefix` and `cell_array_prefix` any more, and `create_primvar` no
`array_name_prefix`. `monai-physio-view` lists a primvar with an old name under its
whole name, and does not find a velocity field in it.

**Why:** one name for a field in every file that MONAI Physio writes, whatever it was
made from.

**Before**

```python
workflow.set_colormap_primvar("vtk_point_stress_c0")
```

**After**

```python
workflow.set_colormap_primvar("physio:stress_c0")
```

**Automated conversion:** `python utils/code_migration/rename_usd_fields.py FILE.usd OUTPUT.usd`
writes a copy of a USD file with the new names. Names in your own code and commands
need the replacement above by hand.

## Aorta branch names - `wall`, `tether`, `clamp` and names that differ only in punctuation are refused

**Change:** `AortaProcessGeometry.prepare`, and so every aorta flow workflow, raises
`ValueError` for a key of `branch_label_ids` that is `wall`, `tether` or `clamp` in any
case, and for keys that are the same once every character other than letters, digits and
underscores is an underscore, such as `LSA 1` and `LSA-1`. It applies whether or not
the result is written to a USD file. `root`, `distal` and equal names were refused
already.

**Why:** ports, the wall, its elastic support and its fixed points are named prims of the USD file of a
run. A port with the name of another one would replace it there, which would only show
after the simulation.

**Before**

```python
workflow.set_branch_label_ids({"LSA 1": 123, "LSA-1": 124})
parameters = AortaFlowParameters(flow_fractions={"lsa 1": 0.1, "lsa-1": 0.1, ...})
```

**After**

```python
workflow.set_branch_label_ids({"LSA_1": 123, "LSA_2": 124})
parameters = AortaFlowParameters(flow_fractions={"lsa_1": 0.1, "lsa_2": 0.1, ...})
```

**Automated conversion:** None needed. Rename the branch, and its key in
`flow_fractions`, by hand.

## AortaVisualizeFlow.save_flow_usd - points without a time code are the shape at rest

**Change:** in the USD file of a run with a moving wall, the default value of the
`points` of `Lumen`, and of `Mesh` in a Navier-Stokes run, is the shape at rest that the
simulation started from. It was the first saved frame. Readers without a time code get
the default value, as `GetPointsAttr().Get()` and `ProcessUSD.load_usd_as_vtk` do. The
time samples, and so what viewers show, are the same as before.

**Why:** `AortaProcessFlowUSD.load_run` can start the simulation again from the file
alone, and any program finds the shape at rest without a new attribute.

**Before**

```python
surface = ProcessUSD().load_usd_as_vtk("aorta_flow.usd", "/World/aorta_flow")
```

**After**

```python
surface = ProcessUSD().load_usd_as_vtk(
    "aorta_flow.usd", "/World/aorta_flow", time_code=0
)
```

**Automated conversion:** None needed. Ask for time code 0 where the first saved frame
is wanted. Files that were written before are not changed.

## Migration scripts in utils/ - moved to `utils/code_migration/`

**Change:** the scripts that convert code and files for a new release are in
`utils/code_migration/`. Their names and arguments are the same:

- `migrate_extract_label_tetrahedra.py`
- `migrate_flow_ns.py`
- `migrate_process_contours.py`
- `rename_tools_to_process.py`
- `rename_usd_fields.py`

`utils/ai_agent_github_reviews.py`, `utils/setup_feature_worktree.py` and
`utils/patches/unigradicon_augment_identity.patch` are gone, with no replacement.

**Why:** the migration scripts are in one place, apart from the other utilities. AI
agents now review pull requests and create worktrees without the removed scripts.

**Before**

```bash
python utils/rename_usd_fields.py FILE.usd OUTPUT.usd
```

**After**

```bash
python utils/code_migration/rename_usd_fields.py FILE.usd OUTPUT.usd
```

**Automated conversion:** None needed. Change the path where a command or script
names one of the five files.

## WorkflowConvertVTKToUSD, monai-physio-convert-vtk-to-usd - velocity and displacement are written as fields

**Change:** an image (`ImageData`) or a mesh of tetrahedra with a point array of vectors
named `velocity` or `displacement`, or so and with a unit at the end, such as
`velocity_mm_s`, now also gives a field, at `/World/Fields/<project name>`. An image with
such an array no longer gives the surface of its box. Other input, including every
surface mesh, is converted as before, and so is one whose field cannot be written, with a
warning.

**Why:** `monai-physio-view` draws arrows, streamlines or particles from the field, as
its user chooses. The surface of a box shows nothing of a flow or motion inside it.

**Before**

```python
workflow = WorkflowConvertVTKToUSD()
workflow.process([flow_image], "flow", "output")  # the surface of the box
```

**After**

```python
workflow = WorkflowConvertVTKToUSD()
workflow.process([flow_image], "flow", "output")  # the field

workflow.set_export_fields(False)  # as before; --no-fields on the command line
workflow.process([flow_image], "flow", "output")
```

**Automated conversion:** None needed.
