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

## WorkflowReconstructHighres4DCT - renamed to WorkflowReconstruct4D

**Change:** The workflow, its module, its CLI and its tutorials were renamed:

| Old | New |
| --- | --- |
| `WorkflowReconstructHighres4DCT` | `WorkflowReconstruct4D` |
| `monai_physio.workflow_reconstruct_highres_4d_ct` | `monai_physio.workflow_reconstruct_4d` |
| `monai_physio.cli.reconstruct_highres_4d_ct` | `monai_physio.cli.reconstruct_4d` |
| `monai-physio-reconstruct-highres-4d-ct` | `monai-physio-reconstruct-4d` |
| `tutorial_03_reconstruct_highres_slicer_heart_4d_ct` | `tutorial_03_reconstruct_slicer_heart_4d_ct` |
| `tutorial_03_reconstruct_highres_tcia_lung_4d_ct` | `tutorial_03_reconstruct_tcia_lung_4d_ct` |

The tutorial output directories and test baselines carry the new tutorial
names. Re-run `pip install -e .` (or reinstall the package) so the renamed
console script is registered. Behavior and arguments are unchanged.

**Why:** the workflow is a general 4D reconstruction, not specific to a
high-resolution reference, and the new names are shorter and follow the other
`workflow_*` and CLI names.

**Before**

```python
from monai_physio import WorkflowReconstructHighres4DCT

workflow = WorkflowReconstructHighres4DCT(images, reference)
```

```bash
monai-physio-reconstruct-highres-4d-ct ...
```

**After**

```python
from monai_physio import WorkflowReconstruct4D

workflow = WorkflowReconstruct4D(images, reference)
```

```bash
monai-physio-reconstruct-4d ...
```

**Automated conversion:** run both commands from the root of the code to
convert (GNU sed, for example from Git Bash on Windows). The first rewrites
references in tracked and untracked text files; `git grep -I` skips binary
files, and `--untracked` includes files not yet committed. It needs a Git
checkout; outside one, replace `--untracked` with `--no-index`. `sed -b` keeps
Windows (CRLF) line endings, and `xargs -r` skips `sed` when nothing matches.

```bash
git grep -lzI --untracked -E 'WorkflowReconstructHighres4DCT|reconstruct[-_]highres[-_]4d[-_]ct|tutorial_03_reconstruct_highres_' | xargs -0 -r sed -b -i -E 's/WorkflowReconstructHighres4DCT/WorkflowReconstruct4D/g; s/monai-physio-reconstruct-highres-4d-ct/monai-physio-reconstruct-4d/g; s/workflow_reconstruct_highres_4d_ct/workflow_reconstruct_4d/g; s/reconstruct_highres_4d_ct/reconstruct_4d/g; s/tutorial_03_reconstruct_highres_/tutorial_03_reconstruct_/g'
```

The second renames copied tutorial files and their output directories, so
references rewritten above still resolve (use `git mv` instead of `mv` to keep
history for tracked files):

```bash
find . -depth -name 'tutorial_03_reconstruct_highres_*' -not -path './.git/*' |
  while IFS= read -r f; do
    mv "$f" "$(dirname "$f")/$(basename "$f" | sed 's/^tutorial_03_reconstruct_highres_/tutorial_03_reconstruct_/')"
  done
```

## restrict_deformation_field_to_normal_falloff_outside_mask - sliding stops in a 2 mm slip layer

**Change:** `ProcessTransforms.restrict_deformation_field_to_normal_falloff_outside_mask`
takes two fade parameters instead of three:

| Old | New |
| --- | --- |
| `direction_offset_mm` (0) and `direction_transition_mm` (5, widened to 3 x the tangential motion) | `mm_to_normal_only_displacement` (2): absolute distance from the mask at which only the normal displacement remains |
| `falloff_length_per_displacement` (3: fade length per mm of the whole displacement, from the mask) | `distance_ratio_from_normal_only_to_zero_displacement` (1.5: fade length per mm of the normal displacement, past `mm_to_normal_only_displacement`) |

`WorkflowInferMovement.process_time_series` follows with the same two names:
`exterior_direction_offset_mm` and `exterior_direction_transition_mm` are
replaced by `mm_to_normal_only_displacement` (2), and
`exterior_falloff_length_per_displacement` by
`distance_ratio_from_normal_only_to_zero_displacement` (1.5). Where no spread
surface normal reaches a boundary voxel, the mask's own outward direction is
used instead of keeping the full vector. Exterior warps change accordingly; the
`movement_time_series_exterior` test baselines were regenerated.

**Why:** the old band carried an organ's tangential sliding many millimeters
into the surrounding tissue (at least 8 mm in Tutorial 13), and its push
reached three times as far as the organ moved. A slip interface such as the
pericardium transmits only the motion along the surface normal, so tissue
outside the organ is dragged along only within the slip layer, and the push
should stay as local as the organ's own motion; 1.5 is the shortest fade that
does not fold an outward push. A large slip across the thin layer can still
fold the warp near the boundary; the existing fold warning reports it.

**Before**

```python
transform = transform_tools.restrict_deformation_field_to_normal_falloff_outside_mask(
    field, normals, mask, direction_offset_mm=3.0, direction_transition_mm=5.0
)
workflow.process_time_series(
    ...,
    exterior_mask=mask,
    exterior_direction_offset_mm=3.0,
    exterior_direction_transition_mm=5.0,
)
```

**After**

```python
transform = transform_tools.restrict_deformation_field_to_normal_falloff_outside_mask(
    field, normals, mask, mm_to_normal_only_displacement=2.0
)
workflow.process_time_series(
    ..., exterior_mask=mask, mm_to_normal_only_displacement=2.0
)
```

**Automated conversion:** None needed. Replace the offset and transition
arguments (by keyword, or the fourth and fifth positional arguments) with one
`mm_to_normal_only_displacement`, and rename `falloff_length_per_displacement`
(and `exterior_falloff_length_per_displacement`) to
`distance_ratio_from_normal_only_to_zero_displacement`; pass 3.0 to keep the
old fade reach.
