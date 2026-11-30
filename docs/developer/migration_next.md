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
