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

## VisualizeFlowFieldsBase, VisualizeFlowFieldsNS, VisualizeFlowFieldsLB, VisualizeFlowFields1DNS - Newton viewer, Trame interface removed

**Change:** the four classes moved from `monai_physio` to `monai_physio.view`
(`import monai_physio` no longer loads them) and are rendered by Newton instead
of PyVista and Trame. They are `VisualizeBase` visualizers: a `ViewerNewton`
plays them alone or with other visualizers on a shared clock (the
`monai-physio-view` command opens exported USD files, not these result
folders). `create_app`, the `off_screen` constructor argument, the `plotter`
attribute, `rotate_camera`, `zoom_camera`, `update` as a render call and the
`trame-pyvista` dependency are gone. `screenshot` and `record_movie` keep their
signatures but render offscreen with Newton (a GPU is required) and composite
the scalar bar, time caption and, in 1D, the inflow curve with Pillow.
`set_time`, `set_field`, `set_color_mode`, `set_slice`, `set_vectors` and
`set_opacity` only change the state; it is drawn by the viewer or by
`screenshot`. Arrows are line segments without heads, the 1D centerline is
drawn as wide lines, and the default camera is the anterior view turned 30
degrees and tilted 25 (`reset_camera(azimuth, elevation)`, camera name
`"front"`), replacing the top-down default of the 3D class. New:
`set_streamlines` and `set_particles`, off by default.

**Why:** one GPU renderer for every visualizer, with playback of saved USD
motion and flow on one clock, particles and streamlines, no web server, and
no extra Trame dependency. `import monai_physio` stays light.

**Before**

```python
from monai_physio import VisualizeFlowFieldsNS

viewer = VisualizeFlowFieldsNS(results, off_screen=False)
viewer.create_app("Flow", []).start(port=8702)
viewer.rotate_camera(30, 25)
viewer.plotter.close()
```

**After**

```python
from monai_physio.view import VisualizeFlowFieldsNS
from monai_physio.view.viewer_newton import ViewerNewton

visualize = VisualizeFlowFieldsNS(results)
visualize.set_streamlines(True)
ViewerNewton([visualize]).run()  # needs `pip install monai-physio[view]`
visualize.reset_camera(30, 25)
visualize.screenshot(results / "view.png")
```

**Automated conversion:** `utils/migrate_view_flow.py PATH --apply` moves the
imports and dotted names to `monai_physio.view` and warns where code uses
`create_app`, `.plotter`, `rotate_camera`, `zoom_camera` or `off_screen`,
which need the replacements above by hand.
