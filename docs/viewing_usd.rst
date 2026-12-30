==================
Viewing USD Files
==================

Every USD-producing workflow in MONAI Physio - Tutorials 1, 5, 10, 12, 13
and 19 to 23,
and the
``monai-physio-convert-image-to-usd`` and ``monai-physio-convert-vtk-to-usd``
commands - writes an OpenUSD scene: anatomy split into per-organ prims, painted
with OmniSurface materials, and time-sampled when the input was a series. To
see the motion you need a USD viewer.

Use an **NVIDIA Omniverse Kit application**. It is built on OpenUSD, renders
with RTX in real time, and is the only viewer that shows these scenes as the
workflows intend them.

.. important::

   Installing ``monai-physio`` pulls in `usd-core
   <https://pypi.org/project/usd-core/>`_, which is the OpenUSD *libraries*
   only - enough to write and read stages, but it contains no viewer.

Quick look: monai-physio-view
=============================

For a quick look at the motion, without installing Omniverse, install the
``view`` extra (``pip install "monai-physio[view]"``) and run:

.. code-block:: bash

   monai-physio-view path/to/scene.usd

It opens a window titled *MONAI-Physio Viewer* that plays the meshes of the
file. The file is only read. The panel at the left has these sections; *Scene*
and *Time* start open, the others closed. Within a section, related controls
are grouped in boxes with a heading (for example *Color* and *Motion* for a
surface, *Flow* and *Color* for a flow field):

- *Scene*: a tree of the file with its surfaces and flow fields, and the
  controls of the one that is selected: the appearance of a surface (see
  `Coloring surfaces by a value`_) or how a flow field is drawn (see
  `Showing a flow field`_);
- *Time*: the time slider; buttons to skip to the start, step back one frame,
  play or pause, step forward one frame and skip to the end; *loop*; and
  *rate*, the playback speed as a multiple of the saved motion (0.1 to 10);
- *Cutting plane*: see below;
- *View*: *Reset Camera*, which returns to the camera of the file (one button
  per camera when it has several), and the mouse and key controls;
- *About*: the name of the viewer, its developer, and links to the source, the documentation, the
  `issues <https://github.com/Project-MONAI/monai-physio/issues/views/MDQ6VmlldzQ2MDQ2>`_
  for bugs and the discussions for feature requests.

The panel replaces the sidebar of the Newton viewer, whose sections (pause
rendering, example and rendering options) control a physics simulation and
the look of Newton's own sky and lights, not the playback of a file. It renders with the OpenGL renderer by default, which needs only the ``view``
extra and no RTX-capable GPU; ``--rtx`` uses the slower ray-traced RTX
renderer (``view-rtx`` extra). ``--camera NAME``, ``--time SECONDS``, ``--play`` and ``--no-loop``
set the starting view, ``--color-by`` and ``--flow`` what is shown (see below),
and ``--screenshot out.png`` renders one frame offscreen. The viewer runs as its own process, so it can be started from
another program, such as 3D Slicer, with ``subprocess.Popen`` and the Python
environment that has the extra installed.

The first use of the viewer takes several seconds longer, because the code it runs
on the GPU is compiled then; the result is kept on disk for later. To do that
beforehand, for example when the viewer is installed, run:

.. code-block:: bash

   monai-physio-view --prepare

It shows no window and exits with code 0 when it is done, or with code 1 and an
``Error:`` line when the viewer cannot run or is not ready after five minutes. Run
after a restart of the computer, it also brings the files that the viewer loads
into memory, so that the viewer then opens sooner.

This leaves out the RTX renderer, whose first use compiles shaders for minutes. On a
computer that will use it, also run:

.. code-block:: bash

   monai-physio-view --rtx --prepare

That needs the ``view-rtx`` extra, takes several minutes and about 0.5 GB on disk
the first time, and gives up after half an hour instead of five minutes.

Launching from another program
------------------------------

A host such as the MONAI Physio Slicer extension or a Simpleware plugin starts
the viewer as a process of its own, so the host stays responsive and a viewer
failure cannot affect it:

.. code-block:: python

   from monai_physio.view import launch

   viewer = launch(usd_path, python=viewer_python, cut="x", play=True)

:func:`monai_physio.view.launch` returns at once with the ``subprocess.Popen``
of the viewer, which keeps running when the host exits. On Windows, a viewer
started from a terminal shows its messages there, and closing that terminal may
close the viewer too. The keyword arguments are the options of the command line
except ``--screenshot``, which needs the command line itself, and ``--prepare``,
for which there is :func:`monai_physio.view.prepare`:

.. code-block:: python

   from monai_physio.view import prepare

   preparation = prepare(python=viewer_python)  # rtx=True: the RTX renderer
   ...
   ready = preparation.wait() == 0

:func:`monai_physio.view.launch_command`
returns the command line instead, for a host that starts processes its own
way (``QProcess`` in Slicer). None of these functions needs the viewer's packages in
the host's Python, but all need ``monai-physio`` itself there. A host whose
Python has no ``monai_physio`` (Simpleware's embedded Python) starts the same
command line itself, with the Python that has ``monai-physio[view]``:

.. code-block:: python

   import subprocess

   subprocess.Popen(
       [viewer_python, "-m", "monai_physio.cli.view", usd_path, "--cut", "x"]
   )

``monai-physio-view --help`` lists the options.

``python`` must be a Python with ``monai-physio[view]`` installed; the running
one is used when it is omitted. Running the viewer with the Python bundled in
3D Slicer has not been tested. The command returns exit code 1 with an
``Error:`` line on stderr for a missing file, an unreadable scene or a missing
viewer package, which the host can show; a Python without ``monai_physio``
ends with Python's own ``No module named`` message instead. Add ``rtx=True``
(``--rtx``) for the ray-traced renderer, on a machine with the ``view-rtx``
extra and an RTX-capable GPU.

**Rewriting the file.** The viewer opens a private copy of the file, so the
host can write the file again while it is shown (USD would otherwise keep a
binary file mapped, which on Windows blocks overwriting it). The viewer looks
at the file twice a second and shows it again once it has stopped changing.
The clock, the camera and the cutting plane are kept; a surface keeps its
visibility, opacity and coloring when the new file has a surface of the same
name that carries the value, and a flow field of the same name keeps how it
is drawn. Its particle step and size, arrow length and streamline length follow
the speeds and the size of the new file unless you changed them. A file with sublayers, references or payloads, such as a
run that shares a case file (:doc:`developer/usd_medical_schema`), is copied together
with the files it refers to; it is shown again when the file itself is
rewritten, not when only a file it refers to is. A file that cannot be
read leaves the shown one in the window and is tried again until it can.

**Driving a running viewer.** With ``control=True`` (``--control``) the viewer
obeys commands written to its standard input:

.. code-block:: python

   from monai_physio.view import launch, send_command

   viewer = launch(usd_path, control=True)
   send_command(viewer.stdin, "time", seconds=0.4)
   send_command(viewer.stdin, "color_by", field="displacement")
   send_command(viewer.stdin, "close")

A command is one line of JSON, ``{"command": "time", "seconds": 0.4}``, so a
host without ``monai_physio`` can write it itself. The commands are ``time``,
``play``, ``pause``, ``rate``, ``camera``, ``color_by``, ``flow``, ``cut``,
``open`` (another USD file), ``surface``, ``points``, ``times``, ``remove``
and ``close``; their values are listed at
:mod:`monai_physio.view.process_control`. A command that
is unknown or cannot be obeyed is skipped with a warning. The viewer stays
open when the host closes the pipe. The viewer sends nothing back.

**Data from memory.** The ``surface`` and ``points`` commands show geometry
the host holds in memory, with no file. The arrays follow the command line on
the same pipe as bytes (the format is described in
:mod:`monai_physio.view.process_control`); positions are metres, Z up:

.. code-block:: python

   viewer = launch(control=True)          # no file
   send_command(
       viewer.stdin,
       "surface",
       {"points": points, "triangles": triangles, "scalars": pressure},
       name="wall",
       label="pressure (Pa)",
       colormap="turbo",
   )
   send_command(
       viewer.stdin,
       "points",
       {"points": particles, "scalars": speed},
       name="blood",
       radius=0.0005,
       label="speed (m/s)",
   )

``points`` is ``(points, 3)``, or ``(frames, points, 3)`` for a surface that
moves over the frame times set by the ``times`` command. Sending a name again
replaces that surface, which is how a running simulation shows each step.
``scalars`` is a value per point, ``(points,)`` or ``(frames, points)``, that
colors a surface or a point cloud; ``label`` names it on the color bar and is
the item's name when omitted, and ``range`` gives the values at the ends of
the colormap, the lowest and highest sent value when omitted. A simulation
that sends every step should send ``range``, so that the colors keep their
meaning from step to step.

The *Scene* section lists these surfaces and point clouds under a *Sent data*
row, each with a checkbox that shows or hides it. The selected one offers the
opacity of a surface and, with scalars, the colormap and the values at its
ends; its color bar is shown, and Ctrl+click on it plots the value at the
clicked point over the frames (see *Value over time* below). What is chosen
there is kept when the name is sent again. The surfaces are cut by the
cutting plane; the point clouds are not.
The curve is shown with the item that was clicked.
With ``--screenshot``
the viewer waits for the host to close the pipe, renders what was sent
offscreen and exits. In one Python process,
:class:`monai_physio.view.VisualizeArrays` is the layer these commands fill.

**Streaming.** ``monai-physio-view`` has no remote streaming. Its RTX renderer
is a rendering library without the WebRTC streaming of Omniverse Kit. To view
a scene from another machine, open the USD file in an Omniverse Kit
application that streams.

Mouse controls follow the VTK trackball-camera style of 3D Slicer's 3D view,
in both renderers: left drag rotates about the center of the scene, middle drag
(or Shift and left drag) pans, right drag and the wheel zoom. Camera roll is
not offered.

A cutting plane, like the section tool of an Omniverse Kit application, hides
everything on one side of an adjustable plane. Tick *enabled* in the *Cutting
plane* section (or start with ``--cut x``, ``--cut y`` or ``--cut z``). Its
controls are offered whether or not it is enabled:
use the X, Y and Z buttons to face the plane along an axis, the *offset*,
*azimuth* and *elevation* sliders to move and turn it, *flip* to keep the
other side, and *opacity* for the rectangle that marks the plane (0 hides
it, 1 is opaque; it starts at 0.5). The rectangle is as large as the box
around the scene, plus a tenth. Triangles the plane
crosses are cut exactly on the GPU and the cut is open (not capped); points
and lines are not cut. The plane works the same with ``--rtx``.

With the RTX renderer the light starts at the camera. Press the spacebar to
move the light to the camera again: it then shines along the
camera's view direction and stays fixed while the camera moves, until the
spacebar is pressed again, which places it at the camera's new position.
An opaque surface in its USD color that has an OmniSurface material, as the
workflows write for anatomy, is drawn as tissue: some of the light scatters under
it, and it has soft highlights. Every other surface is drawn matte, so that a
highlight does not change the colors of values.

By default it draws each mesh in one flat color: the prim's ``displayColor``
if it has one, otherwise the base color of its bound material (the tissue color
the workflows author on the OmniSurface, else the UsdPreviewSurface
``diffuseColor``), otherwise grey. The RTX renderer also shows the subsurface
scattering and the highlights of the OmniSurface material, at the brightness of
the flat color; an Omniverse Kit application, below, shows the material as it is
written. Tetrahedral meshes (``UsdGeomTetMesh``) are shown by their surface.
A mesh the file marks ``doubleSided`` is drawn from both sides; any other
mesh shows only the side its triangles face, which follows the ``orientation``
of the mesh and a mirroring transform.

Coloring surfaces by a value
----------------------------

The box at the top of the *Scene* section lists the file and, under it, its
surfaces (their prim paths without the part they share) and its flow fields.
The checkbox of a row shows or hides that surface, or every surface for the
row of the file. Click a row to select it; one row is selected at a time.
The controls below the tree then apply to that
surface, or to every surface when the file is selected. *opacity* sets how
transparent the selection is drawn (0 hides it).

*color by* colors the selection by a value stored in the file instead of its
USD color. Each surface keeps its own value, colormap and range, so two
surfaces can show different values; surfaces colored by the same value share
its range (unless a range is set by hand), so a color means the same on all
of them. The scalar bar is that of the selected surface, or of the first
colored one. *color by* lists every numeric per-point and
per-face primvar of the meshes, by its name without the prefix ``physio:`` that the
exporters add, for example the
``DeformationMagnitude`` that Tutorial 13 writes or the ``stress_VonMises`` the
converter derives from a stress tensor. A vector primvar is offered as its
magnitude and, with three components, as ``name x``, ``name y`` and ``name z``.
Per-face values are drawn per face, not blended across shared points. Surfaces
that do not carry the chosen value keep their USD color.

The viewer also derives values from the points of each surface, so a file
needs to carry nothing but the moving surface:

- ``displacement`` (mm): distance of each point from where it was in the
  *reference frame* (the first frame unless changed in the panel);
- ``speed`` (mm/s): central difference of the neighboring frames;
- ``area strain``: relative change of surface area since the reference frame,
  ``sqrt(det C) - 1``, where ``C`` is the in-plane right Cauchy-Green tensor of
  each triangle;
- ``max principal strain`` and ``min principal strain``: the eigenvalues of the
  Green-Lagrange strain ``E = (C - I) / 2`` of the surface, that is its largest
  and smallest stretch;
- ``mean curvature`` (1/mm): from the cotangent Laplacian with mixed Voronoi
  point areas, positive where the surface bulges outward.

Strain and curvature are computed on the GPU and averaged from the triangles to
the points by area. They are surface (membrane) strains relative to the
reference frame: they do not describe strain through the thickness of a wall,
and stress cannot be derived from geometry, so stress is offered only when the
file carries it. Displacement, speed and strain need a surface whose points are
time-sampled with unchanging triangles; a static surface offers curvature only.
A surface whose faces change over time is drawn with the faces of each frame
and colored by the values the file stores, but it offers no derived value, no
motion drawing and no value over time, because its points are not the same
from frame to frame. The same holds for a surface that has no points in some
frames: it is not drawn there. A file may start with such frames; the camera is
then placed for the first frame that has points.

The frames of the clock are the time samples of the points and of the stored
values, so a value that changes on a surface that does not move is played too.
While looping, the last frame is shown as long as the frame before it.

*colormap* picks a matplotlib colormap; ``default`` is ``viridis``, or
``coolwarm`` when the range spans zero. *range* sets what the ends of the
colormap mean:

- ``all frames`` (the default): the smallest and largest value over every
  frame, so a color means the same value throughout playback;
- ``current frame``: the values of the frame shown, which changes while playing;
- ``percentile``: the lower to the upper percentile over every frame, which
  keeps a few extreme values from flattening the rest;
- ``manual``: the two values you enter.

Choosing a value resets the range to ``all frames``, except for the derived
strains and curvature, which start with ``percentile`` (99): a few badly shaped
triangles otherwise give extreme values that flatten the colors of the rest.

A value outside the range takes the color at the nearer end of the colormap.
That is done at the mesh points, before the colors are spread over a triangle:
inside a triangle with a corner outside the range, the colors run from the
end color at that corner, not from the corner's value, so they differ from
the values there. Triangles with all corners inside the range are exact.

Except with ``manual``, a range that spans zero is made symmetric about zero,
so the middle color of a diverging colormap marks zero. A scalar bar at the
right of the view shows the name and the range. Values stored in the file are
shown in the units the file stores; the viewer does not convert them. The
derived values are in the units listed above.

For a file with moving surfaces the panel also shows the motion itself:

- *reference frame*: the frame that displacement, strain, the ghost and the
  arrows are measured from;
- *reference ghost*: each moving surface drawn again, translucent, where it
  was in the reference frame;
- *displacement arrows*: arrows from the reference position to the current
  one, at up to *arrows* points per surface spread through its point list;
- *amplification*: draws the displacement from the reference frame multiplied
  by this factor, to make small motion visible (1 is the true motion, 0 holds
  the reference frame). Only the drawing changes: the values and their ranges
  are always computed from the true points.

**Value over time.** With a value chosen, hold Ctrl and click a colored
surface. The viewer marks the point of the surface nearest the click (for a
value stored per face, the clicked face), selects the surface in the *Scene*
tree and plots the value there over all frames among its controls, with the
shown frame marked and its value printed. A surface in its USD color has no
value to plot: choose one in *color by*. A part
removed by the cutting plane cannot be clicked, nor a hidden or fully
transparent surface; of several surfaces under the click, the nearest is
taken. The curve follows the chosen
value and reference frame; *clear probe* removes it. A surface or a point
cloud sent from memory with scalars is probed the same way; for a point
cloud the clicked point is marked.

The same choice can be made when starting the viewer, also for a screenshot::

    monai-physio-view beating_heart.usd --color-by DeformationMagnitude
    monai-physio-view beating_heart.usd --color-by DeformationMagnitude \
        --colormap turbo --range 0 20 --screenshot heart.png

An unknown ``--color-by`` name prints the names the file offers.

Showing a flow field
--------------------

A tetrahedral mesh or a regular grid that carries a per-point vector whose name
starts with ``velocity`` gets a row in the tree of the *Scene* section, named after
it and marked *(flow)*. Select that row for the controls below; its
checkbox shows the flow as particles, or hides it. A displacement is shown in the same
way; see `Showing a motion field`_.
Tutorials 20 to 23 write such a file, ``aorta_flow.usd``, with
:meth:`~monai_physio.aorta.AortaVisualizeFlow.save_flow_usd`: the lumen of
the aorta with the blood velocity (``velocity_m_s``, metres per second, in the
axes of the file) and pressure (``pressure_pa``) at its points for every saved
frame, and the lumen surface as a mesh of its own. The *Scene* section can color
that surface by the pressure and, when the wall moves, by the wall displacement
(``displacement_m``). The lattice-Boltzmann files (Tutorials 22 and 23) hold the
lattice voxels that are fluid in every frame, six tetrahedra each, and their
surface has the pressure of the nearest lattice node.

Tutorial 19 writes its one-dimensional result with
:meth:`~monai_physio.aorta.AortaVisualizeFlowNS.save_flow_usd_1d`: a curve
along the centerline of the aorta, as thick as the lumen, with the section-mean
velocity (``mean_velocity_m_s``), pressure and flow (``flow_m3_s``), inside the
lumen surface. The viewer draws such linear ``BasisCurves`` as tubes, which
the *Scene* section colors like any surface. A section mean has no direction
to trace, so this file has no flow row.

*show* chooses how the velocity of the shown frame is drawn; a file with a
flow field opens with *particles* (``--flow none`` opens it without a flow):

- *streamlines*: curves tangent to the velocity, traced from *lines* seed
  points over *length* in steps of half a grid spacing;
- *arrows*: an arrow at each of *arrows* seed points, along the velocity and
  as long as the speed times *length (mm per m/s)*;
- *particles*: *particles* points that the velocity carries *step* of time
  per drawn frame, with a fading *trail* of their last positions (0 for none)
  and a *size*. A particle that leaves the lumen, and now and then any
  particle, starts again at a seed point.

*seeds* places the seed points over the *whole lumen* (the default) or on its
cross-section with the *cutting plane*, so moving the plane moves the seeds. The plane need
not be enabled for that: its rectangle is shown while a flow field is seeded on
it. The seeds come from the lumen of the first frame that is shown, so that they
do not jump when the wall moves; a plane that misses the lumen of that frame
shows no flow in the other frames either, also where the lumen has moved onto
it. A field on a grid gets new seeds when its region changes by about half or more.
A plane that does not cross the lumen gives no seeds, and no flow is
drawn. Everything is colored by speed through *colormap* over the range from
zero to *max speed*, shown on a second scalar bar; the default maximum is the
99th percentile of the speeds at the mesh points over all frames.

*Cut face* fills the cross-section of a tetrahedral mesh with the cutting plane and
colors it by a field of the mesh that is chosen in *colored by*, such as the speed or
the pressure. A field on a regular grid has no cut face. It takes the place of the rectangle of the plane, and it can be combined
with any of the drawings above, for example with arrows seeded on the plane. From
Python, :meth:`RecordUSD.show_cut <monai_physio.view.RecordUSD.show_cut>` shows it in
a picture or a movie.

What to know when reading these pictures:

- The velocity is sampled on the GPU onto a regular grid with 192 points
  along the longest side of the mesh (about 1.4 mm for the Tutorial 21
  aorta), from the linear interpolant of the point values in each tetrahedron, or
  the trilinear one of a velocity that is on a grid already, without the points of
  that grid whose velocity is zero.
  Detail finer than the grid is not shown, and the quadratic part of the
  solver's velocity (its mid-edge values) is not in the file.
- Streamlines, particles and trails follow the velocity of the frame that is
  shown, also while the time is paused. They are not pathlines of the
  time-varying flow: a particle does not experience the change of the flow
  over the heartbeat.
- While a flow is shown, the surfaces of the file are drawn with an opacity
  of 0.3 so the flow inside is visible (*opacity* in *Scene* changes that).
  They get their own opacity back when the flow is turned off, or when the
  file is replaced by one without a flow.

The ray-traced renderer takes a few tenths of a second to apply new colors
to a surface, so it keeps each coloring of a surface that it has drawn (up to
64 per surface, fewer for surfaces of more than 125 000 points) and shows
the kept one when the same frame is drawn again. A surface colored by a value
that changes over time therefore plays slowly the first time through the
cycle and at full speed afterwards (measured on five lung lobes of about 40 000
points each over 10 frames: 1.4 frames per second in the first cycle, 21
after, the same as in their USD color). Changing the value, the range, the
colormap, the opacity or the cutting plane starts a new first cycle.

The ray-traced renderer also draws a flow differently in two ways, because it takes seconds to
recolor line segments but milliseconds to draw colored points (measured with
2000 segments: 5 to 8 s per frame against about 30 ms in one color, and
100 000 colored points in 26 to 57 ms). With it, streamlines and trails are
drawn as a sphere at each step instead of a line, and arrows are drawn in one
color with a sphere in the color of the speed at their start. The OpenGL
renderer draws colored lines, at about 4 ms per frame for the Tutorial 21 aorta.

Start with a flow shown, also for a screenshot::

    monai-physio-view aorta_flow.usd --flow streamlines
    monai-physio-view aorta_flow.usd --color-by pressure_pa
    monai-physio-view aorta_flow.usd --flow arrows --cut y --rtx

From Python, a flow is one more layer of the viewer::

    from monai_physio.view import VisualizeFlowUSD
    from monai_physio.view.viewer_newton import ViewerNewton
    from monai_physio.view.visualize_usd import VisualizeUSD

    flow = VisualizeFlowUSD("aorta_flow.usd")
    flow.set_mode("streamlines")
    ViewerNewton([VisualizeUSD("aorta_flow.usd"), flow], renderer="gl").run()

Showing a motion field
----------------------

A displacement [m] at the points of a tetrahedral mesh or a regular grid, named
``displacement_m``, gets a row marked *(motion)*, with the controls of a flow and these
differences. A mesh or grid that has a velocity too is shown as a flow only.

- It is drawn as *arrows* at first, each from a point at rest to where the displacement
  takes it. *length (x)* makes them longer than the motion is. The seeds are where the
  arrows start, or where they end on a mesh whose points move by the displacement.
  Points that do not change over time are taken as those at rest.
- It can be drawn as *streamlines*, but not as *particles*, which need a velocity.
- It is colored by its length in millimetres, over the range from zero to *max
  displacement (mm)*, with a scalar bar of its own.

``--flow`` and the ``flow`` command apply to every flow and motion field that can be
shown in that way.

:class:`~monai_physio.ConvertFieldsToUSD` adds such a field to a file, for example the
displacement fields [mm] of an image registration, one per phase::

    from monai_physio import ConvertFieldsToUSD

    motion = ConvertFieldsToUSD("motion", ["phase0.mha", "phase1.mha"], [0.0, 0.5])
    motion.add_to_usd("beating_heart.usd")

The vector at a point must lead to where that point of the body is in the phase. With
the reference image as the fixed image and the phase as the moving one, this is the
``fixed_to_moving_transform`` of a registration, sampled on the grid of the reference
with :meth:`ProcessTransforms.convert_transform_to_displacement_field
<monai_physio.ProcessTransforms.convert_transform_to_displacement_field>`; see
:doc:`developer/transform_conventions`.

A zero vector at a grid point means that the point is outside the field: nothing is
drawn there. Any other vector is inside, however short it is. Outside the organ, a
registration leaves small vectors that take most of the seeds, so set the field to zero
there with a mask of the organ.

``monai-physio-convert-vtk-to-usd`` writes the velocity and displacement arrays of VTK
images and tetrahedral meshes as such fields (:doc:`cli_scripts/vtk_to_usd`).

Showing a medical image
-----------------------

The viewer draws axial, coronal and sagittal slices of the 3D and 4D medical
images of a file at their place among the surfaces and flows.
:class:`~monai_physio.ConvertImageToUSD` adds an image to a file, whole and
lossless, and says which slices and intensity window are shown first::

    from monai_physio import ConvertImageToUSD

    image = ConvertImageToUSD("chest_ct", ["chest_ct.mha"])
    image.set_display(
        planes=("coronal",),
        positions_mm={"coronal": 12.0},          # LPS
        window=(40.0, 400.0),                    # center and width
    )
    image.add_to_usd("aorta_flow.usd")

Tutorials 19 to 23 add the chest CT to their flow, and Tutorial 1 the phases of
the heart CT to the model it makes from them. A 3D image is shown at all times. A
4D image shows the phase at or before the time of the clock, so it plays in step
with the motion and the flow; before its first phase it shows the last one when the
file gives the position of each phase in the cycle.

An image can also be shown without a file, with
:class:`~monai_physio.view.VisualizeImage`::

    import itk
    from monai_physio.view import VisualizeImage
    from monai_physio.view.viewer_newton import ViewerNewton
    from monai_physio.view.visualize_usd import VisualizeUSD

    image = VisualizeImage.from_itk([itk.imread("chest_ct.mha")], name="chest CT")
    image.set_position("coronal", 12.0)          # mm, LPS
    image.set_window(40.0, 400.0)                # center and width
    ViewerNewton([VisualizeUSD("aorta_flow.usd"), image], renderer="gl").run()

A 4D image takes one ITK image and one time [s] per phase.

The *Scene* section lists every image, marked *(image)*, with a checkbox that
shows or hides it. The selected image offers:

- *Slices*: a checkbox for the *axial*, *coronal* and *sagittal* slice, and the
  position of each shown one in millimetres (LPS);
- *Window*: the *center* and *width* of the intensity window, in the values of
  the image, and *reset window*, which returns to the first window: that of the
  file, or the 0.5th to 99.5th percentile of the first phase when it gives none.

What to know when reading the slices:

- They follow the axes of the patient. An image stored along those axes is shown
  voxel by voxel; an obliquely acquired one is resampled with linear
  interpolation, or from the nearest voxel when it is a labelmap.
- They are opaque and not lit. The OpenGL renderer shows the exact gray of the
  window. The ray-traced renderer tone-maps everything it draws; the viewer
  corrects for that to within 6 of 255 gray levels, and takes a few tenths of a
  second for a slice it has not shown before.
- The cutting plane does not cut them.
- The viewer copies a file when it opens it, so it needs free disk space of the
  size of the file (about 2 GB for the 21 heart CT phases and model of
  Tutorial 1).

With ovrtx 0.7, a ray-traced viewer created after an OpenGL viewer in the
same Python process never returns; create it in a process that has not opened
an OpenGL viewer.

Omniverse Kit applications
==========================

The recommended application is **USD Composer**, built from the
`usd_composer template
<https://github.com/NVIDIA-Omniverse/kit-app-template/tree/main/templates/apps/usd_composer>`_
in NVIDIA's `kit-app-template
<https://github.com/NVIDIA-Omniverse/kit-app-template>`_ repository. Clone the
repository and follow its README: ``template new`` to create an app from the
``usd_composer`` template, ``build`` to build it, and ``launch`` to run it -
driven through ``./repo.sh`` on Linux and macOS, or ``.\repo.bat`` on Windows:

.. code-block:: bat

   .\repo.bat template new
   .\repo.bat build
   .\repo.bat launch

The same repository holds a ``usd_viewer`` template if you want a
review-and-playback app or a starting point for embedding a viewer in your own
tool.

Omniverse needs an RTX-capable NVIDIA GPU and a current driver.

Opening a MONAI Physio scene:

1. Launch your **USD Composer** app.
2. ``File > Open`` and select the generated ``.usd`` file - for the tutorials,
   under ``tutorials/output/<tutorial_name>/``.
3. Switch the viewport to the **camera defined in the USD scene**
   (``/World/Camera``) - see below.
4. Press **Play** on the timeline to run the animation. The frame rate is the
   ``frames_per_second`` the workflow was given, so a value of ``1.0`` plays one
   phase per second; raise it for smoother playback.
5. Anatomy materials are already bound, so the organs arrive colored. Select a
   prim in the stage tree to adjust its material, or to hide organs that
   occlude the structure you care about.

Use RTX rendering
-----------------

The workflows assign each tissue an OmniSurface material carrying its visual
properties - color, roughness, transmission and subsurface scattering for
translucent tissue. Those properties are only evaluated by the **RTX**
renderers (``RTX - Real-Time`` or ``RTX - Interactive``). In a preview or
Storm-style render mode the organs fall back to flat approximate shading, so
tissues that should read as translucent or wet look uniformly opaque. Set the
viewport renderer to RTX before judging how a scene looks.

Use the camera in the scene
---------------------------

Each scene ships a ``/World/Camera`` prim framing the anatomy, with clipping
planes and focus distance fitted to the anatomy's scale - the near plane is set
from the geometry's bounding-box diagonal, so you can zoom in close without the
surfaces vanishing. The default Omniverse perspective camera is set up for
room- and building-sized content, so on an organ-sized scene it clips the
anatomy away and navigates awkwardly. In the viewport camera menu, select the
scene's ``Camera`` rather than ``Perspective``. If a scene opens but appears
empty, this is almost always why. See :doc:`developer/usd_generation` for the
coordinate and unit details.

Before USD: viewing the meshes directly
=======================================

The intermediate ``.vtp`` and ``.vtu`` files that Tutorials 4, 6, 7, 8, 9, 10,
11 and 12 write need no USD tooling at all - PyVista, already a dependency,
opens them:

.. code-block:: python

   import pyvista as pv

   pv.read("tutorials/output/tutorial_04_convert_to_vtk_slicer_heart_4d_ct/patient_surfaces.vtp").plot()

This is usually the faster way to check a segmentation or a fitted shape model
before spending time on the USD export.

See Also
========

* :doc:`tutorials` - the workflows that produce these scenes
* :doc:`cli_scripts/vtk_to_usd` - converting existing meshes to USD
* :doc:`developer/usd_generation` - coordinate frames, materials, time samples
* :doc:`troubleshooting` - when a scene does not play or looks wrong
