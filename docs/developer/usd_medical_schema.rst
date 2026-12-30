=====================================
USDMedical: Medical USD Data Contract
=====================================

**USDMedical** is a proposed OpenUSD schema for medical images, anatomy and
simulations. One OpenUSD file should hold a simulation run: the anatomy, its materials, the
conditions and settings that the run started from, the simulated fields, the
source images, what each of them means, and how they are first shown. A viewer only reads the file. This page defines the prims and
attributes for that, so that every MONAI Physio exporter writes the same thing
and any program with an OpenUSD library can read it.

.. note::

   USDMedical is a proposal under community review and can change. It is not an
   official part of OpenUSD. Comments are welcome in `issue #223
   <https://github.com/Project-MONAI/monai-physio/issues/223>`_.

:mod:`monai_physio.usd_schema` holds the names and types of all attributes and
the functions that write and read them. The flow exporters
(:meth:`~monai_physio.aorta.AortaVisualizeFlow.save_flow_usd`,
:meth:`~monai_physio.aorta.AortaVisualizeFlowNS.save_flow_usd_1d`),
:class:`~monai_physio.aorta.AortaProcessFlowUSD`, the anatomy workflows,
:class:`~monai_physio.ConvertImageToUSD` and
:class:`~monai_physio.ConvertFieldsToUSD` write them, and ``monai-physio-view``
reads them (:doc:`../viewing_usd`).

Principles
==========

* Use **standard USD prims** wherever one exists: ``Mesh``, ``TetMesh``,
  ``BasisCurves``, ``GeomSubset``, ``Points``, ``Camera``, references, semantic
  labels, primvars and time samples. Any USD
  viewer then shows the geometry.
* Put what USD has no place for in attributes of the namespace ``physio:``,
  grouped into **applied API schemas** (``PhysioImageAPI``,
  ``PhysioMaterialAPI``, ...).
* Name the **physics, not the application**: a condition is a ``flow`` or a
  ``spring``, not something of the aorta, so that other organs and other kinds of
  simulation can use the same attributes.
* USDMedical names the schema as a whole; ``physio:`` and ``Physio`` are the prefixes
  of its attributes and API schemas, as OpenUSD's UsdPhysics uses ``physics:`` and
  ``Physics``.
* The schemas are **codeless**: a file is complete and readable without
  registering anything with OpenUSD.
* Store image voxels **in the USD file**, whole and losslessly.
* Hold in a run file **everything that is needed to run the simulation again**.
  A case file that it refers to counts as part of it.
* Use **one clock in seconds** for everything, and record how simulated time
  relates to the cardiac or respiratory phase of the images.

Conventions
===========

**Space.** Metres, right-handed, Y up (see :doc:`core`).

**Vectors and tensors** are given in the axes of the prim that carries them, except
on a `grid <Grids_>`_, where they are along the axes that the grid is placed in.
The exporter rotates them from LPS together with the points. A tensor is stored
as its components in row order ``xx xy xz yx yy yz zx zy zz``.

**Time.** ``timeCode / timeCodesPerSecond`` is seconds on one clock shared by
the whole file. Every attribute has its own time samples, so an image with 10
phases and a flow with 33 frames can share a file. A value without time samples
holds at all times.

**Names.** The name of a physical quantity ends in its SI-based unit, and is the
same in Python, in a primvar and in a ``physio:`` attribute: ``velocity_m_s``,
``pressure_pa``, ``density_kg_m3``. This departs from the lowerCamelCase that
USD uses, in exchange for one name everywhere.

**Shape at rest.** The points of something that moves are time samples. Their
default value, which a reader gets without a time code, is the shape that the
simulation started from.

**Validity.** A value that is absent is unknown. Exporters never write a
placeholder.

Layout of a file
================

.. code-block:: text

   /World                 PhysioSceneAPI, PhysioViewAPI
     /Camera              first view
     /<part>              PhysioAnatomyAPI, PhysioMaterialAPI, semantic labels
       /Surface           Mesh with regions
         /<region>        GeomSubset: wall, inlet, outlets
       /Centerline        BasisCurves with arc length and lumen area
     /<run>               PhysioSimulationAPI
       /Conditions/<name> PhysioConditionAPI: inflow, outlets, wall and its supports
       /Mesh              TetMesh with velocity and pressure; PhysioFieldAPI,
                          PhysioFlowDisplayAPI
       /Lumen             Mesh with pressure, displacement and regions;
                          PhysioFieldAPI
       /Wall              TetMesh of a moving wall at rest
         /clamp, /tether  GeomSubset: points that are fixed, faces that springs hold
       /Centerline        BasisCurves of a 1D result
     /Images/<name>       PhysioImageAPI, PhysioDicomAPI, PhysioImageDisplayAPI
     /Fields/<name>       Xform with PhysioGridAPI, or TetMesh: a velocity or a
                          displacement on its own; PhysioFieldAPI, PhysioFlowDisplayAPI

The aorta workflows use ``/World/aorta`` for the part and ``/World/aorta_flow`` for
the run. The ``purpose`` of the surface and the centerline of the part is ``guide``
in a file with results, so that only the surface with the results is drawn.
Readers find things by attribute and prim type, not by path.

Geometry and fields
===================

.. list-table::
   :header-rows: 1
   :widths: 24 26 50

   * - Data
     - Prim
     - Notes
   * - Surface
     - ``Mesh``
     - Moving points are time samples of ``points``.
   * - Tetrahedral volume
     - ``TetMesh``
     - Navier-Stokes meshes. Its ``purpose`` is ``guide`` when a surface shows
       its boundary, so that other viewers draw that surface only.
   * - Moving wall
     - ``TetMesh``
     - The mesh at rest, with ``purpose`` ``guide``. Its points on the lumen are
       equal, bit by bit, to those of the lumen at rest: a solver matches them.
       ``surfaceFaceVertexIndices`` is its whole surface.
   * - Lattice volume
     - ``TetMesh``
     - Each cell whose eight corners are fluid in every frame becomes six
       tetrahedra. Node values are stored unchanged.
   * - Regular grid
     - ``Xform`` with ``PhysioGridAPI``
     - Motion from image registration, a sampled flow. See `Grids`_.
   * - 1D network
     - ``BasisCurves``, linear
     - One curve per vessel; ``widths`` is the lumen diameter, which gives any
       viewer a tube.
   * - 3D or 4D image
     - ``Xform`` with ``PhysioImageAPI``
     - See `Images`_.

**Fields** are primvars named ``primvars:physio:<field>``, for example
``primvars:physio:velocity_m_s``: scalars ``float[]``, vectors ``float3[]``.
Tensors are three ``float3[]`` primvars ending in ``_c0``, ``_c1`` and ``_c2``.
Every exporter uses this prefix, also for the arrays of a converted VTK file, whose
names it keeps. A per-face field that shares its name with a per-point one on the
same prim ends in ``_face``. Any other field whose name is taken, such as the part
of a tensor, ends in ``_2``. A field has one name in all frames.
``PhysioFieldAPI`` is applied once per field and describes it:

.. list-table::
   :header-rows: 1
   :widths: 42 14 44

   * - Attribute
     - Type
     - Meaning
   * - ``physio:field:<name>:quantity``
     - token
     - For example ``velocity``, ``pressure``, ``wall_shear_stress``
   * - ``physio:field:<name>:unit``
     - string
     - UCUM code: ``m/s``, ``Pa``, ``mm[Hg]``
   * - ``physio:field:<name>:rank``
     - token
     - ``scalar``, ``vector`` or ``tensor``
   * - ``physio:field:<name>:colormap``
     - string
     - First colormap
   * - ``physio:field:<name>:display_range``
     - double2
     - First values at the ends of the colormap

Grids
=====

A velocity or displacement on a regular grid is one ``Xform`` prim. Its transform maps
the index ``(i, j, k)`` of a grid point to the scene, as that of an image does, and
can have time samples. ``physio:grid:dimensions`` (int3) is the number of points along
i, j and k, two or more each. The fields have one value per point, i fastest.

* The vectors are along the axes of the **parent** of the prim. The transform of the
  grid turns and scales indices, which has no meaning for a vector.
* The rotation and scale of that parent, and of what it is in, apply to the vectors as
  to the points. Values are in SI units, whatever ``metersPerUnit`` is. The viewer
  expects files in metres; in a stage with other units that refers to such a file and
  scales it, displacements and speeds are not shown at their true size.
* A point whose vector is zero is **outside the field** at that time. Nothing is drawn
  there. No value may be infinite or NaN; the viewer leaves out a field that has one.
* A displacement goes from the grid point to where that point of the body is at the
  time of the sample. The grid itself does not move with it.

:class:`~monai_physio.ConvertFieldsToUSD` writes a field on a grid or on tetrahedra.
On tetrahedra that move by the displacement, the points without a time code are the
shape at rest: the points minus the displacement.

The values are in the USD file, not in an OpenVDB file beside it. An OpenUSD volume
only refers to such files, one per frame, so the scene would no longer be one file.

Images
======

An image is one ``Xform`` prim. Its transform maps voxel index ``(i, j, k)`` to
the scene, with the center of the first voxel at ``(0, 0, 0)``. It carries
spacing, origin, direction, the millimetre scale and the turn to Y up, in double
precision.

.. list-table:: ``PhysioImageAPI``
   :header-rows: 1
   :widths: 40 14 46

   * - Attribute (``physio:image:`` ...)
     - Type
     - Meaning
   * - ``dimensions``
     - int3
     - Voxels along i, j, k
   * - ``voxels``
     - int[]
     - Values, i fastest. One default value for a 3D image, one time sample per
       phase for a 4D image. Whole numbers of more than 32 bits, or 32 without a sign,
       are not supported
   * - ``voxels_float``
     - float[]
     - Used instead of ``voxels`` for a non-integer image
   * - ``voxels_double``
     - double[]
     - Used instead of ``voxels`` for a 64-bit non-integer image
   * - ``voxel_type``
     - token
     - Type before storage, for example ``int16``
   * - ``quantity``, ``unit``
     - token, string
     - For example ``attenuation`` and ``[hnsf'U]`` (Hounsfield units)
   * - ``role``
     - token
     - ``intensity`` or ``labelmap``
   * - ``phase_percent``
     - double
     - Position in the cycle, one time sample per phase
   * - ``source_time_s``
     - double
     - Time in the original acquisition, one time sample per phase

Values are stored **after** the DICOM rescale, so a reader never applies a slope
or intercept.

**3D and 4D.** A 3D image is present at all times. A 4D image shows the phase at
or before the clock time, as every other layer of the viewer does, so it stays in
step with motion and flow. When ``phase_percent`` says that the phases are positions
in a cycle, the last phase shows before the first time sample.

**Details from DICOM.** ``PhysioDicomAPI`` holds an allowlist, named after the
DICOM keywords:

* any modality: ``modality``, ``series_description``, ``body_part_examined``, ``patient_position``,
  ``manufacturer``, ``manufacturer_model_name``, ``slice_thickness_mm``,
  ``spacing_between_slices_mm``;
* CT: ``kvp_kv``, ``xray_tube_current_ma``, ``exposure_time_ms``,
  ``convolution_kernel``, ``gantry_detector_tilt_deg``,
  ``reconstruction_diameter_mm``;
* MR: ``magnetic_field_strength_t``, ``repetition_time_ms``, ``echo_time_ms``,
  ``flip_angle_deg``;
* gating: ``trigger_time_ms``, ``nominal_percentage_of_cardiac_phase``, with one
  time sample per phase of a 4D image;
* display: ``window_center``, ``window_width``.

Only listed tags are ever copied; patient names, identifiers, dates and UIDs are
not on the list. This does **not** make a file anonymous: the series description
is free text that a site may have put anything in, and voxels can show a face.

**Compression.** A binary USD file (``.usd``, ``.usdc``) compresses every array
of whole numbers by itself, losslessly, so voxels need no compression step and
any USD library reads them. A text file (``.usda``) is not compressed, and
neither are the voxels of a non-integer image. Measured with ``usd-core`` on the tutorial data, lossless:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Image
     - Raw int16
     - In USD
     - Voxels
   * - Chest CT, 3D
     - 89 MB
     - 39 MB
     - 512 x 512 x 170
   * - Heart CT, 21 phases
     - 1833 MB
     - 1066 MB
     - 512 x 391 x 218

An image is stored whole, not cropped to the anatomy that is shown. USD reads one
phase at a time, so memory use stays at about one phase. The viewer copies a file
each time it opens or reloads it.

First view
==========

These attributes say how a file is first shown. The user can change everything
in the viewer, which never writes to the file. Command-line options and
commands from a host program take precedence over the file, and the file takes
precedence over the viewer's own defaults.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Schema
     - Attributes
   * - ``PhysioViewAPI`` on ``/World``
     - ``physio:view:`` ``camera`` (relationship), ``start_time_s``, ``rate``,
       ``loop``, ``play``, ``cut_enabled``, ``cut_origin_mm``, ``cut_normal``,
       ``cut_opacity``
   * - ``PhysioSurfaceDisplayAPI`` on a mesh or curve
     - ``physio:surface_display:color_by``. Opacity and visibility use the
       standard ``primvars:displayOpacity`` and ``visibility``
   * - ``PhysioFlowDisplayAPI`` on a ``TetMesh`` or a grid
     - ``physio:flow_display:`` ``mode`` (``none``, ``streamlines``, ``arrows``, or
       ``particles`` for a velocity), ``seeding``, ``cut_face`` (the field that colors the
       cross-section of a ``TetMesh`` with the cutting plane), ``max_speed_m_s``, ``streamline_count``,
       ``streamline_length_mm``, ``arrow_count``, ``arrow_scale_s``,
       ``particle_count``, ``particle_step_s``, ``particle_radius_mm``,
       ``trail_length``
   * - ``PhysioImageDisplayAPI`` on an image
     - ``physio:image_display:`` ``planes`` (any of ``axial``, ``coronal``,
       ``sagittal``), ``axial_mm``, ``coronal_mm``, ``sagittal_mm``,
       ``window_center``, ``window_width``

For a displacement, ``max_speed_m_s`` is the length [m] at the upper end of the
colormap, and ``arrow_scale_s`` the length of an arrow per length of the displacement.

``cut_normal`` points to the side that is cut away. Slice positions, and the
cutting plane, are LPS coordinates in millimetres
along the patient's axes, as in ITK and DICOM; 3D Slicer shows the first two with
the opposite sign. A slice of an obliquely acquired image is resampled with
linear interpolation, and that of a labelmap from the nearest voxel. Slices are opaque.

The window follows DICOM's ``LINEAR_EXACT`` function: black at ``window_center -
window_width / 2`` and below, white at ``window_center + window_width / 2`` and
above, linear between.

The viewer panel lists every image of the scene with a checkbox, and for the
selected one offers a checkbox and a slider per plane, window center and width,
and a button that returns to the first window.

Parts, regions and materials
============================

**Part.** An organ prim says what it is with the labels of OpenUSD's
``SemanticsLabelsAPI``, one instance per vocabulary:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Attribute
     - Meaning
   * - ``semantics:labels:class``
     - Name of the organ in the taxonomy of the segmenter, for example
       ``kidney_left``
   * - ``semantics:labels:snomed_ct``
     - SNOMED CT concept, for example ``64033007`` (kidney), followed by the
       concept of the side, ``7771000`` (left), when the organ has one
   * - ``physio:anatomy:label_id``
     - int. Value of the organ in the labelmaps of the segmenter
   * - ``physio:anatomy:source_image``
     - Relationship to the image that the shape is from

:func:`monai_physio.anatomy_codes.snomed_ct_codes` gives the codes. They are only
codes that the DICOM standard lists. An organ without an exact one, such as a tumor
or a single gyrus, has its name only.

**Regions** are ``GeomSubset`` prims of faces under the surface, in the family
``physioRegion``. Each has the name of its port, or ``wall``, and no face is in two
regions. The faces of a wall's mesh that springs hold are such a region too. Points are
named by ``GeomSubset`` prims of the element type ``point``, in the family
``physioPoints``.

**Material.** ``PhysioMaterialAPI`` is applied once per kind of physics, with that
kind as the instance. It holds the values *used for this part*, under the names of
the Python fields:

.. list-table::
   :header-rows: 1
   :widths: 30 24 46

   * - Attributes
     - ``model``
     - Values
   * - ``physio:material:fluid:``
     - ``newtonian``
     - ``density_kg_m3``, ``viscosity_pa_s``
   * - ``physio:material:solid:``
     - ``neo_hookean``
     - ``young_modulus_pa``, ``poisson_ratio``, ``wall_thickness_mm``. In a run with
       a moving wall and in a case

The defaults, their sources and their ranges are in ``monai_physio.TISSUES``. Each
value carries ``customData`` with ``source`` (a citation, ``user`` for a value that
is not the default, or ``unsourced`` for a default without a citation) and, where
published, ``low`` and ``high``.

Conditions, settings and provenance
===================================

**Condition.** Each prim under ``Conditions`` has a ``PhysioConditionAPI``:
``physio:condition:type``, the relationship ``applies_to`` to a region or to named points, and the
values of its type:

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - ``type``
     - Meaning
     - Values
   * - ``flow``
     - Imposed flow rate
     - ``interval_flow_m3_s``, the mean flow in each interval of ``interval_s``
       over one cycle, and ``smoothing_s``: what the run started from.
       ``flow_m3_s``: what was imposed, one time sample per frame
   * - ``rcr``
     - Three-element Windkessel
     - ``proximal_resistance_pa_s_m3``, ``distal_resistance_pa_s_m3``,
       ``compliance_m3_pa``, ``initial_pressure_pa``
   * - ``no_slip``
     - The fluid moves with the wall
     - None
   * - ``spring``
     - Elastic support of a moving wall
     - ``stiffness_pa_m``, with ``source`` as for a material
   * - ``fixed``
     - Points that do not move
     - None

**Settings and provenance.** ``PhysioSimulationAPI`` on the run holds in
``physio:simulation:`` the ``solver``, the ``workflow`` class, the
``software_version``, the relationship ``anatomy`` to the part,
``heart_rate_bpm``, ``systolic_pressure_mmhg``, ``diastolic_pressure_mmhg``, and
``start_time_s``, the simulated time at time 0 of the file. The numerical settings
are ``cycles``, ``dt_s``, ``frame_interval_s``, ``element_size_mm``, ``spacing_mm``,
``precision``, ``sound_speed_m_s``, ``smagorinsky``, ``geometry_spacing_mm``,
``margin_mm``, ``collar_mm`` and ``meshed_wall_thickness_mm``; a run has those that its
workflow uses. A thin wall is meshed thicker than it is, with a Young's modulus that is
lower in proportion; the material has the values of the wall itself, and
``meshed_wall_thickness_mm`` the thickness of the mesh. Step-by-step records stay in ``steps.npz``, ``run.json`` and
``summary.json`` beside the USD file.

Running a simulation again
==========================

:meth:`~monai_physio.aorta.AortaProcessFlowUSD.load_run` reads a run file and
returns the workflow and its inputs:

.. code-block:: python

   from monai_physio.aorta import AortaProcessFlowUSD

   workflow, inputs = AortaProcessFlowUSD().load_run("aorta_flow.usd")
   result = workflow.process(**inputs)

The simulation uses what the file says. A changed outlet or setting, for example, is
the one that runs.

* A 1D result repeats to rounding error.
* USD stores points with 32 bits, so the lumen of a 3D run differs by about 1e-5 mm
  from that of the first run. The mean flows and pressures agree, but the eddies in
  the flow differ in detail.
* A 3D Navier-Stokes run starts from the mesh in the file.
* A run with a moving wall starts from the meshes of the lumen and the wall at rest. A
  file that was written before these were part of it cannot be run again;
  ``load_run`` says what it lacks.

Sharing a case between runs
===========================

By default a run file holds everything. Several runs of one patient can instead share
a **case file** with the part, its materials and the images:

.. code-block:: python

   from monai_physio.aorta import AortaProcessFlowUSD, AortaVisualizeFlow

   AortaProcessFlowUSD().save_case(geometry, flow_parameters, "case.usd")
   AortaVisualizeFlow().save_flow_usd(result, "aorta_flow.usd", case_usd_file="case.usd")

* The run file refers to ``/World`` of the case with a relative path, so move the
  folders of both together.
* The run file holds what differs from the case. A run with other blood, or with a
  surface from another grid, has its own values, which take precedence.
* Do not change a case that has runs. The runs would then show an anatomy that they
  were not computed on. Write another case instead.
* Put a 4D image into the run file: its phases follow the clock of the run.

Cycles and synchronization
==========================

``PhysioSceneAPI`` on ``/World`` holds the schema version and the cycle:

.. list-table::
   :header-rows: 1
   :widths: 40 14 46

   * - Attribute (``physio:scene:`` ...)
     - Type
     - Meaning
   * - ``schema_version``
     - int
     - 1
   * - ``cycle``
     - token
     - ``none``, ``cardiac`` or ``respiratory``
   * - ``cycle_period_s``
     - double
     - Duration of a cycle on the clock of the file
   * - ``phase_at_zero_percent``
     - double
     - Phase of the source images at time 0
   * - ``time_basis``
     - token
     - ``physical`` (measured or simulated seconds), ``nominal`` (an assumed
       period) or ``stretched`` (fitted to another cycle)

``phase_at_zero_percent`` is needed because simulated time does not start at the
first image phase. The aorta workflows start in the middle of the filling gap
before ejection
(:meth:`~monai_physio.aorta.AortaProcessFlow.beat_start_s`). Playing image phase
0 with the first flow frame would show the wrong heart phase for the flow.

An exporter that combines a 4D image with a flow writes phase *p* (percent) at
(:meth:`~monai_physio.ConvertImageToUSD.phase_times`)

.. code-block:: text

   t = ((p - phase_at_zero_percent) mod 100) / 100 * cycle_period_s

and keeps the original time in ``source_time_s``. Only a cardiac image is
stretched to a cardiac simulation. A respiratory image keeps its own period.

Reading without registration
============================

The schemas are not registered with OpenUSD. A file opens in any program, and
every authored attribute reads correctly, but ``HasAPI`` returns false for them.
So **writers author every value they rely on**, and readers look for attributes,
not for ``HasAPI``. The scene has a ``schema_version``; every attribute is
optional. The semantic labels are those of ``UsdSemantics.LabelsAPI``, which
OpenUSD registers.

What other programs show
========================

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Content
     - ``monai-physio-view``
     - A viewer without our code
   * - Surfaces, motion, materials
     - Yes; materials as flat color
     - Yes
   * - Tetrahedral flow
     - Yes
     - No; the lumen surface shows
   * - Fields on a grid
     - Yes
     - Nothing; the prim is an empty ``Xform``
   * - 1D curves
     - Yes, as tubes with field colors
     - Tubes, without field colors
   * - Images
     - Yes, as slices
     - Nothing; the prim is an empty ``Xform``
   * - First view
     - Yes
     - The camera, visibility, opacity and time range

The right column follows from the prim types. It has **not** been tested in
Omniverse.

Limits
======

* The anatomy exporters write the names, codes and label values of organs, and no
  physical properties: ``PhysioMaterialAPI`` is written by the flow workflows only.
* There are conditions and materials for blood flow and an elastic wall. Perfusion,
  electrical activity, transport of a drug, devices and the coupling of two
  simulations have none.
* The schema definition files that would make ``HasAPI`` work are not part of the
  package.
* The Navier-Stokes solver computes velocity at the vertices and at the middle of the
  edges of its mesh. The file holds the values at the vertices only.
* Images are shown as slices. Volume rendering would need a copy of the voxels as
  an OpenVDB file beside the USD file, because OpenUSD volumes only refer to such
  files.
