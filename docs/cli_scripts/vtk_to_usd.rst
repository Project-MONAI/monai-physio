=====================
VTK to USD Conversion
=====================

The ``monai-physio-convert-vtk-to-usd`` command converts VTK, VTP, VTU, or VTI
files to USD for Omniverse visualization. Multiple input files are
treated as an ordered time series by default; pass ``--static-merge`` to
instead merge unrelated static meshes into one scene with no time samples.

Basic Usage
===========

.. code-block:: bash

   monai-physio-convert-vtk-to-usd heart.vtp \
       --output heart.usd

Time Series
===========

.. code-block:: bash

   monai-physio-convert-vtk-to-usd heart_*.vtp \
       --output heart_animation.usd \
       --fps 30

Appearance Options
==================

Solid color:

.. code-block:: bash

   monai-physio-convert-vtk-to-usd heart.vtp \
       --output heart_red.usd \
       --appearance solid \
       --color 1 0 0

One anatomy material for every mesh:

.. code-block:: bash

   monai-physio-convert-vtk-to-usd heart.vtp \
       --output heart_material.usd \
       --appearance anatomy \
       --anatomy-type heart

A material per structure. Omitting ``--anatomy-type`` picks each object's
material from its name, and with ``--static-merge`` the objects are named after
the structures recorded in each file's ``SegmentationLabelNames`` field data -
as written by the image-to-VTK workflow:

.. code-block:: bash

   monai-physio-convert-vtk-to-usd patient_highres_*.vtp \
       --output heart_structures.usd \
       --appearance anatomy \
       --static-merge

Colormap from a VTK point data array:

.. code-block:: bash

   monai-physio-convert-vtk-to-usd frame_*.vtk \
       --output stress.usd \
       --appearance colormap \
       --primvar physio:stress_c0 \
       --cmap viridis \
       --intensity-range 0 500

Splitting
=========

By default, meshes are split by connected component. Use ``--no-split`` to keep
one mesh, or ``--by-cell-type`` to split by cell type.

.. code-block:: bash

   monai-physio-convert-vtk-to-usd mesh.vtu \
       --output mesh.usd \
       --by-cell-type

Velocity and Displacement Fields
================================

A velocity or displacement at the points of an image (``.vti``) or of a mesh of
tetrahedra only is written as a field. ``monai-physio-view`` draws arrows,
streamlines or particles from it, as its user chooses (:doc:`../viewing_usd`):

.. code-block:: bash

   monai-physio-convert-vtk-to-usd flow_*.vtu \
       --output flow.usd \
       --fps 30

* Arrays of three components are recognized by a name that starts with ``velocity`` or
  ``displacement`` and ends in the unit: ``_m_s``, ``_cm_s`` or ``_mm_s``, and ``_m``,
  ``_cm`` or ``_mm``. An array that is just called ``velocity`` or ``displacement`` is
  taken as m/s or mm, with a warning. One of each is written: of those that state
  their unit, that with the shortest name.
* A pressure on tetrahedra is written with them if its name starts with ``pressure``
  and ends in ``_pa`` or ``_mmhg``.
* The surface of a mesh is written as well. Its arrays keep the vector components of
  the input file, in LPS; those of the field are along the axes of the USD file. An
  image with a field gives the field only, because its surface is just a box.
* In a time series, every frame needs the field, and images need the same size.
* A point of an image where the vector is zero counts as outside the field.
* Where a field cannot be written, a warning says why, and the file is as it would be
  with ``--no-fields``. For an array named by ``--field`` this is an error.
* With ``--static-merge``, a file with fields cannot be called ``Fields``, because the
  names of its surfaces and fields would clash.

Name an array that is called something else, with its factor to m/s or m:

.. code-block:: bash

   monai-physio-convert-vtk-to-usd flow_*.vtu \
       --output flow.usd \
       --field U \
       --field-quantity velocity \
       --field-scale 0.01

``--no-fields`` turns this off. Surface meshes, such as VTP files, are converted the
same way with and without it.

Python API
==========

Use :class:`monai_physio.WorkflowConvertVTKToUSD` for the workflow API
(splitting and appearance built in) and :class:`monai_physio.ConvertVTKToUSD`
for lower-level control (e.g. anatomical label splitting via ``mask_ids``).
Both take in-memory PyVista/VTK meshes. :class:`monai_physio.ConvertFieldsToUSD` adds
a field to an existing USD file.

Related Pages
=============

* :doc:`overview`
* :doc:`../api/usd/vtk_conversion`
* :doc:`../api/usd/field_conversion`
* :doc:`../developer/usd_generation`
