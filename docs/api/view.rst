====================================
Visualizers and Viewers
====================================

.. currentmodule:: monai_physio.view

A :class:`VisualizeBase` holds what to show and when (a clock, fields and
cameras); a viewer draws it. ``import monai_physio`` does not load this
subpackage. The interactive Newton viewer
``monai_physio.view.viewer_newton.ViewerNewton``
and :class:`RecordUSD`, which makes screenshots and movies without a window, need
the ``[view]`` extra (``pip install "monai-physio[view]"``) and a CUDA GPU; see
:doc:`../viewing_usd`.

What the viewer shows comes from a USD file. Open it interactively with
``monai-physio-view FILE`` or :func:`launch`, or make pictures and movies of it
with::

    from monai_physio.view import RecordUSD

    with RecordUSD("aorta_flow.usd") as record:
        record.show_field("pressure_pa")
        record.screenshot("peak_pressure.png")
        record.show_flow("streamlines")
        record.record_movie("speed.mp4")

:class:`~monai_physio.view.visualize_usd.VisualizeUSD` plays the surfaces of a
USD file, :class:`VisualizeFlowUSD` a velocity or displacement field in it, on a
tetrahedral mesh or a grid, and :class:`VisualizeImageUSD` slices of its medical images.

.. autoclass:: RecordUSD
   :members:

.. autoclass:: Camera
   :members:

.. autoclass:: DrawTarget
   :members:

.. autoclass:: VisualizeBase
   :members:

.. autoclass:: VisualizeFlowUSD
   :members:

.. autoclass:: VisualizeImage
   :members:

.. autoclass:: VisualizeImageUSD
   :members:

.. autoclass:: monai_physio.view.visualize_usd.VisualizeUSD
   :members:

.. autoclass:: monai_physio.view.visualize_usd.SurfaceLook
   :members:

.. autoclass:: monai_physio.view.viewer_base.ViewerBase
   :members:

``monai_physio.view.viewer_newton.ViewerNewton`` is the :class:`~monai_physio.view.viewer_base.ViewerBase`
that draws its layers in a Newton window or offscreen. Its module needs Newton
when it is imported, which this documentation is built without, so it is
described by its docstrings: ``ViewerNewton(layers, renderer="gl", headless=False,
width=1280, height=720, loop=True)``, with ``run``, ``frame``, ``pick_camera``,
``screenshot``, ``pixels``, ``close`` and the ``cutting_plane`` it applies to
every surface. ``open_usd`` shows another USD file in place of the shown one,
and ``command`` obeys a command of another program.

Starting and driving the viewer from another program
====================================================

See :doc:`../viewing_usd` for how these are used together.

.. autofunction:: launch

.. autofunction:: launch_command

.. autofunction:: prepare

.. automodule:: monai_physio.view.process_control
   :members: send_command, ProcessControl

.. autoclass:: monai_physio.view.VisualizeArrays
   :members:

.. autoclass:: monai_physio.view.process_usd_source.ProcessUSDSource
   :members:

Processing on the GPU
=====================

.. autoclass:: monai_physio.view.process_flow_tracers.ProcessFlowTracers
   :members:

.. autoclass:: monai_physio.view.process_surface_fields.ProcessSurfaceFields
   :members:

.. autoclass:: monai_physio.view.process_cutting_plane.ProcessCuttingPlane
   :members:

Window panels
=============

.. autoclass:: monai_physio.view.panels.ViewerPanels
   :members:

.. autofunction:: monai_physio.view.interactor.view_ray
