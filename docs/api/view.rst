====================================
Visualizers and Viewers
====================================

.. currentmodule:: monai_physio.view

A :class:`VisualizeBase` holds what to show and when (a clock, fields and
cameras); a viewer draws it. ``import monai_physio`` does not load this
subpackage. The interactive Newton viewer
``monai_physio.view.viewer_newton.ViewerNewton``
and the offscreen screenshots and movies of the flow visualizers need the
``[view]`` extra (``pip install "monai-physio[view]"``) and a CUDA GPU; see
:doc:`../viewing_usd`.

The flow visualizers read the folders that
:class:`~monai_physio.aorta.AortaVisualizeFlowNS`,
:class:`~monai_physio.aorta.AortaVisualizeFlowLB` and the 1D workflow write.
Draw one interactively with::

    from pathlib import Path

    from monai_physio.view import VisualizeFlowFieldsNS
    from monai_physio.view.viewer_newton import ViewerNewton

    visualize = VisualizeFlowFieldsNS(Path("results_folder"))
    ViewerNewton([visualize]).run()

or make a picture or movie without a window with
:meth:`VisualizeFlowFieldsBase.screenshot` and
:meth:`VisualizeFlowFieldsBase.record_movie`.

:class:`~monai_physio.view.visualize_usd.VisualizeUSD` plays the surfaces of a
USD file and :class:`VisualizeFlowUSD` the velocity field of a tetrahedral
mesh in it, as ``monai-physio-view`` does; see :doc:`../viewing_usd`.

.. autoclass:: Camera
   :members:

.. autoclass:: DrawTarget
   :members:

.. autoclass:: VisualizeBase
   :members:

.. autoclass:: VisualizeFlowFieldsBase
   :members:

.. autoclass:: VisualizeFlowFieldsNS
   :members:

.. autoclass:: VisualizeFlowFieldsLB
   :members:

.. autoclass:: VisualizeFlowFields1DNS
   :members:

.. autoclass:: VisualizeFlowUSD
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

.. automodule:: monai_physio.view.panels
   :members: scene_panel, time_panel, cutting_panel, view_panel, about_panel, scalar_bar

.. autofunction:: monai_physio.view.interactor.view_ray
