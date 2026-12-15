====================================
Visualizers and Viewers
====================================

.. currentmodule:: monai_physio.view

A :class:`VisualizeBase` holds what to show and when (a clock, fields and
cameras); a viewer draws it. ``import monai_physio`` does not load this
subpackage. The interactive Newton viewer ``monai_physio.view.ViewerNewton``
and the offscreen screenshots and movies of the flow visualizers need the
``[view]`` extra (``pip install "monai-physio[view]"``) and a CUDA GPU; see
:doc:`../viewing_usd`.

The flow visualizers read the folders that
:class:`~monai_physio.aorta.AortaVisualizeFlowNS`,
:class:`~monai_physio.aorta.AortaVisualizeFlowLB` and the 1D workflow write.
Draw one interactively with::

    from monai_physio.view import VisualizeFlowFieldsNS
    from monai_physio.view.viewer_newton import ViewerNewton

    visualize = VisualizeFlowFieldsNS("results_folder")
    ViewerNewton([visualize]).run()

or make a picture or movie without a window with
:meth:`VisualizeFlowFieldsBase.screenshot` and
:meth:`VisualizeFlowFieldsBase.record_movie`.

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
