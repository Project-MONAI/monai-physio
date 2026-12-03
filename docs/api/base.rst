====================================
Base Class
====================================

.. module:: monai_physio.monai_physio_base
.. currentmodule:: monai_physio

``MONAIPhysioBase`` provides the shared logging behavior used by workflow,
segmentation, registration, transform, contour, and USD helper classes.

Class Reference
===============

.. autoclass:: MONAIPhysioBase
   :members:
   :undoc-members:
   :show-inheritance:

.. autodata:: ProgressCallback

   ``Callable[[float, str], None]``: called with the completed fraction in
   ``[0, 1]`` and a status message; see :meth:`MONAIPhysioBase.set_progress_callback`.

Logging
=======

Runtime classes should call ``log_info()``, ``log_debug()``, and
``log_warning()`` instead of printing directly. All classes share the
``"MONAIPhysio"`` logger and prefix each message with their class name.

* **Levels.** Each object logs at the ``log_level`` it was created with, so a
  quiet registrar does not silence a verbose workflow.
  ``MONAIPhysioBase.set_log_level()`` sets a floor for every object at once.
* **Where messages go.** If the application has configured logging before the
  first MONAI Physio object is created (``logging.basicConfig()``, 3D Slicer,
  most notebook setups), messages propagate to its handlers and take its
  format. Otherwise MONAI Physio prints them to the console itself, once.
* **Filtering.** ``set_log_classes()`` shows only the named classes, wherever
  the messages go; ``set_log_all_classes()`` shows them all again.

.. code-block:: python

   import logging

   from monai_physio import MONAIPhysioBase

   class MyProcessor(MONAIPhysioBase):
       def __init__(self) -> None:
           super().__init__(class_name="MyProcessor", log_level=logging.INFO)

       def process(self) -> None:
           self.log_info("Starting processing")
           self.log_debug("Detailed diagnostic state")
           self.log_warning("Recoverable issue")

   processor = MyProcessor()
   processor.process()

   MONAIPhysioBase.set_log_classes(["MyProcessor"])
   MONAIPhysioBase.set_log_all_classes()

Extension Notes
===============

New runtime classes should inherit from ``MONAIPhysioBase`` and pass a
``class_name`` plus ``log_level`` to ``super().__init__``. Standalone scripts,
data containers, and small pure utility functions do not need to inherit from
the base class.

See Also
========

* :doc:`workflows`
* :doc:`../developer/architecture`
* :doc:`../developer/extending`
