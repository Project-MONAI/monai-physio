========================
Extending MONAI Physio
========================

MONAI Physio is a beta toolkit for creating personalized physiological
digital twins. Prefer small, explicit extensions that match the current class
boundaries over large compatibility layers.

Where to Start
==============

* **Workflows**: add or modify complete pipelines.
* **CLI wrappers**: expose workflow classes for repeatable command-line use.
* **Utilities**: add focused image, contour, transform, or USD helpers.
* **Experiments**: keep exploratory research in ``experiments/``. Experiments
  document prior and ongoing research used to define the toolkit, but they are
  not examples for users or developers.

Runtime Class Pattern
=====================

.. code-block:: python

   import logging

   from monai_physio import MONAIPhysioBase

   class MyWorkflow(MONAIPhysioBase):
       def __init__(self, input_file: str, log_level: int | str = logging.INFO):
           super().__init__(class_name="MyWorkflow", log_level=log_level)
           self.input_file = input_file

       def process(self) -> str:
           self.log_info("Processing %s", self.input_file)
           return self.input_file

CLI Wrapper Pattern
===================

.. code-block:: python

   import argparse
   import sys

   from my_module import MyWorkflow

   def main() -> int:
       parser = argparse.ArgumentParser(description="Run my workflow")
       parser.add_argument("--input-file", required=True)
       args = parser.parse_args()

       workflow = MyWorkflow(input_file=args.input_file)
       workflow.process()
       return 0

   if __name__ == "__main__":
       sys.exit(main())

Documentation Requirements
==========================

* Update docstrings for changed public methods.
* Update or add examples that use the actual current API.
* Run ``graphify update .`` after public API changes to refresh the knowledge
  graph (see :doc:`ai_assistants`).
* Avoid documenting planned APIs as if they are installed.

Testing Requirements
====================

Prefer real data: request the session fixtures (``test_directories``,
``download_test_data``, ``test_images``), which download it on first use. Real
data exercises the preprocessing, resampling, dtype and world-frame paths that
synthetic toy volumes bypass. Use synthetic ITK images or small PyVista meshes
only for a pure unit, such as axis arithmetic, or when real data would push the
test into a slow, GPU or Simpleware bucket it does not belong in. Mark tests that need a GPU, a slow runtime, or a licensed Simpleware
install with ``requires_gpu``, ``slow``, or ``requires_simpleware``.

.. code-block:: bash

   py -m pytest tests/ -v

See Also
========

* :doc:`../architecture`
* :doc:`workflows`
* :doc:`utilities`
* :doc:`migration_next`
