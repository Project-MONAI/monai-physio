====================================
USD Generation Modules
====================================

.. currentmodule:: monai_physio

Convert medical imaging data to Universal Scene Description (USD) format for NVIDIA Omniverse.

Overview
========

USD generation tools for creating animated 3D models from medical images:

* **USD Tools**: Core USD file operations
* **Anatomy Tools**: Anatomical structure handling
* **VTK Conversion**: Convert VTK meshes to USD with :class:`ConvertVTKToUSD`
* **Images**: Store 3D and 4D medical images in USD with :class:`ConvertImageToUSD`
* **Fields**: Store velocity and displacement fields in USD with :class:`ConvertFieldsToUSD`

Quick Links
===========

**USD Modules**:
   * :doc:`process_usd` - Core USD utilities
   * :doc:`process_usd_anatomy` - Anatomical structure tools
   * :doc:`vtk_conversion` - VTK to USD conversion (preferred high-level API)
   * :doc:`image_conversion` - 3D and 4D medical images, and the ``physio:`` attributes
   * :doc:`field_conversion` - Velocity and displacement fields
   * :doc:`vtk_to_usd_lib` - Low-level ``vtk_to_usd`` subpackage (advanced)

Module Documentation
====================

.. toctree::
   :maxdepth: 2

   process_usd
   process_usd_anatomy
   vtk_conversion
   image_conversion
   field_conversion
   vtk_to_usd_lib

Quick Start
===========

Convert VTK to USD
------------------

.. code-block:: python

   from monai_physio import ConvertVTKToUSD
   
   converter = ConvertVTKToUSD.from_files(
       data_basename="Heart",
       vtk_files=["heart_phase_00.vtk", "heart_phase_01.vtk"],
       time_codes=[0.0, 1.0],
   )
   stage = converter.convert("animated_heart.usd")

Create Anatomical Scene
-----------------------

.. code-block:: python

   from monai_physio import process_usd_anatomy

   stage = process_usd_anatomy.create_anatomical_stage()
   process_usd_anatomy.add_heart_model(stage, "heart.vtk")
   process_usd_anatomy.add_lungs_model(stage, "lungs.vtk")
   stage.Save()

See Also
========

* :doc:`../workflows` - Complete USD workflows
* :doc:`../segmentation/index` - Segmentation for USD generation

.. rubric:: Navigation

:doc:`../model_registration/pca` | :doc:`../index` | :doc:`process_usd`
