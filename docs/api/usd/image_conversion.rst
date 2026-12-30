====================================
Medical Images in USD Files
====================================

.. currentmodule:: monai_physio

:class:`ConvertImageToUSD` stores a 3D or 4D medical image in a USD file, whole
and lossless, with acquisition details like those of DICOM and the slices and
intensity window to show first. ``monai-physio-view`` shows the slices
(:doc:`/viewing_usd`). :doc:`/developer/usd_medical_schema` describes the
attributes.

Add the CT of a patient to the USD file of a flow simulation::

    from monai_physio import ConvertImageToUSD

    image = ConvertImageToUSD("chest_ct", ["chest_ct.mha"])
    image.set_quantity("attenuation", "[hnsf'U]")
    image.set_display(planes=("coronal",), window=(40.0, 400.0))
    image.add_to_usd("aorta_flow.usd")

A 4D image takes one file per phase and the time of each phase. Here ten phases of
a gated CT are fitted to a beat of 0.8 s that starts at phase 65%::

    percent = [10.0 * index for index in range(10)]
    times_s = ConvertImageToUSD.phase_times(percent, 0.8, phase_at_zero_percent=65.0)
    image = ConvertImageToUSD("heart_ct", phase_files, times_s)
    image.set_phases(phase_percent=percent)
    image.add_to_usd("aorta_flow.usd")

.. autoclass:: ConvertImageToUSD
   :members:
   :inherited-members:

Attributes of the Files
=======================

.. automodule:: monai_physio.usd_schema
   :members:

SNOMED CT Codes of Organs
=========================

.. automodule:: monai_physio.anatomy_codes
   :members:
