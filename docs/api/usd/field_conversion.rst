====================================
Velocity and Displacement Fields
====================================

.. currentmodule:: monai_physio

:class:`ConvertFieldsToUSD` stores a velocity or displacement field in a USD file as a
field, not as arrows or streamlines that were drawn of it. ``monai-physio-view`` draws
those, as its user chooses (:doc:`/viewing_usd`).
:doc:`/developer/usd_medical_schema` describes how the field is stored.

Add the motion that an image registration found, one displacement field [mm] per phase::

    from monai_physio import ConvertFieldsToUSD

    motion = ConvertFieldsToUSD("motion", ["phase0.mha", "phase1.mha"], [0.0, 0.5])
    motion.add_to_usd("beating_heart.usd")

Add a flow whose array has another name, in cm/s::

    flow = ConvertFieldsToUSD("flow", ["flow_0.vtu", "flow_1.vtu"], [0.0, 0.1])
    flow.set_field("velocity", factor=0.01, array="U")
    flow.set_display("streamlines")
    flow.add_to_usd("aorta.usd")

.. autoclass:: ConvertFieldsToUSD
   :members:
   :inherited-members:
