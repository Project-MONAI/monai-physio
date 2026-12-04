=========================
Model Registration Base
=========================

.. module:: monai_physio.register_models_base
.. currentmodule:: monai_physio

The contract every model registration class shares: the fixed model is given
to ``__init__``, optional settings have ``set_*`` methods, and
``register(moving_model)`` calls the subclass's ``registration_method`` hook
and returns ``registered_model``, ``moving_to_fixed_transform`` and
``fixed_to_moving_transform``. :class:`RegisterModelsPCA` is the one exception:
the model it deforms is its template, so its ``register()`` takes no moving
model.

Class Reference
===============

.. autoclass:: RegisterModelsBase
   :members:
   :undoc-members:
   :show-inheritance:

.. rubric:: Navigation

:doc:`index` | :doc:`icp` | :doc:`distance_maps`
