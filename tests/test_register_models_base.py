"""Tests for the contract RegisterModelsBase gives every model registration.

The models are small synthetic spheres, so each registration runs in moments.
"""

from typing import Any

import itk
import numpy as np
import pytest
import pyvista as pv

from monai_physio import (
    RegisterModelsBase,
    RegisterModelsDistanceMaps,
    RegisterModelsICP,
    RegisterModelsICPITK,
    RegisterModelsPCA,
)

_STANDARD_KEYS = (
    "registered_model",
    "moving_to_fixed_transform",
    "fixed_to_moving_transform",
)


def test_registrars_implement_the_hook_and_keep_the_public_driver() -> None:
    """ICP, ICPITK and DistanceMaps implement registration_method only.

    PCA is the documented exception: it deforms its own template, so it
    replaces register() and leaves the hook alone.
    """
    for registrar_class in (
        RegisterModelsICP,
        RegisterModelsICPITK,
        RegisterModelsDistanceMaps,
    ):
        assert (
            registrar_class.registration_method
            is not RegisterModelsBase.registration_method
        ), registrar_class
        assert registrar_class.register is RegisterModelsBase.register
    assert issubclass(RegisterModelsPCA, RegisterModelsBase)
    assert "register" in vars(RegisterModelsPCA)


def test_register_returns_and_keeps_the_standard_results() -> None:
    """register(moving_model) returns the three results and stores them."""
    fixed = pv.Sphere(radius=10.0, theta_resolution=24, phi_resolution=24)
    moving = fixed.translate((3.0, -2.0, 1.0), inplace=False)
    registrar = RegisterModelsICP(fixed_model=fixed)
    registrar.set_transform_type("Rigid")

    result = registrar.register(moving)

    for key in _STANDARD_KEYS:
        assert result[key] is getattr(registrar, key)
    assert registrar.moving_model is moving
    np.testing.assert_allclose(
        np.asarray(result["registered_model"].points),
        np.asarray(fixed.points),
        atol=1e-3,
    )
    point = result["moving_to_fixed_transform"].TransformPoint([13.0, -2.0, 1.0])
    np.testing.assert_allclose(np.asarray(point), [10.0, 0.0, 0.0], atol=1e-3)


def test_set_fixed_model_forgets_the_previous_results() -> None:
    """A new target invalidates results computed against the old one."""
    fixed = pv.Sphere(radius=10.0)
    registrar = RegisterModelsICP(fixed_model=fixed)
    registrar.register(fixed.translate((1.0, 0.0, 0.0), inplace=False))

    registrar.set_fixed_model(pv.Sphere(radius=12.0))

    for key in _STANDARD_KEYS:
        assert getattr(registrar, key) is None


def test_distance_maps_takes_the_moving_model_per_call() -> None:
    """With transform type 'None' the moving model comes back unchanged."""
    fixed = pv.Sphere(radius=8.0)
    moving = fixed.translate((1.0, 0.0, 0.0), inplace=False)
    reference = itk.image_from_array(np.zeros((32, 32, 32), dtype=np.float32))
    reference.SetSpacing([1.0, 1.0, 1.0])
    reference.SetOrigin([-16.0, -16.0, -16.0])
    registrar = RegisterModelsDistanceMaps(fixed_model=fixed, reference_image=reference)
    registrar.set_transform_type("None")
    registrar.set_mask_dilation_mm(0.0)

    result = registrar.register(moving)

    for key in _STANDARD_KEYS:
        assert result[key] is getattr(registrar, key)
    np.testing.assert_allclose(
        np.asarray(result["registered_model"].points), np.asarray(moving.points)
    )


@pytest.mark.parametrize(
    ("registrar", "setter", "value"),
    [
        (RegisterModelsICP(fixed_model=pv.Sphere()), "set_transform_type", "Shear"),
        (RegisterModelsICP(fixed_model=pv.Sphere()), "set_max_iterations", 0),
    ],
)
def test_icp_setters_validate(registrar: Any, setter: str, value: Any) -> None:
    """Invalid settings are rejected when set, not at registration."""
    with pytest.raises(ValueError):
        getattr(registrar, setter)(value)


@pytest.mark.parametrize(
    ("setter", "value"),
    [
        ("set_transform_type", "Elastic"),
        ("set_deformable_engine", "ants"),
        ("set_distance_squared_max", 0.0),
        ("set_mask_dilation_mm", -1.0),
    ],
)
def test_distance_maps_setters_validate(setter: str, value: Any) -> None:
    """Invalid settings are rejected when set, not at registration."""
    registrar = RegisterModelsDistanceMaps(
        fixed_model=pv.Sphere(),
        reference_image=itk.image_from_array(np.zeros((4, 4, 4), dtype=np.float32)),
    )
    with pytest.raises(ValueError):
        getattr(registrar, setter)(value)
