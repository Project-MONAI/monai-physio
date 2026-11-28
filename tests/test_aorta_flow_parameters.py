"""Tests for the aortic flow parameters.

Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

import pytest

pytest.importorskip("skimage")

from monai_physio.aorta import AortaFlowParameters
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries


def test_mean_pressure_uses_the_one_third_rule() -> None:
    """The input mean pressure is diastolic plus a third of the pulse."""
    flow_parameters = AortaFlowParameters(
        systolic_pressure_mmhg=120.0, diastolic_pressure_mmhg=81.0
    )
    assert flow_parameters.mean_pressure_mmhg == pytest.approx(94.0)
    assert AortaFlowParameters().mean_pressure_mmhg == pytest.approx(78.0 + 34.0 / 3.0)


def test_initial_pressure_is_80_mmhg() -> None:
    """The default outlet capacitors start at 80 mmHg."""
    assert AortaFlowParameters().initial_pressure_pa == pytest.approx(
        80.0 * ProcessFlowBoundaries.MMHG_PA
    )
