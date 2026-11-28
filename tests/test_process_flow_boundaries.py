"""Windkessel and inlet-flow checks of the solver-independent flow boundaries."""

import numpy as np

from monai_physio.process_flow_boundaries import ProcessFlowBoundaries, Windkessel


def test_windkessel_steady_state_and_split() -> None:
    """Constant flow relaxes to (R_p + R_d) Q; split outlets recover the totals."""
    windkessel = Windkessel(1e7, 9e7, 1e-8, 0.0)
    flow, dt, tau = 5e-5, 1e-3, 9e7 * 1e-8
    pressures = [windkessel.advance(flow, dt) for _ in range(20000)]
    assert abs(pressures[-1] / (1e8 * flow) - 1) < 1e-6
    expected = 1e7 * flow + 9e7 * flow * (1 - np.exp(-0.5))
    assert abs(pressures[round(0.5 * tau / dt) - 1] / expected - 1) < 2e-3
    outlets = [
        Windkessel.from_total(f, 3.33e8, 6.8e-9, 0.06, 1e4)
        for f in (0.70, 0.17, 0.08, 0.05)
    ]
    resistances = [w.proximal_resistance + w.distal_resistance for w in outlets]
    assert abs(1 / sum(1 / r for r in resistances) / 3.33e8 - 1) < 1e-12
    assert abs(sum(w.compliance for w in outlets) / 6.8e-9 - 1) < 1e-12
    for windkessel, resistance in zip(outlets, resistances):
        assert abs(windkessel.proximal_resistance / resistance - 0.06) < 1e-12


def test_inlet_flow_preserves_volume_and_sign() -> None:
    """Gaussian smoothing keeps Q >= 0, every beat volume and a consistent dQ/dt."""
    flux = np.zeros(100)
    for start in (0, 34, 67):
        flux[start : start + 12] = np.repeat([20e-6, 120e-6, 180e-6, 60e-6], 3)
    times = (np.arange(30000) + 0.5) * 1e-4
    flow, derivative = ProcessFlowBoundaries.inlet_flow(times, flux, 0.03, 0.03)
    assert np.all(flow >= 0)
    assert flow.max() < flux.max()
    for start, low, high in ((0, -0.2, 0.82), (34, 0.82, 1.81), (67, 1.81, 2.8)):
        window = np.mod(times - low, 3.0) < high - low
        beat = flow[window].sum() * 1e-4
        assert abs(beat / (flux[start : start + 12].sum() * 0.03) - 1) <= 1e-6
    numerical = np.gradient(flow, times)
    scale = np.abs(derivative).max()
    np.testing.assert_allclose(derivative[1:-1], numerical[1:-1], atol=1e-5 * scale)


def test_mmhg_is_the_exact_conversion() -> None:
    """One mmHg is 133.322387415 Pa."""
    assert ProcessFlowBoundaries.MMHG_PA == 133.322387415
