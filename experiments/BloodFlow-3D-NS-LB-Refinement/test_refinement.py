"""Checks of the refinement analysis on synthetic ladders and saved records.

The fit and target selection are checked on exact power laws. The analysis of
saved records uses ``output/runs`` (or the folder in NS_LB_REFINEMENT_RUNS)
and skips when it is missing; ``run.py`` writes it.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from analyze import (
    CONFIG,
    analyze,
    cheapest_within,
    extrapolate,
    fit_power_law,
    select,
)

ROOT = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("NS_LB_REFINEMENT_RUNS", ROOT / "output" / "runs"))


@pytest.mark.parametrize("order", [1.0, 2.0, 1.4])
def test_fit_recovers_an_exact_power_law(order: float) -> None:
    """Q_inf, A and p of Q = 100 + 3 h^p from four resolutions."""
    h = np.array([3.0, 2.0, 1.5, 1.0])
    q_inf, a, p = fit_power_law(h, 100.0 + 3.0 * h**order)
    assert q_inf == pytest.approx(100.0, abs=1e-6)
    assert a == pytest.approx(3.0, rel=1e-5)
    assert p == pytest.approx(order, rel=1e-5)


def ladder(values: list[float]) -> list[dict[str, Any]]:
    """Records of a coarse-to-fine ladder holding one quantity."""
    h = [3.0, 2.0, 1.5, 1.0]
    return [{"resolution_mm": hi, "summary": {"q": v}} for hi, v in zip(h, values)]


def test_extrapolation_without_the_coarsest_measures_uncertainty() -> None:
    """Exact data agree with and without the coarsest; a kink does not."""
    h = np.array([3.0, 2.0, 1.5, 1.0])
    mean, half = extrapolate(ladder(list(50.0 - 2.0 * h**2)), "q")
    assert mean == pytest.approx(50.0, abs=1e-6)
    assert half == pytest.approx(0.0, abs=1e-6)
    kinked = list(50.0 - 2.0 * h**2)
    kinked[0] -= 1.0
    assert extrapolate(ladder(kinked), "q")[1] > 0.01
    with pytest.raises(ValueError, match="four"):
        extrapolate(ladder([1.0, 2.0, 3.0]), "q")


def test_cheapest_within_takes_the_coarsest_run_meeting_the_target() -> None:
    """The first row within the target, or None when none is."""
    rows = [{"error_mmhg": e} for e in (2.5, 1.4, 0.9, 0.3)]
    assert cheapest_within(rows, 2.0) is rows[1]
    assert cheapest_within(rows, 0.3) is rows[3]
    assert cheapest_within(rows, 0.1) is None


def test_select_keeps_configured_cases_coarse_to_fine() -> None:
    """Configured pairs only, coarse to fine whatever the time steps."""
    records = {
        f"ns_{h:g}_{dt:g}": {"resolution_mm": h, "second": dt}
        for h, dt in ((1.0, 2.5), (3.0, 7.5), (2.0, 5.0), (1.0, 5.0))
    }
    cases = [[3.0, 7.5], [2.0, 5.0], [1.0, 2.5]]
    chosen = select(records, "ns", cases, True)
    assert [(r["resolution_mm"], r["second"]) for r in chosen] == [
        (3.0, 7.5),
        (2.0, 5.0),
        (1.0, 2.5),
    ]
    assert select(records, "ns", [*cases, [0.5, 1.25]], False) == chosen
    with pytest.raises(SystemExit, match="ns_0.5_1.25"):
        select(records, "ns", [*cases, [0.5, 1.25]], True)


def test_saved_runs() -> None:
    """The NS reference is converged and every run splits flow alike."""
    if not RUNS.exists() or not any(RUNS.glob("*.json")):
        pytest.skip(f"Run run.py first: no records in {RUNS}")
    result = analyze(RUNS)
    for name in CONFIG["error_quantities"]:
        assert result["reference_uncertainty_mmhg"][name] < 0.1
    for row in result["rows"]:
        assert row["flow_share_difference_points"] < 0.5
    ns_errors = [r["error_mmhg"] for r in result["rows"] if r["solver"] == "ns"]
    assert ns_errors == sorted(ns_errors, reverse=True)
