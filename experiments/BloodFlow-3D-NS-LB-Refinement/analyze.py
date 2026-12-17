"""Estimate converged root pressures and the run time to reach a target error.

For each fitted quantity Q (``config.json``), the NS and 20 m/s LB ladders
are each fitted with Q(h) = Q_inf + A h^p (least squares, p in [0.5, 4]),
once with every resolution and once without the coarsest. The reference is
the mean of the two NS Q_inf values and its uncertainty half their
difference; the two LB Q_inf values give the LB limit the same way. A run's
error is its largest absolute difference from the reference over the error
quantities. For each target error the cheapest NS and LB run within it (the
coarsest, as the ladders run from coarse to fine) is reported with its
per-beat and end-to-end times and peak GPU memory.

Writes ``refinement.json``, ``refinement.md`` (target and run tables) and
``refinement.tex`` (target table rows) to the output folder.

Usage::

  python experiments/BloodFlow-3D-NS-LB-Refinement/analyze.py
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def power_law(h: np.ndarray, q_inf: float, a: float, p: float) -> np.ndarray:
    """Return Q_inf + A h^p."""
    return q_inf + a * h**p


def fit_power_law(h: np.ndarray, q: np.ndarray) -> tuple[float, float, float]:
    """Fit Q = Q_inf + A h^p, p in [0.5, 4], from first- and second-order starts.

    Returns the (Q_inf, A, p) of the start with the smaller residual. Three
    resolutions determine the fit exactly, so its covariance is not needed.
    """
    best: Optional[tuple[np.ndarray, float]] = None
    for p0 in (1.0, 2.0):
        a0 = (q[0] - q[-1]) / (h[0] ** p0 - h[-1] ** p0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                parameters, _ = curve_fit(
                    power_law,
                    h,
                    q,
                    p0=(q[-1], a0, p0),
                    bounds=([-np.inf, -np.inf, 0.5], [np.inf, np.inf, 4.0]),
                    maxfev=20000,
                )
        except RuntimeError:
            continue
        residual = float(np.sum((power_law(h, *parameters) - q) ** 2))
        if best is None or residual < best[1]:
            best = (parameters, residual)
    if best is None:
        raise RuntimeError("Neither start converged")
    q_inf, a, p = best[0]
    return float(q_inf), float(a), float(p)


def extrapolate(runs: list[dict[str, Any]], key: str) -> tuple[float, float]:
    """Return the mean and half-difference of Q_inf with and without the coarsest.

    ``runs`` are ordered coarse to fine; four or more are needed to drop one.
    """
    h = np.array([r["resolution_mm"] for r in runs])
    q = np.array([r["summary"][key] for r in runs])
    if len(runs) < 4:
        raise ValueError(f"Need at least four resolutions, got {len(runs)}")
    full = fit_power_law(h, q)[0]
    fine = fit_power_law(h[1:], q[1:])[0]
    return (full + fine) / 2, abs(full - fine) / 2


def cheapest_within(
    rows: list[dict[str, Any]], target: float
) -> Optional[dict[str, Any]]:
    """Return the first (coarsest) row whose error is at most ``target``."""
    return next((row for row in rows if row["error_mmhg"] <= target), None)


def load_runs(runs: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the NS and LB records, each ordered coarse to fine."""
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(runs.glob("*.json"))
    ]
    if not records:
        raise SystemExit(f"Run run.py first: no records in {runs}")
    ns = sorted(
        (r for r in records if r["solver"] == "ns"), key=lambda r: -r["resolution_mm"]
    )
    lb = sorted(
        (r for r in records if r["solver"] == "lb"),
        key=lambda r: (r["second"], -r["resolution_mm"]),
    )
    return ns, lb


def configuration(row: dict[str, Any]) -> str:
    """Describe one run's resolution."""
    if row["solver"] == "ns":
        return f"h = {row['resolution_mm']:g} mm, dt = {row['second']:g} ms"
    return f"dx = {row['resolution_mm']:g} mm, c = {row['second']:g} m/s"


def analyze(runs: Path) -> dict[str, Any]:
    """Return the reference, LB limit, per-run errors and target table."""
    quantities: dict[str, str] = CONFIG["fitted_quantities"]
    error_names: list[str] = CONFIG["error_quantities"]
    ns, lb = load_runs(runs)
    ladder = [r for r in lb if r["second"] == CONFIG["lb_ladder_sound_speed_m_s"]]
    reference, uncertainty, lb_limit = {}, {}, {}
    for name, key in quantities.items():
        reference[name], uncertainty[name] = extrapolate(ns, key)
        lb_limit[name] = extrapolate(ladder, key)[0]
    finest_shares = ns[-1]["flow_shares"]
    rows = []
    for record in ns + lb:
        errors = {
            name: record["summary"][key] - reference[name]
            for name, key in quantities.items()
        }
        rows.append(
            {
                "case": f"{record['solver']}_{record['resolution_mm']:g}"
                f"_{record['second']:g}",
                "solver": record["solver"],
                "resolution_mm": record["resolution_mm"],
                "second": record["second"],
                "configuration": configuration(record),
                "steps_per_beat": record["steps_per_beat"],
                "errors_mmhg": errors,
                "error_mmhg": max(abs(errors[name]) for name in error_names),
                "flow_share_difference_points": 100
                * max(
                    abs(record["flow_shares"][n] - finest_shares[n])
                    for n in finest_shares
                ),
                "seconds_per_beat": record["speed"]["seconds_per_beat"],
                "process_seconds": record["process_seconds"],
                "peak_gpu_memory_gb": record["run"]["peak_gpu_memory_gb"],
            }
        )
    ns_rows = [row for row in rows if row["solver"] == "ns"]
    lb_rows = [
        row
        for row in rows
        if row["solver"] == "lb"
        and row["second"] == CONFIG["lb_ladder_sound_speed_m_s"]
    ]
    targets = [
        {
            "target_mmhg": target,
            "ns": cheapest_within(ns_rows, target),
            "lb": cheapest_within(lb_rows, target),
        }
        for target in CONFIG["target_errors_mmhg"]
    ]
    return {
        "reference_mmhg": reference,
        "reference_uncertainty_mmhg": uncertainty,
        "lb_limit_mmhg": lb_limit,
        "lb_limit_error_mmhg": max(
            abs(lb_limit[name] - reference[name]) for name in error_names
        ),
        "rows": rows,
        "targets": targets,
    }


def target_cells(row: Optional[dict[str, Any]], limit: float) -> list[str]:
    """Return one solver's cells of a target-table row."""
    if row is None:
        return [f"not reached (limit {limit:.2f})", "-", "-", "-", "-"]
    return [
        row["configuration"],
        f"{row['error_mmhg']:.2f}",
        f"{row['seconds_per_beat']:.1f}",
        f"{row['process_seconds']:.0f}",
        f"{row['peak_gpu_memory_gb']:.2f}",
    ]


def tables(result: dict[str, Any]) -> tuple[str, str]:
    """Return the Markdown target and run tables and the LaTeX target rows."""
    limit = result["lb_limit_error_mmhg"]
    lines = [
        (
            "| Target (mmHg) | NS configuration | NS error | NS s/beat | NS total (s) "
            "| NS GB | LB configuration | LB error | LB s/beat | LB total (s) | LB GB "
            "| LB speedup per beat | LB speedup total |"
        ),
        "|---" * 13 + "|",
    ]
    latex = []
    for entry in result["targets"]:
        ns, lb = entry["ns"], entry["lb"]
        cells = target_cells(ns, limit) + target_cells(lb, limit)
        if ns is not None and lb is not None:
            cells += [
                f"{ns['seconds_per_beat'] / lb['seconds_per_beat']:.2f}x",
                f"{ns['process_seconds'] / lb['process_seconds']:.2f}x",
            ]
        else:
            cells += ["-", "-"]
        lines.append(f"| <= {entry['target_mmhg']:g} | " + " | ".join(cells) + " |")
        latex.append(
            f"$\\le {entry['target_mmhg']:g}$ & "
            + " & ".join("--" if c == "-" else c for c in cells)
            + r" \\"
        )
    lines += [
        "",
        (
            "| Run | Configuration | Steps per beat | Systolic error | Pulse error "
            "| Drop error | Mean error | Flow-share difference (points) | s/beat "
            "| Total (s) | GB |"
        ),
        "|---" * 11 + "|",
    ]
    for row in result["rows"]:
        errors = row["errors_mmhg"]
        lines.append(
            f"| {row['solver'].upper()} | {row['configuration']} "
            f"| {row['steps_per_beat']} | {errors['systolic']:+.2f} "
            f"| {errors['pulse']:+.2f} | {errors['drop']:+.2f} "
            f"| {errors['mean']:+.2f} | {row['flow_share_difference_points']:.2f} "
            f"| {row['seconds_per_beat']:.1f} | {row['process_seconds']:.0f} "
            f"| {row['peak_gpu_memory_gb']:.2f} |"
        )
    return "\n".join(lines) + "\n", "\n".join(latex) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs",
        type=Path,
        default=ROOT / "output" / "runs",
        help="Folder of run.py's per-case JSON records.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output",
        help="Folder for refinement.json, refinement.md and refinement.tex.",
    )
    args = parser.parse_args()
    result = analyze(args.runs)
    markdown, latex = tables(result)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "refinement.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8"
    )
    (args.output / "refinement.md").write_text(markdown, encoding="utf-8")
    (args.output / "refinement.tex").write_text(latex, encoding="utf-8")
    for label, values in (
        ("NS reference", result["reference_mmhg"]),
        ("uncertainty", result["reference_uncertainty_mmhg"]),
        ("LB limit", result["lb_limit_mmhg"]),
    ):
        print(f"{label}: " + ", ".join(f"{k} {v:.2f}" for k, v in values.items()))
    print(markdown)


if __name__ == "__main__":
    main()
