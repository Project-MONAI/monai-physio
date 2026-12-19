"""Tests for the aortic flow inputs of AortaProcessFlow.

Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

import itertools

import itk
import numpy as np
import pytest
from scipy.integrate import simpson

pytest.importorskip("skimage")

from monai_physio.aorta import AortaFlowParameters, AortaProcessFlow
from monai_physio.process_flow_boundaries import ProcessFlowBoundaries, Windkessel

BEATS = 3
FRAMES_PER_BEAT = 33
STROKE_ML = 36.0


def ejection_runs(interval_fluxes: np.ndarray) -> int:
    """Return the number of periodic runs of positive flux."""
    ejecting = np.asarray(interval_fluxes) > 0
    return int(np.count_nonzero(ejecting & ~np.roll(ejecting, 1)))


def lv_volume_curve(noise_ml: float = 0.0) -> np.ndarray:
    """Return three synthetic beats of LV volume in mL, 33 frames each.

    Each beat ejects 36 mL over frames 0-10, refills over frames 10-20 and
    stays at 120 mL over frames 20-32, where ``noise_ml`` uniform noise is
    added to frames 21-31.
    """
    rng = np.random.default_rng(7)
    beat = np.concatenate(
        [
            np.linspace(120.0, 120.0 - STROKE_ML, 11),
            np.linspace(120.0 - STROKE_ML, 120.0, 11)[1:],
            np.full(12, 120.0),
        ]
    )
    beats = []
    for _ in range(BEATS):
        noisy = beat.copy()
        noisy[21:32] += rng.uniform(-noise_ml, noise_ml, 11)
        beats.append(noisy)
    return np.concatenate(beats)


def test_lv_ejection_inflow_clean_curve() -> None:
    """Every ejection carries the stroke volume and filling carries nothing."""
    interval_s = 0.03
    flux = AortaProcessFlow.lv_ejection_inflow(lv_volume_curve(), interval_s)
    assert flux.shape == (BEATS * FRAMES_PER_BEAT,)
    assert np.all(flux >= 0)
    assert ejection_runs(flux) == BEATS
    per_beat_ml = flux.reshape(BEATS, -1).sum(axis=1) * interval_s * 1e6
    np.testing.assert_allclose(per_beat_ml, STROKE_ML, rtol=1e-12)
    assert np.all(flux.reshape(BEATS, -1)[:, 10:] == 0)


def test_lv_ejection_inflow_discards_noise_ejections() -> None:
    """Sub-0.5 mL noise losses during diastasis are not counted as ejections."""
    volume = lv_volume_curve(noise_ml=0.25)
    unfiltered = AortaProcessFlow.lv_ejection_inflow(
        volume, 0.03, minimum_ejection_fraction=0.0
    )
    assert ejection_runs(unfiltered) > BEATS
    flux = AortaProcessFlow.lv_ejection_inflow(volume, 0.03)
    assert ejection_runs(flux) == BEATS
    # The clean frames bracketing diastasis isolate every noise loss.
    np.testing.assert_array_equal(
        flux, AortaProcessFlow.lv_ejection_inflow(lv_volume_curve(), 0.03)
    )


def test_inlet_flow_preserves_stroke_volume_and_periodicity() -> None:
    """The smoothed inflow integrates to the stroke volume of every beat."""
    flow_parameters = AortaFlowParameters()
    flux, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    beat_s = FRAMES_PER_BEAT * interval_s
    # Beat windows start in diastasis, many smoothing widths from ejection.
    start_s = 26 * interval_s
    for beat in range(BEATS):
        times = np.linspace(0.0, beat_s, 20001) + start_s + beat * beat_s
        flow, _ = ProcessFlowBoundaries.inlet_flow(
            times, flux, interval_s, flow_parameters.inflow_smoothing_s
        )
        assert flow.min() >= 0.0
        volume_ml = simpson(flow, x=times) * 1e6
        assert volume_ml == pytest.approx(STROKE_ML, rel=1e-6)
    times = np.linspace(0.0, BEATS * beat_s, 1001)
    flow, derivative = ProcessFlowBoundaries.inlet_flow(
        times, flux, interval_s, flow_parameters.inflow_smoothing_s
    )
    shifted, shifted_derivative = ProcessFlowBoundaries.inlet_flow(
        times + BEATS * beat_s, flux, interval_s, flow_parameters.inflow_smoothing_s
    )
    np.testing.assert_allclose(shifted, flow, atol=1e-12 * flow.max())
    np.testing.assert_allclose(
        shifted_derivative, derivative, atol=1e-9 * np.abs(derivative).max()
    )


def test_lv_volumes_ml_uses_spacing_with_rotated_direction() -> None:
    """LV voxels of a 12-voxel synthetic labelmap times the voxel volume."""
    spacing = (0.5, 0.8, 1.25)
    angle = np.deg2rad(30.0)
    direction = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, -1.0],
        ]
    )
    labelmaps = []
    counts = []
    for frame in range(3):
        array = np.zeros((12, 12, 12), dtype=np.uint8)
        array[2 : 6 + frame, 3:8, 4:9] = 1
        array[8:10, 3:5, 4:6] = 2
        array[0, 0, :] = 3
        counts.append((4 + frame) * 5 * 5 + 2 * 2 * 2)
        labelmap = itk.image_from_array(array)
        labelmap.SetSpacing(spacing)
        labelmap.SetDirection(itk.matrix_from_array(direction))
        labelmap.SetOrigin((10.0, -4.0, 2.5))
        labelmaps.append(labelmap)
    volumes = AortaProcessFlow.lv_volumes_ml(labelmaps, [1, 2])
    voxel_ml = 0.5 * 0.8 * 1.25 / 1000.0
    np.testing.assert_allclose(volumes, np.asarray(counts) * voxel_ml, rtol=1e-12)


def parallel_totals(
    flow_parameters: AortaFlowParameters, names: list[str]
) -> tuple[float, float]:
    """Return the parallel resistance and summed compliance of the outlets."""
    windkessels = AortaProcessFlow().windkessels(flow_parameters, names)
    assert list(windkessels) == names
    conductance = sum(
        1.0 / (w.proximal_resistance + w.distal_resistance)
        for w in windkessels.values()
    )
    for w in windkessels.values():
        resistance = w.proximal_resistance + w.distal_resistance
        assert w.proximal_resistance == pytest.approx(
            flow_parameters.proximal_fraction * resistance
        )
        assert w.pressure == pytest.approx(80.0 * ProcessFlowBoundaries.MMHG_PA)
    return 1.0 / conductance, sum(w.compliance for w in windkessels.values())


@pytest.mark.parametrize(
    "names",
    [
        ["distal", "bct", "lsa", "lcca"],
        ["distal", "bct", "lsa"],
        ["lcca", "distal"],
        ["bct"],
    ],
)
@pytest.mark.parametrize(
    "flow_parameters",
    [
        AortaFlowParameters(),
        AortaFlowParameters(
            total_resistance_pa_s_m3=3.55e8, total_compliance_m3_pa=2.2e-9
        ),
    ],
)
def test_windkessels_reproduce_totals(
    flow_parameters: AortaFlowParameters, names: list[str]
) -> None:
    """Renormalized fractions keep the total resistance and compliance."""
    resistance, compliance = parallel_totals(flow_parameters, names)
    assert resistance == pytest.approx(flow_parameters.total_resistance_pa_s_m3)
    assert compliance == pytest.approx(flow_parameters.total_compliance_m3_pa)


def test_windkessels_split_by_flow_fraction() -> None:
    """An outlet's resistance scales with the inverse of its renormalized share."""
    flow_parameters = AortaFlowParameters()
    windkessels = AortaProcessFlow().windkessels(flow_parameters, ["distal", "bct"])
    distal = windkessels["distal"]
    resistance = distal.proximal_resistance + distal.distal_resistance
    assert resistance == pytest.approx(3.33e8 * 0.87 / 0.70)
    assert distal.compliance == pytest.approx(6.8e-9 * 0.70 / 0.87)


def test_windkessels_reject_unknown_outlets() -> None:
    """Unknown outlet names are reported by name."""
    with pytest.raises(ValueError, match="'renal'"):
        AortaProcessFlow().windkessels(AortaFlowParameters(), ["distal", "renal"])


def test_lv_inflow_retimes_to_the_heart_rate() -> None:
    """Three 33-frame beats at 60 bpm give 1/33 s intervals and 36 mL beats."""
    flow_parameters = AortaFlowParameters()
    flux, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    assert interval_s == pytest.approx(1.0 / FRAMES_PER_BEAT)
    np.testing.assert_array_equal(
        flux, AortaProcessFlow.lv_ejection_inflow(lv_volume_curve(), interval_s)
    )
    assert flux.sum() * interval_s * 1e6 == pytest.approx(BEATS * STROKE_ML)
    with pytest.raises(ValueError, match="no ejection"):
        AortaProcessFlow.lv_inflow(np.full(10, 120.0), flow_parameters.heart_rate_bpm)


@pytest.mark.parametrize(
    "volume",
    [
        # A systolic plateau splits the ejection into two runs of loss.
        [120, 105, 90, 90, 75, 60, 75, 90, 105, 120, 120, 120],
        # So does a 2 mL rebound, under a tenth of the 60 mL range.
        [120, 105, 90, 92, 75, 60, 75, 90, 105, 120, 120, 120],
    ],
)
def test_lv_inflow_counts_a_split_ejection_as_one_beat(volume: list[float]) -> None:
    """Twelve frames of one beat at 60 bpm are 1/12 s each, not 1/6 s."""
    volume_ml = np.asarray(volume, dtype=np.float64)
    assert ejection_runs(AortaProcessFlow.lv_ejection_inflow(volume_ml, 1.0)) == 2
    assert AortaProcessFlow._beat_count(volume_ml) == 1
    flux, interval_s = AortaProcessFlow.lv_inflow(volume_ml, 60.0)
    assert interval_s == pytest.approx(1.0 / 12)
    # Every frame's loss, including the rebound's refill, leaves as inflow.
    assert flux.sum() * interval_s * 1e6 == pytest.approx(
        float(np.maximum(volume_ml - np.roll(volume_ml, -1), 0).sum())
    )


def test_lv_ejection_inflow_keeps_small_losses_between_plateaus() -> None:
    """Losses under the noise threshold count when plateaus join them to systole."""
    # 5 mL losses, under a tenth of the 60 mL range, lead and end the ejection.
    volume_ml = np.array([120, 115, 115, 100, 80, 65, 65, 60, 80, 100, 120, 120.0])
    flux = AortaProcessFlow.lv_ejection_inflow(volume_ml, 1.0)
    assert flux.sum() * 1e6 == pytest.approx(60.0)


@pytest.mark.parametrize(
    ("volume", "pause"),
    [
        ([120, 105, 90, 90, 75, 60, 75, 90, 105, 120, 120, 120], 2),
        ([120, 105, 90, 92, 75, 60, 75, 90, 105, 120, 120, 120], 2),
    ],
)
@pytest.mark.parametrize("shift", range(12))
def test_beat_start_lies_in_the_filling_gap_of_every_rotation(
    volume: list[float], pause: int, shift: int
) -> None:
    """Whichever frame a split ejection's series starts at, it is one beat.

    Interval *pause* of the unrotated series is the plateau or rebound; the
    beat start must fall in the filling gap, never there, and the one beat
    window from it must hold the whole ejection.
    """
    volume_ml = np.roll(np.asarray(volume, dtype=np.float64), -shift)
    flux = AortaProcessFlow.lv_ejection_inflow(volume_ml, 1.0)
    assert AortaProcessFlow._beat_count(volume_ml) == 1
    start = AortaProcessFlow.beat_start_s(flux, 1.0)
    count = len(volume_ml)
    # Interval positions within the beat window that starts at start.
    position = (np.arange(count) + 0.5 - start) % count
    ejecting = flux > 0
    window = position[ejecting].min(), position[ejecting].max()
    assert window[0] > 0.5 and window[1] < count - 0.5
    assert window[0] < position[(pause - shift) % count] < window[1]


def test_beat_start_of_an_inflow_with_a_positive_baseline() -> None:
    """A measured inflow that stays positive starts in its diastolic baseline.

    Interval 0 is the lowest flux, so the ejection is intervals 1-3 and the
    beat starts in the middle of the two baseline intervals 4 and 0.
    """
    flux = np.array([1e-6, 2e-5, 5e-5, 2e-5, 2e-6])
    assert AortaProcessFlow.beat_start_s(flux, 0.1) == pytest.approx(0.0)
    onsets, gaps = AortaProcessFlow._beat_onsets(flux)
    np.testing.assert_array_equal(onsets, [1])
    np.testing.assert_array_equal(gaps, [2])
    with pytest.raises(ValueError, match="no ejection"):
        AortaProcessFlow.beat_start_s(np.full(4, 1e-5), 0.1)


def test_beat_count_keeps_beats_separated_by_filling() -> None:
    """Three synthetic beats, with or without diastasis noise, are three."""
    assert AortaProcessFlow._beat_count(lv_volume_curve()) == BEATS
    assert AortaProcessFlow._beat_count(lv_volume_curve(noise_ml=0.25)) == BEATS


def whole_body_pressure(
    flow_parameters: AortaFlowParameters,
    flux: np.ndarray,
    interval_s: float,
    dt_s: float,
) -> tuple[np.ndarray, float]:
    """Step the whole-body Windkessel over one inflow period from beat start.

    Returns the outlet pressure in mmHg and the final capacitor pressure in Pa.
    """
    steps = round(len(flux) * interval_s / dt_s)
    times = (
        AortaProcessFlow.beat_start_s(flux, interval_s) + np.arange(1, steps + 1) * dt_s
    )
    flow = ProcessFlowBoundaries.inlet_flow(
        times, flux, interval_s, flow_parameters.inflow_smoothing_s
    )[0]
    windkessel = Windkessel.from_total(
        1.0,
        flow_parameters.total_resistance_pa_s_m3,
        flow_parameters.total_compliance_m3_pa,
        flow_parameters.proximal_fraction,
        flow_parameters.initial_pressure_pa,
    )
    pressure = [windkessel.advance(float(q), dt_s) for q in flow]
    return np.asarray(pressure) / ProcessFlowBoundaries.MMHG_PA, windkessel.pressure


@pytest.mark.parametrize("dt_s", [0.001, 0.005])
def test_calibrated_reproduces_input_pressures(dt_s: float) -> None:
    """The calibrated 0D model has the input extremes and is periodic."""
    flow_parameters = AortaFlowParameters(
        systolic_pressure_mmhg=124.0, diastolic_pressure_mmhg=82.0
    )
    flux, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    calibrated = AortaProcessFlow().calibrated(flow_parameters, flux, interval_s, dt_s)
    pressure, end_pa = whole_body_pressure(calibrated, flux, interval_s, dt_s)
    assert pressure.max() == pytest.approx(124.0, abs=0.1)
    assert pressure.min() == pytest.approx(82.0, abs=0.1)
    # The mean is R times the mean inflow, not the one-third rule's estimate.
    assert pressure.mean() == pytest.approx(
        calibrated.total_resistance_pa_s_m3
        * flux.mean()
        / ProcessFlowBoundaries.MMHG_PA,
        abs=0.1,
    )
    assert end_pa / ProcessFlowBoundaries.MMHG_PA == pytest.approx(
        calibrated.initial_pressure_pa / ProcessFlowBoundaries.MMHG_PA, abs=1e-6
    )
    # Only the outlet totals and the initial pressure change, on a copy.
    assert flow_parameters.total_resistance_pa_s_m3 == 3.33e8
    assert calibrated.systolic_pressure_mmhg == 124.0
    assert calibrated.proximal_fraction == flow_parameters.proximal_fraction
    assert calibrated.flow_fractions == flow_parameters.flow_fractions


def test_calibrated_scales_with_the_inflow() -> None:
    """Half the inflow needs twice the resistance and half the compliance."""
    flow_parameters = AortaFlowParameters()
    flux, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    full = AortaProcessFlow().calibrated(flow_parameters, flux, interval_s)
    half = AortaProcessFlow().calibrated(flow_parameters, 0.5 * flux, interval_s)
    assert half.total_resistance_pa_s_m3 == pytest.approx(
        2.0 * full.total_resistance_pa_s_m3, rel=1e-6
    )
    assert half.total_compliance_m3_pa == pytest.approx(
        0.5 * full.total_compliance_m3_pa, rel=1e-6
    )
    assert half.initial_pressure_pa == pytest.approx(full.initial_pressure_pa)


@pytest.mark.parametrize("compliance_m3_pa", [2e-9, 3e-7, 1e-6])
def test_calibrated_recovers_a_high_resistance_model(compliance_m3_pa: float) -> None:
    """Pressures generated with R = 1.2e9 Pa s/m^3 fit back to that model.

    With the larger compliances the proximal resistance carries most of the
    pulse, the clinical-mean seed resistance is about 10% high, and no
    compliance at the seed gives the pulse; the fit then starts from other
    resistances.
    """
    flux, interval_s = AortaProcessFlow.lv_inflow(lv_volume_curve(), 60.0)
    flow_tools = AortaProcessFlow()
    truth = AortaFlowParameters(
        total_resistance_pa_s_m3=1.2e9, total_compliance_m3_pa=compliance_m3_pa
    )
    steps = round(len(flux) * interval_s / 0.001)
    times = (
        AortaProcessFlow.beat_start_s(flux, interval_s)
        + np.arange(1, steps + 1) * len(flux) * interval_s / steps
    )
    flow = ProcessFlowBoundaries.inlet_flow(
        times, flux, interval_s, truth.inflow_smoothing_s
    )[0]
    pressure = (
        flow_tools._periodic_pressure(truth, flow, len(flux) * interval_s / steps)[0]
        / ProcessFlowBoundaries.MMHG_PA
    )
    target = AortaFlowParameters(
        systolic_pressure_mmhg=float(pressure.max()),
        diastolic_pressure_mmhg=float(pressure.min()),
    )
    fit = flow_tools.calibrated(target, flux, interval_s)
    assert fit.total_resistance_pa_s_m3 == pytest.approx(1.2e9, rel=1e-4)
    assert fit.total_compliance_m3_pa == pytest.approx(compliance_m3_pa, rel=1e-3)


def test_calibrated_rejects_unreachable_inputs() -> None:
    """Unordered pressures and unreachable pressures are errors."""
    flux, interval_s = AortaProcessFlow.lv_inflow(lv_volume_curve(), 60.0)
    flow_tools = AortaProcessFlow()
    with pytest.raises(ValueError, match="diastolic < systolic"):
        flow_tools.calibrated(
            AortaFlowParameters(
                systolic_pressure_mmhg=80.0, diastolic_pressure_mmhg=120.0
            ),
            flux,
            interval_s,
        )
    # Half the resistance proximal gives far more than a 2 mmHg pulse.
    with pytest.raises(ValueError, match="No outlet resistance"):
        flow_tools.calibrated(
            AortaFlowParameters(
                systolic_pressure_mmhg=92.0,
                diastolic_pressure_mmhg=90.0,
                proximal_fraction=0.5,
            ),
            flux,
            interval_s,
        )


def test_calibrated_with_wall_compliance() -> None:
    """With a wall in front, the replayed 0D model has the input pressures.

    The replay solves each backward-Euler step of ``C_w dP/dt = Q_in - Q``,
    ``P = R_p Q + P_d`` and ``C dP_d/dt = Q - P_d / R_d`` as one linear
    system, over 30 periods from the calibrated capacitor pressure; the
    last period's extremes are the input pressures within 0.1 mmHg.
    """
    flow_parameters = AortaFlowParameters(
        systolic_pressure_mmhg=124.0, diastolic_pressure_mmhg=82.0
    )
    flux, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    dt_s = 0.0025
    rigid = AortaProcessFlow().calibrated(flow_parameters, flux, interval_s, dt_s)
    wall_c = 0.3 * rigid.total_compliance_m3_pa
    elastic = AortaProcessFlow().calibrated(
        flow_parameters, flux, interval_s, dt_s, wall_compliance_m3_pa=wall_c
    )
    # The wall in front stores more of the stroke than its share of the
    # rigid total, so the outlets need less than the rest.
    assert elastic.total_compliance_m3_pa < rigid.total_compliance_m3_pa - wall_c
    assert AortaProcessFlow().calibrated(
        flow_parameters, flux, interval_s, dt_s, wall_compliance_m3_pa=1e-18
    ).total_compliance_m3_pa == pytest.approx(rigid.total_compliance_m3_pa, rel=1e-6)

    period_s = len(flux) * interval_s
    steps = round(period_s / dt_s)
    dt_s = period_s / steps
    times = (
        AortaProcessFlow.beat_start_s(flux, interval_s)
        + np.arange(1, 30 * steps + 1) * dt_s
    )
    inflow = ProcessFlowBoundaries.inlet_flow(
        times, flux, interval_s, flow_parameters.inflow_smoothing_s
    )[0]
    proximal = elastic.proximal_fraction * elastic.total_resistance_pa_s_m3
    distal = elastic.total_resistance_pa_s_m3 - proximal
    compliance = elastic.total_compliance_m3_pa
    root = distal_pa = elastic.initial_pressure_pa
    pressure = []
    for q_in in inflow:
        # Unknowns (P, P_d, Q).
        matrix = np.array(
            [
                [wall_c / dt_s, 0.0, 1.0],
                [1.0, -1.0, -proximal],
                [0.0, compliance / dt_s + 1.0 / distal, -1.0],
            ]
        )
        rhs = np.array(
            [wall_c / dt_s * root + q_in, 0.0, compliance / dt_s * distal_pa]
        )
        root, distal_pa, _ = np.linalg.solve(matrix, rhs)
        pressure.append(root)
    last = np.asarray(pressure[-steps:]) / ProcessFlowBoundaries.MMHG_PA
    assert last.max() == pytest.approx(124.0, abs=0.1)
    assert last.min() == pytest.approx(82.0, abs=0.1)


def substepped_root_pressure(
    flow_parameters: AortaFlowParameters,
    flux: np.ndarray,
    interval_s: float,
    dt_s: float,
    substeps: int,
    wall_c: float,
    periods: int = 30,
) -> np.ndarray:
    """Replay the 0D model as the lattice steps its outlets; return mmHg.

    Each *dt_s* step is *substeps* backward-Euler steps of the root pressure
    ``P``, capacitor pressure ``P_d`` and outflow ``Q`` (solved together, as
    in :func:`test_calibrated_with_wall_compliance`), with the inflow ramped
    linearly between its values at the *dt_s* steps.  Returns the root
    pressure at the end of each *dt_s* step of the last of *periods* periods.
    """
    period_s = len(flux) * interval_s
    steps = round(period_s / dt_s)
    dt_s = period_s / steps
    times = (
        AortaProcessFlow.beat_start_s(flux, interval_s)
        + np.arange(periods * steps + 1) * dt_s
    )
    samples = ProcessFlowBoundaries.inlet_flow(
        times, flux, interval_s, flow_parameters.inflow_smoothing_s
    )[0]
    proximal = (
        flow_parameters.proximal_fraction * flow_parameters.total_resistance_pa_s_m3
    )
    distal = flow_parameters.total_resistance_pa_s_m3 - proximal
    compliance = flow_parameters.total_compliance_m3_pa
    fine_s = dt_s / substeps
    matrix = np.array(
        [
            [wall_c / fine_s, 0.0, 1.0],
            [1.0, -1.0, -proximal],
            [0.0, compliance / fine_s + 1.0 / distal, -1.0],
        ]
    )
    root = distal_pa = flow_parameters.initial_pressure_pa
    pressure: list[float] = []
    for previous, current in itertools.pairwise(samples):
        for weight in np.arange(1, substeps + 1) / substeps:
            q_in = (1 - weight) * previous + weight * current
            rhs = np.array(
                [wall_c / fine_s * root + q_in, 0.0, compliance / fine_s * distal_pa]
            )
            root, distal_pa, _ = np.linalg.solve(matrix, rhs)
        pressure.append(float(root))
    last: np.ndarray = np.asarray(pressure[-steps:]) / ProcessFlowBoundaries.MMHG_PA
    return last


@pytest.mark.parametrize("wall_c", [0.0, 3e-10])
def test_calibrated_steps_the_outlets_like_the_lattice(wall_c: float) -> None:
    """With *substeps*, the fit holds for outlets stepped every lattice step.

    WarpFlowLB advances its Windkessels every lattice step, with the inflow
    ramped between the series samples.  Calibrated at a 50 ms step of 40
    substeps, a replay so stepped has the input extremes at the 50 ms
    samples; calibrated without substeps, it misses them.  With one substep
    the model is the plain backward-Euler one.
    """
    flow_parameters = AortaFlowParameters(
        systolic_pressure_mmhg=124.0, diastolic_pressure_mmhg=82.0
    )
    flux, interval_s = AortaProcessFlow.lv_inflow(
        lv_volume_curve(), flow_parameters.heart_rate_bpm
    )
    dt_s, substeps = 0.05, 40
    flow_tools = AortaProcessFlow()
    fit = flow_tools.calibrated(
        flow_parameters, flux, interval_s, dt_s, wall_c, substeps=substeps
    )
    replay = substepped_root_pressure(fit, flux, interval_s, dt_s, substeps, wall_c)
    assert replay.max() == pytest.approx(124.0, abs=0.05)
    assert replay.min() == pytest.approx(82.0, abs=0.05)

    coarse = flow_tools.calibrated(flow_parameters, flux, interval_s, dt_s, wall_c)
    replay = substepped_root_pressure(coarse, flux, interval_s, dt_s, substeps, wall_c)
    assert abs(replay.max() - 124.0) > 0.3

    single = substepped_root_pressure(coarse, flux, interval_s, dt_s, 1, wall_c)
    assert single.max() == pytest.approx(124.0, abs=0.05)
    assert single.min() == pytest.approx(82.0, abs=0.05)
    with pytest.raises(ValueError, match="substeps"):
        flow_tools.calibrated(flow_parameters, flux, interval_s, substeps=0)
