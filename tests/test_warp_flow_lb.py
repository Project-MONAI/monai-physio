"""Analytic straight-tube checks of the Warp lattice-Boltzmann solver WarpFlowLB."""

from typing import Any

import numpy as np
import pytest
import pyvista as pv
import warp as wp
from scipy.spatial.transform import Rotation
from scipy.special import jv

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.warp_flow_lb import WarpFlowLB

RADIUS, LENGTH, VISCOSITY = 0.002, 0.024, 0.04


def tube_surface() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed 128-sided tube surface along z: wall 0, inlet 1 (z = 0), outlet 2."""
    surface = (
        pv.Cylinder(
            center=(0, 0, LENGTH / 2),
            direction=(0, 0, 1),
            radius=RADIUS,
            height=LENGTH,
            resolution=128,
            capping=True,
        )
        .triangulate()
        .clean()
        .compute_normals(auto_orient_normals=True, point_normals=False)
    )
    points = np.asarray(surface.points, dtype=np.float64)
    faces = np.asarray(surface.regular_faces)
    z = points[faces].mean(axis=1)[:, 2]
    regions = np.zeros(len(faces), dtype=np.int64)
    # The float32 surface points lie within 1e-6 m of the caps.
    regions[np.abs(z) < 1e-6] = 1
    regions[np.abs(z - LENGTH) < 1e-6] = 2
    return points, faces, regions


def tube_solver(
    outlet: Windkessel, *, spacing: float, sound_speed: float, **options: Any
) -> WarpFlowLB:
    """WarpFlowLB in the tube with *outlet* at z = LENGTH and no eddy viscosity."""
    points, faces, regions = tube_surface()
    return WarpFlowLB(
        points,
        faces,
        regions,
        inlet_region=1,
        outlets={2: outlet},
        spacing=spacing,
        sound_speed=sound_speed,
        smagorinsky=0.0,
        **options,
    )


def middle_section(solver: WarpFlowLB) -> np.ndarray:
    """Return which nodes lie in the lattice plane nearest the tube middle."""
    z = solver.node_points[:, 2]
    return np.asarray(np.abs(z - z[np.argmin(np.abs(z - LENGTH / 2))]) < 1e-9)


def poiseuille(spacing: float, sound_speed: float) -> dict[str, float]:
    """Run 0.6 s of viscous tube flow (Re about 1) against a resistance.

    Returns the relative errors of the mid-tube velocity profile and of the
    pressure gradient, the outflow over the inflow and the last residual.
    """
    flow = 0.01 * np.pi * RADIUS**2
    solver = tube_solver(
        Windkessel(1e9, 0.0, 1.0, 0.0),
        spacing=spacing,
        sound_speed=sound_speed,
        dt=0.01,
        viscosity=VISCOSITY,
    )
    try:
        for _ in range(60):
            step = solver.step(flow)
    finally:
        solver.close()
    points, velocity = solver.node_points, solver.velocity()
    middle = middle_section(solver)
    radial = np.sum(points[middle, :2] ** 2, axis=1)
    expected = 2 * flow / (np.pi * RADIUS**2) * (1 - radial / RADIUS**2)
    profile = np.linalg.norm(velocity[middle, 2] - expected) / np.linalg.norm(expected)
    bulk = (points[:, 2] > LENGTH / 4) & (points[:, 2] < 3 * LENGTH / 4)
    gradient = -np.polyfit(points[bulk, 2], solver.pressure()[bulk], 1)[0]
    analytic = 8 * VISCOSITY * flow / (np.pi * RADIUS**4)
    return {
        "profile": float(profile),
        "gradient": float(abs(gradient / analytic - 1)),
        "balance": step["flows_m3_s"][2] / -step["flows_m3_s"][1],
        "residual": step["residual"],
    }


@pytest.mark.requires_gpu
def test_poiseuille_tube() -> None:
    """Steady tube flow at ten nodes per radius matches Poiseuille's solution.

    The inlet carries exactly the prescribed flow and the lattice conserves
    mass, so the outflow equals the inflow once the flow is steady.
    """
    errors = poiseuille(RADIUS / 10, 3.0)
    assert errors["profile"] < 0.01
    assert errors["gradient"] < 0.01
    assert errors["balance"] == pytest.approx(1.0, abs=1e-4)
    assert errors["residual"] < 1e-4


@pytest.mark.requires_gpu
def test_poiseuille_converges_at_second_order() -> None:
    """Halving the spacing at fixed relaxation time cuts the error about 4x."""
    coarse = poiseuille(RADIUS / 5, 1.5)["profile"]
    fine = poiseuille(RADIUS / 10, 3.0)["profile"]
    assert coarse / fine > 3.0


@pytest.mark.requires_gpu
def test_solver_at_rest_stays_at_rest() -> None:
    """No inflow leaves the fluid at rest at the outlet pressure."""
    solver = tube_solver(
        Windkessel(1e8, 1e9, 1e30, 1000.0), spacing=RADIUS / 5, sound_speed=3.0, dt=0.01
    )
    try:
        for _ in range(5):
            step = solver.step(0.0)
    finally:
        solver.close()
    assert np.abs(solver.velocity()).max() < 1e-9
    assert np.abs(solver.pressure() - 1000.0).max() < 1e-3
    assert step["pressures_pa"][2] == pytest.approx(1000.0, abs=1e-3)
    assert abs(step["flows_m3_s"][2]) < 1e-15


@pytest.mark.requires_gpu
def test_blood_draining_from_oblique_tube_stays_quiet() -> None:
    """Blood draining slowly from a tilted 6 mm tube grows no wall currents.

    At 0.5 mm and 20 m/s, tau is 1/2 + 6.5e-4. Regularized collision with
    interpolated walls grew spurious currents above 0.3 m/s here within
    0.3 s; the outflow speed is about 1e-4 m/s.
    """
    points, faces, regions = tube_surface()
    rotation = Rotation.from_rotvec([0.4, 0.3, 0.1])
    solver = WarpFlowLB(
        rotation.apply(3 * points),
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e7, 1e9, 1e-8, 1e4)},
        dt=0.001,
        spacing=5e-4,
        sound_speed=20.0,
    )
    try:
        for _ in range(300):
            solver.step(0.0)
    finally:
        solver.close()
    assert solver.tau - 0.5 < 1e-3
    assert np.linalg.norm(solver.velocity(), axis=1).max() < 1e-3


@pytest.mark.requires_gpu
def test_windkessel_outlet_matches_lumped_model() -> None:
    """Pulsatile flow into an oblique tube's RCR outlet matches the 0D model.

    The 0D model is the Windkessel fed through the lattice's artificial
    compliance ``V / (rho c^2)`` (3 % of the Windkessel's); the tube's
    resistance is under 1 % of the proximal one. After four 0.5 s cycles the
    outlet pressure is within 0.5 % (relative L2) and periodic within 0.1 %.
    """
    proximal, distal, compliance, period, steps = 1e9, 2e9, 1e-10, 0.5, 100
    dt = period / steps

    def inflow(time: float) -> float:
        return float(5e-6 * (1 + 0.5 * np.sin(2 * np.pi * time / period)))

    points, faces, regions = tube_surface()
    solver = WarpFlowLB(
        Rotation.from_rotvec([0.4, 0.3, 0.1]).apply(points),
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(proximal, distal, compliance, 1e4)},
        dt=dt,
        spacing=RADIUS / 5,
        sound_speed=10.0,
    )
    try:
        results = [solver.step(inflow((k + 1) * dt)) for k in range(5 * steps)]
    finally:
        solver.close()
    pressure = np.array([step["pressures_pa"][2] for step in results])
    lattice = solver.n * solver.spacing**3 / (solver.density * solver.sound_speed**2)
    # Forward Euler at dt / 200 of tube and capacitor pressures.
    tube = capacitor = 1e4
    expected = []
    fine = dt / 200
    for k in range(5 * steps):
        for j in range(200):
            outflow = (tube - capacitor) / proximal
            tube += fine * (inflow(k * dt + (j + 1) * fine) - outflow) / lattice
            capacitor += fine * (outflow - capacitor / distal) / compliance
        expected.append(tube)
    last = slice(-steps, None)
    reference = np.asarray(expected[last])
    error = np.linalg.norm(pressure[last] - reference) / np.linalg.norm(reference)
    assert error < 0.005
    drift = np.abs(pressure[last] - pressure[-2 * steps : -steps]).max()
    assert drift < 1e-3 * pressure[last].mean()
    assert max(step["residual"] for step in results) < 1e-4


@pytest.mark.requires_gpu
def test_pulsatile_velocity_repeats_from_beat_to_beat() -> None:
    """With ten nodes per radius the whole velocity field is periodic.

    The third 0.5 s cycle is within 0.1 % (relative L2) of the second at
    four phases. Two relaxation times at every node, instead of only beside
    the wall, gave changes of about 40 %.
    """
    period, steps = 0.5, 100
    points, faces, regions = tube_surface()
    solver = WarpFlowLB(
        Rotation.from_rotvec([0.4, 0.3, 0.1]).apply(points),
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e9, 2e9, 1e-10, 1e4)},
        dt=period / steps,
        spacing=RADIUS / 10,
        sound_speed=10.0,
    )
    fields = []
    try:
        for k in range(3 * steps):
            solver.step(5e-6 * (1 + 0.5 * np.sin(2 * np.pi * (k + 1) / steps)))
            if k >= steps and k % 25 == 24:
                fields.append(solver.velocity())
    finally:
        solver.close()
    for before, after in zip(fields[:4], fields[4:]):
        assert np.linalg.norm(after - before) < 1e-3 * np.linalg.norm(after)


@pytest.mark.requires_gpu
def test_oblique_tube_carries_the_prescribed_flow() -> None:
    """A tilted inlet delivers its flow and the profile is Poiseuille's.

    The outflow and the flow through the middle half of the tube equal the
    inflow within 1e-3 and the profile there is within 1 %.
    """
    rotation = Rotation.from_rotvec([0.4, 0.3, 0.1])
    points, faces, regions = tube_surface()
    flow = 0.01 * np.pi * RADIUS**2
    solver = WarpFlowLB(
        rotation.apply(points),
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e9, 0.0, 1.0, 0.0)},
        dt=0.01,
        spacing=RADIUS / 10,
        sound_speed=3.0,
        viscosity=VISCOSITY,
        smagorinsky=0.0,
    )
    try:
        for _ in range(60):
            step = solver.step(flow)
    finally:
        solver.close()
    axis = rotation.apply([0.0, 0.0, 1.0])
    along = solver.node_points @ axis
    middle = np.abs(along - LENGTH / 2) < LENGTH / 4
    speed = solver.velocity()[middle] @ axis
    through = speed.sum() * solver.spacing**3 / (LENGTH / 2)
    radial = np.sum((solver.node_points - np.outer(along, axis))[middle] ** 2, axis=1)
    expected = 2 * flow / (np.pi * RADIUS**2) * (1 - radial / RADIUS**2)
    assert step["flows_m3_s"][2] == pytest.approx(flow, rel=1e-3)
    assert through == pytest.approx(flow, rel=1e-3)
    assert np.linalg.norm(speed - expected) / np.linalg.norm(expected) < 0.01


@pytest.mark.requires_gpu
@pytest.mark.parametrize(("margin", "expected_error"), [(0.0, 0.03), (1e-3, 0.074)])
def test_coarse_oblique_tube_at_blood_viscosity(
    margin: float, expected_error: float
) -> None:
    """Five nodes per radius resolve blood's profile within 4 % in the L2 norm.

    With ``tau`` at 1/2 + 8e-4, BGK at the wall nodes misplaces the wall and
    gives 7.4 %. A lattice with a ``margin``, whose wall can move, uses it to
    keep the coupling to the wall fast.
    """
    rotation = Rotation.from_rotvec([0.4, 0.3, 0.1])
    points, faces, regions = tube_surface()
    flow = 0.05 * np.pi * RADIUS**2
    solver = WarpFlowLB(
        rotation.apply(points),
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e8, 0.0, 1.0, 0.0)},
        dt=0.01,
        spacing=RADIUS / 5,
        sound_speed=20.0,
        smagorinsky=0.0,
        margin=margin,
    )
    try:
        for _ in range(120):
            solver.step(flow)
    finally:
        solver.close()
    axis = rotation.apply([0.0, 0.0, 1.0])
    along = solver.node_points @ axis
    middle = (along > 0.5 * LENGTH) & (along < 0.8 * LENGTH)
    middle &= solver.fluid_nodes()
    speed = solver.velocity()[middle] @ axis
    radial = np.sum((solver.node_points - np.outer(along, axis))[middle] ** 2, axis=1)
    expected = 2 * flow / (np.pi * RADIUS**2) * (1 - radial / RADIUS**2)
    error = np.linalg.norm(speed - expected) / np.linalg.norm(expected)
    assert error == pytest.approx(expected_error, abs=0.01)


@pytest.mark.requires_gpu
def test_weighted_pressure_matches_the_field() -> None:
    """The inlet's weighted pressure is the weighted sum of the whole field."""
    solver = tube_solver(
        Windkessel(1e9, 0.0, 1.0, 1000.0),
        spacing=RADIUS / 5,
        sound_speed=3.0,
        dt=0.01,
        viscosity=VISCOSITY,
    )
    try:
        for _ in range(5):
            solver.step(0.01 * np.pi * RADIUS**2)
    finally:
        solver.close()
    weights = solver.port_weights(1)
    nodes = np.flatnonzero(weights)
    pressure = solver.pressure()
    assert np.ptp(pressure) > 1.0
    assert solver.weighted_pressure(nodes, weights[nodes]) == pytest.approx(
        float(weights @ pressure), rel=1e-12
    )


@pytest.mark.requires_gpu
def test_weighted_pressure_is_nan_at_solid_nodes() -> None:
    """A solid node has no pressure, so a sum that includes one is NaN."""
    solver = tube_solver(
        Windkessel(1e9, 0.0, 1.0, 1000.0),
        spacing=RADIUS / 5,
        sound_speed=3.0,
        dt=0.01,
        margin=RADIUS / 5,
    )
    solver.close()
    fluid = solver.fluid_nodes()
    nodes = np.array([np.flatnonzero(fluid)[0], np.flatnonzero(~fluid)[0]])
    weights = np.array([0.5, 0.5])
    assert np.isnan(weights @ solver.pressure()[nodes])
    assert np.isnan(solver.weighted_pressure(nodes, weights))
    assert solver.weighted_pressure(nodes[:1], weights[:1]) == pytest.approx(500.0)


@pytest.mark.requires_gpu
def test_weighted_pressure_indexes_as_numpy_does() -> None:
    """Negative indices, masks and no indices select the same nodes as in the
    field, whatever Warp's current device."""
    solver = tube_solver(
        Windkessel(1e9, 0.0, 1.0, 1000.0),
        spacing=RADIUS / 5,
        sound_speed=3.0,
        dt=0.01,
        viscosity=VISCOSITY,
    )
    try:
        for _ in range(5):
            solver.step(0.01 * np.pi * RADIUS**2)
    finally:
        solver.close()
    pressure = solver.pressure()
    one = np.ones(1)
    assert solver.weighted_pressure(np.array([-1]), one) == pytest.approx(pressure[-1])
    mask = np.arange(solver.n) == 7
    assert solver.weighted_pressure(mask, one) == pytest.approx(pressure[7])
    assert solver.weighted_pressure(np.array([], dtype=int), np.array([])) == 0.0
    with wp.ScopedDevice("cpu"):
        assert solver.weighted_pressure(mask, one) == pytest.approx(pressure[7])
    with pytest.raises(IndexError):
        solver.weighted_pressure(np.array([solver.n]), one)


def test_rejects_unknown_regions_and_memory() -> None:
    """Every region must be a port and the lattice must fit the memory limit."""
    points, faces, regions = tube_surface()
    with pytest.raises(ValueError, match="inlet or an outlet"):
        WarpFlowLB(
            points,
            faces,
            regions,
            inlet_region=1,
            outlets={3: Windkessel(0.0, 0.0, 1.0, 0.0)},
            dt=0.01,
            spacing=RADIUS / 5,
        )
    with pytest.raises(ValueError, match="GB limit"):
        WarpFlowLB(
            points,
            faces,
            regions,
            inlet_region=1,
            outlets={2: Windkessel(0.0, 0.0, 1.0, 0.0)},
            dt=0.01,
            spacing=RADIUS / 5,
            memory_limit_gb=1e-6,
        )


@pytest.mark.requires_gpu
@pytest.mark.parametrize(
    ("alpha", "spacing", "sound_speed"),
    [(4.0, RADIUS / 10, 10.0), (10.0, RADIUS / 20, 20.0)],
)
def test_womersley_tube(alpha: float, spacing: float, sound_speed: float) -> None:
    """Oscillatory tube flow matches Womersley's profile.

    The mid-tube profile's complex amplitude is within 5 % in the L2 norm,
    the mean velocity within 1 % and 2 degrees, and every node where the
    analytic amplitude exceeds a quarter of its peak within 3 degrees; the
    nodes within a spacing of the wall, where the Bouzidi wall position
    error shows, are left out of the phase bound.
    """
    density, viscosity, steps = 1060.0, 0.004, 40
    omega = alpha**2 * viscosity / (density * RADIUS**2)
    period = 2 * np.pi / omega
    # A peak speed of about 0.1 m/s.
    gradient = 0.1 * omega * density
    argument = np.asarray(1j**1.5 * alpha)
    amplitude = (
        np.pi
        * RADIUS**2
        * gradient
        / (1j * omega * density)
        * (1 - 2 * jv(1, argument) / (argument * jv(0, argument)))
    )
    solver = tube_solver(
        Windkessel(0.0, 0.0, 1.0, 0.0),
        spacing=spacing,
        sound_speed=sound_speed,
        dt=period / steps,
        density=density,
        viscosity=viscosity,
    )
    middle = middle_section(solver)
    samples, times = [], []
    try:
        for index in range(4 * steps):
            time = (index + 1) * period / steps
            solver.step(float(np.real(amplitude * np.exp(1j * omega * time))))
            if index >= 3 * steps:
                samples.append(solver.velocity()[middle, 2])
                times.append(time)
    finally:
        solver.close()
    phase = omega * np.asarray(times)
    coefficients = np.linalg.lstsq(
        np.c_[np.cos(phase), np.sin(phase)], np.asarray(samples), rcond=None
    )[0]
    observed = coefficients[0] - 1j * coefficients[1]
    radial = np.linalg.norm(solver.node_points[middle, :2], axis=1)
    reference = (
        gradient
        / (1j * omega * density)
        * (1 - jv(0, argument * radial / RADIUS) / jv(0, argument))
    )
    error = np.linalg.norm(observed - reference) / np.linalg.norm(reference)
    assert error < 0.05
    mean = observed.sum() / reference.sum()
    assert abs(mean) == pytest.approx(1.0, abs=0.01)
    assert abs(np.angle(mean, deg=True)) < 2
    active = (np.abs(reference) > 0.25 * np.abs(reference).max()) & (
        radial < RADIUS - spacing
    )
    assert np.abs(np.angle(observed[active] / reference[active], deg=True)).max() < 3
