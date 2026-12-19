"""Moving-wall and coupled straight-tube checks of WarpFluidStructureLB."""

from typing import Any

import numpy as np
import pytest

from monai_physio.process_flow_boundaries import Windkessel
from monai_physio.process_volumetric_mesh import ProcessVolumetricMesh
from monai_physio.warp_flow_lb import OPPOSITE, VELOCITIES, WEIGHTS, WarpFlowLB
from monai_physio.warp_fluid_structure_lb import WarpFluidStructureLB
from monai_physio.warp_hyperelastic_wall import WarpHyperelasticWall

from .test_warp_flow_ns import outer_faces, require_cudss
from .test_warp_fluid_structure_ns import expected_wave_speed
from .test_warp_hyperelastic_wall import (
    DENSITY,
    LENGTH,
    POISSON,
    RADIUS,
    VISCOSITY,
    YOUNG,
    compact,
    lame_compliance,
    tube_mesh,
    tube_wall,
)

SPACING = 5e-4


def tube_lumen() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the tube mesh points and solid tetrahedra and its lumen surface.

    The lumen surface (points, faces, regions) is closed at z = 0 by the
    inlet (region 1) and at z = LENGTH by the outlet (region 2).
    """
    points, fluid_tets, solid_tets = tube_mesh()
    ids, local = compact(fluid_tets)
    faces = outer_faces(local)
    z = points[ids][faces, 2]
    regions = np.zeros(len(faces), dtype=np.int64)
    regions[np.all(z < 1e-12, axis=1)] = 1
    regions[np.all(z > LENGTH - 1e-12, axis=1)] = 2
    return points, solid_tets, points[ids], faces, regions


def radial(points: np.ndarray) -> np.ndarray:
    """Unit vectors away from the tube axis (zero on it)."""
    direction = np.c_[points[:, :2], np.zeros(len(points))]
    length = np.linalg.norm(direction, axis=1)
    return np.asarray(direction / np.where(length > 0, length, 1.0)[:, None])


@pytest.mark.requires_gpu
def test_bulging_wall_draws_its_volume_through_the_outlet() -> None:
    """A wall bulging by 1.5 lattice spacings draws in its volume change.

    The wall moves out by up to 0.75 mm, in a sine along the tube and a
    smooth ramp in time, past about 7000 lattice nodes that become fluid.
    The outlet inflow matches the lumen volume change to 0.5% over the run
    and its rate to 6% of the peak every step (the lattice's sound takes
    about 2.5 ms, more than a step, to carry the change to the outlet), and
    the lattice mass balance, counting refilled nodes and the moving-wall
    flux, closes to 1e-4.
    """
    _, _, points, faces, regions = tube_lumen()
    dt, steps, amplitude = 0.002, 100, 7.5e-4
    solver = WarpFlowLB(
        points,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e7, 0.0, 1.0, 0.0)},
        dt=dt,
        spacing=SPACING,
        viscosity=VISCOSITY,
        margin=1e-3,
    )
    bulge = amplitude * np.sin(np.pi * points[:, 2] / LENGTH)[:, None] * radial(points)
    bulge[np.unique(faces[regions > 0])] = 0.0

    def surface(step: int) -> np.ndarray:
        return np.asarray(points + 0.5 * (1 - np.cos(np.pi * step / steps)) * bulge)

    fluid_before = solver.fluid_nodes().sum()
    volumes = [ProcessVolumetricMesh.enclosed_volume(points, faces)]
    inflow, residual = [], []
    try:
        for step in range(1, steps + 1):
            solver.move(surface(step))
            velocity = (surface(step) - surface(step - 1)) / dt
            solver.set_wall_velocity(velocity[faces].mean(axis=1))
            result = solver.step(0.0)
            volumes.append(ProcessVolumetricMesh.enclosed_volume(surface(step), faces))
            inflow.append(-result["flows_m3_s"][2])
            residual.append(result["residual"])
    finally:
        solver.close()
    rate = np.diff(volumes) / dt
    gained = solver.fluid_nodes().sum() - fluid_before
    print(
        f"Volume change {volumes[-1] - volumes[0]:.4g} m^3 "
        f"({(volumes[-1] - volumes[0]) / SPACING**3:.0f} cells, {gained} nodes "
        f"refilled); inflow {np.sum(inflow) * dt:.4g} m^3; max rate error "
        f"{np.abs(rate - inflow).max() / rate.max():.2%}; max residual "
        f"{max(residual):.2g}"
    )
    assert gained > 5000
    assert abs(np.sum(inflow) * dt / (volumes[-1] - volumes[0]) - 1) < 5e-3
    assert np.abs(rate - inflow).max() < 0.06 * rate.max()
    assert max(residual) < 1e-4


def momentum_exchange_radial_force(fluid: WarpFlowLB) -> float:
    """Outward force in N of the blood on the wall from momentum exchange.

    Each wall link's outgoing population returns by bounce-back, so the wall
    takes twice its momentum; the rest populations ``w_i`` carry the
    reference pressure.
    """
    populations = fluid.populations[0].numpy()
    slots = fluid.face_slot.numpy()[fluid.face.numpy()]
    links = (fluid.neighbor.numpy() < 0) & fluid.fluid_nodes() & (slots < 0)
    directions, nodes = np.nonzero(links)
    outgoing = OPPOSITE[directions]
    outward = np.einsum(
        "lk,lk->l", VELOCITIES[outgoing], radial(fluid.node_points[nodes])
    )
    deviation = 2 * populations[outgoing, nodes] * outward
    rest = 2 * WEIGHTS[outgoing] * outward
    return float(
        fluid.spacing**2
        * (
            fluid.pressure_unit * deviation.sum()
            + 3 * fluid.reference_pressure * rest.sum()
        )
    )


@pytest.mark.requires_gpu
def test_pulse_wave_speed_in_closed_tube() -> None:
    """Coupled quarter-wave ringing gives the expected wave speed within 5%.

    The tube and outlet step of ``test_warp_fluid_structure_ns`` (pressure
    0 inside, 100 Pa at the outlet from t = 0). The lattice's artificial
    compressibility slows the wave: ``1 / c^2`` gains ``1 / c_s^2``. Its
    stiffness against the wall's sets the relaxation (see
    :class:`WarpFluidStructureLB`). Every step must converge, to the 10 nm
    absolute tolerance of float32 blood solves, in at most 10 quasi-Newton
    iterations on average. At the end the wall load's outward force matches
    momentum exchange within 3%.
    """
    require_cudss()
    points, solid_tets, surface, faces, regions = tube_lumen()
    bramwell_hill, expected = expected_wave_speed(20)
    dt = 4 * LENGTH / bramwell_hill / 20
    fluid = WarpFlowLB(
        surface,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(0.0, 1e30, 1e30, 100.0)},
        dt=dt,
        spacing=SPACING,
        density=DENSITY,
        viscosity=VISCOSITY,
        smagorinsky=0.0,
        sponge_width=0.0,
        margin=2 * SPACING,
    )
    # Start at 0 Pa, 100 Pa below the outlet.
    fluid.reset(
        np.full(fluid.n, -3 * fluid.reference_pressure / fluid.pressure_unit),
        np.zeros((fluid.n, 3)),
    )
    stiffness = DENSITY * fluid.sound_speed**2 * 2 * lame_compliance() / RADIUS
    coupled = WarpFluidStructureLB(
        fluid,
        tube_wall(points, solid_tets),
        reference_pressure=0.0,
        relaxation=1 / (1 + stiffness),
        absolute_tolerance=1e-8,
    )
    closed = fluid.fluid_nodes() & (fluid.node_points[:, 2] < 2 * SPACING)
    times, pressures, iterations, converged = [], [], [], []
    try:
        for index in range(44):
            result = coupled.step(0.0)
            times.append((index + 1) * dt)
            pressures.append(np.nanmean(fluid.pressure()[closed]))
            iterations.append(result["coupling_iterations"])
            converged.append(result["converged"])
        load = coupled.wall_load()
        nodes = np.unique(coupled.triangle_nodes[:, 3:])
        load_force = np.einsum(
            "nk,nk->", load[nodes], radial(coupled.wall.dof_points[nodes])
        )
        exchange_force = momentum_exchange_radial_force(fluid)
    finally:
        coupled.close()
    signal = np.asarray(pressures) - 100.0
    t = np.asarray(times)
    rising = np.flatnonzero(np.diff(np.sign(signal)) != 0)
    crossings = t[rising] - signal[rising] * dt / (signal[rising + 1] - signal[rising])
    measured = 2 * LENGTH / np.mean(np.diff(crossings))
    compressible = 1 / np.sqrt(1 / expected**2 + 1 / fluid.sound_speed**2)
    print(
        f"Wave speed: measured {measured:.3f} m/s, expected {compressible:.3f} "
        f"m/s ({expected:.3f} m/s incompressible); crossings "
        f"{np.round(crossings, 4).tolist()}; coupling iterations mean "
        f"{np.mean(iterations):.1f} max {max(iterations)}; outward force: load "
        f"{load_force:.4g} N, momentum exchange {exchange_force:.4g} N"
    )
    assert len(crossings) >= 3 and all(converged)
    assert np.mean(iterations) <= 10
    assert abs(measured / compressible - 1) < 0.05
    assert abs(load_force / exchange_force - 1) < 0.03


@pytest.mark.requires_gpu
def test_move_checks_the_margin_and_ports() -> None:
    """Moving needs a margin, stays within it and leaves the ports."""
    _, _, points, faces, regions = tube_lumen()
    options: dict[str, Any] = {
        "inlet_region": 1,
        "outlets": {2: Windkessel(1e7, 0.0, 1.0, 0.0)},
        "dt": 0.002,
        "spacing": 1e-3,
    }
    rigid = WarpFlowLB(points, faces, regions, **options)
    with pytest.raises(ValueError, match="margin"):
        rigid.move(points)
    solver = WarpFlowLB(points, faces, regions, margin=1e-3, **options)
    wall = np.setdiff1d(np.unique(faces[regions == 0]), solver.port_vertices)
    moved = points.copy()
    moved[wall] += 1.5e-3 * radial(points[wall])
    with pytest.raises(ValueError, match="farther than"):
        solver.move(moved)
    moved = points.copy()
    moved[solver.port_vertices[:1], 0] += 1e-4
    with pytest.raises(ValueError, match="Port vertices"):
        solver.move(moved)
    # Narrowing the wall next to the still rims closes links through a port.
    # The rejected move leaves the solver as it was, able to step and move.
    # Fractions and triangles are compared on the wall links, the only ones
    # the kernels read.
    before = {
        "fluid": solver.fluid_nodes(),
        "neighbor": solver.neighbor.numpy(),
        "fraction": solver.fraction.numpy(),
        "face": solver.face.numpy(),
        "points": solver.mesh.points.numpy(),
        "mass": solver.mass,
    }
    crossing = (before["neighbor"] < 0) & before["fluid"]
    moved = points.copy()
    moved[wall] -= 0.9e-3 * radial(points[wall])
    with pytest.raises(ValueError, match="through a port"):
        solver.move(moved)
    assert np.array_equal(solver.fluid_nodes(), before["fluid"])
    assert np.array_equal(solver.neighbor.numpy(), before["neighbor"])
    assert np.array_equal(
        solver.fraction.numpy()[crossing], before["fraction"][crossing]
    )
    assert np.array_equal(solver.face.numpy()[crossing], before["face"][crossing])
    assert np.array_equal(solver.mesh.points.numpy(), before["points"])
    assert solver.mass == before["mass"]
    assert solver.step(0.0)["residual"] < 1e-6
    bulge = 7.5e-4 * np.sin(np.pi * points[:, 2] / LENGTH)[:, None] * radial(points)
    bulge[solver.port_vertices] = 0.0
    solver.move(points + bulge)
    assert solver.fluid_nodes().sum() > before["fluid"].sum()


@pytest.mark.requires_gpu
def test_coupling_checks_neighbors_and_rims() -> None:
    """The coupling needs 1 or more sampled nodes and clamped port rims."""
    require_cudss()
    points, solid_tets, surface, faces, regions = tube_lumen()
    fluid = WarpFlowLB(
        surface,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e7, 0.0, 1.0, 0.0)},
        dt=0.002,
        spacing=1e-3,
        margin=1e-3,
    )
    with pytest.raises(ValueError, match="neighbors"):
        WarpFluidStructureLB(
            fluid, tube_wall(points, solid_tets), reference_pressure=0.0, neighbors=0
        )
    ids, local = compact(solid_tets)
    free = WarpHyperelasticWall(
        points[ids],
        local,
        points[ids, 2] < 1e-12,
        young_modulus=YOUNG,
        poisson_ratio=POISSON,
    )
    with pytest.raises(ValueError, match="rim must be clamped"):
        WarpFluidStructureLB(fluid, free, reference_pressure=0.0)
    coupled = WarpFluidStructureLB(
        fluid, tube_wall(points, solid_tets), reference_pressure=0.0, neighbors=1
    )
    # One node keeps the neighbor axis; the one nearest a wall triangle is
    # often solid, which the load reports rather than an indexing error.
    try:
        with pytest.raises(RuntimeError, match="no fluid node nearby"):
            coupled.wall_load()
    finally:
        coupled.close()


@pytest.mark.requires_gpu
def test_step_converges_only_with_the_wall_in_equilibrium(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wall solve stopped above its tolerance leaves the step unconverged.

    With no Newton iterations allowed the wall never meets its tolerance,
    so the step runs to the iteration cap, however well the interface
    agrees, and reports the wall's residual.
    """
    require_cudss()
    points, solid_tets, surface, faces, regions = tube_lumen()
    fluid = WarpFlowLB(
        surface,
        faces,
        regions,
        inlet_region=1,
        outlets={2: Windkessel(1e7, 0.0, 1.0, 0.0)},
        dt=0.002,
        spacing=1e-3,
        margin=1e-3,
    )
    coupled = WarpFluidStructureLB(
        fluid,
        tube_wall(points, solid_tets),
        reference_pressure=0.0,
        max_iterations=2,
        absolute_tolerance=1.0,
    )
    solve = coupled.wall.solve
    monkeypatch.setattr(
        coupled.wall, "solve", lambda load: solve(load, max_iterations=0)
    )
    try:
        result = coupled.step(1e-6)
    finally:
        coupled.close()
    assert result["coupling_iterations"] == 3 and not result["converged"]
    assert result["wall_residual"] > 1e-6
