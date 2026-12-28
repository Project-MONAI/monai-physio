"""Lattice-Boltzmann (LB) blood flow on a voxel lattice with Warp kernels.

The lattice is D3Q19 on a uniform grid of spacing ``dx`` and holds only the
nodes inside a closed, outward oriented lumen surface (a sparse lattice with
a neighbor table). Populations follow the incompressible equilibrium of He
and Luo (1997), so the density sum is a pressure and the momentum sum is the
velocity. They are float32 and stored as their deviation ``f_i - w_i`` from
rest, whose sums round without the bias that summing ``f_i`` near ``w_i``
accumulates into a mass drift. Collision is regularized BGK (Latt and
Chopard 2006) with a Smagorinsky eddy viscosity, except at nodes with
interpolated wall links: two relaxation times (TRT; Ginzburg, Verhaeghe and
d'Humieres 2008) beside a rigid wall and BGK beside one that can move (see
:meth:`WarpFlowLB._link`).

Every boundary condition is applied per lattice link that crosses the
surface, so walls and ports can be oblique. A GPU ray cast against the
surface gives each crossing link its triangle and the fraction ``q`` of the
link inside the fluid; the triangle's region selects the condition:

- wall (region 0): interpolated bounce-back of Bouzidi, Firdaouss and
  Lallemand (2001), with the moving-wall term of Lallemand and Luo (2003),
  and halfway bounce-back at nodes beside a port;
- inlet: velocity bounce-back with a blunt profile, whose discrete mass flux
  is exactly the prescribed inflow;
- outlet: anti-bounce-back with the pressure of the outlet's three-element
  Windkessel, advanced implicitly with its outflow on the GPU every lattice
  step, behind a viscosity sponge (see :meth:`WarpFlowLB._relaxation`).

A moving wall (:meth:`WarpFlowLB.move`) changes which lattice nodes are
fluid; nodes that the wall uncovers are refilled at the equilibrium of their
neighbors' mean density and velocity, as in Lallemand and Luo (2003).

One call of :meth:`WarpFlowLB.step` advances an even number of lattice
steps that make up ``dt``; they run as one CUDA graph. The lattice time step
follows from an artificial sound speed: the lattice is weakly compressible,
so the sound speed must be well above the flow speed and its compliance
``V / (rho c^2)`` well below the outlets' compliance.

All inputs and outputs are SI.
"""

from __future__ import annotations

import time
from typing import Any, ClassVar, Optional

import numpy as np
import warp as wp
from scipy.spatial import cKDTree

from .process_flow_boundaries import Windkessel
from .warp_flow_base import WarpFlowBase

# D3Q19 velocities: rest, the 6 faces and the 12 edges of the unit cube; the
# opposite of direction i is i + 1 for odd i and i - 1 for even i > 0.
VELOCITIES = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
        [1, 1, 0],
        [-1, -1, 0],
        [1, -1, 0],
        [-1, 1, 0],
        [1, 0, 1],
        [-1, 0, -1],
        [1, 0, -1],
        [-1, 0, 1],
        [0, 1, 1],
        [0, -1, -1],
        [0, 1, -1],
        [0, -1, 1],
    ],
    dtype=np.int32,
)
WEIGHTS = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12)
OPPOSITE = np.array([0] + [i + 1 if i % 2 else i - 1 for i in range(1, 19)])

wp.set_module_options({"max_unroll": 19})

# Compile-time copies of the lattice for :func:`stream_collide`.
DIRECTION = wp.constant(wp.types.matrix((19, 3), wp.float32)(VELOCITIES.ravel()))
WEIGHT = wp.constant(wp.types.vector(19, wp.float32)(WEIGHTS))
BACK = wp.constant(wp.types.vector(19, wp.int32)(OPPOSITE))

# TRT's (tau - 1/2)(tau_odd - 1/2) at nodes with interpolated wall links. On the
# rigid Tutorial 13 aorta 0.01 gave smaller pressure errors than 0.001, 0.05 and the
# 3/16 that places halfway walls exactly.
MAGIC = wp.constant(0.01)

# Link kinds of :func:`stream_collide`.
WALL = wp.constant(0)
INLET = wp.constant(1)
OUTLET = wp.constant(2)


@wp.func
def equilibrium(
    weight: wp.float32, rho: wp.float32, velocity: wp.vec3, direction: wp.vec3
) -> wp.float32:
    """He-Luo equilibrium deviation from rest at density deviation *rho*."""
    projection = wp.dot(direction, velocity)
    return weight * (  # type: ignore[no-any-return]
        rho
        + 3.0 * projection
        + 4.5 * projection * projection
        - 1.5 * wp.dot(velocity, velocity)
    )


@wp.func
def inside_surface(mesh: wp.uint64, point: wp.vec3) -> bool:
    """Whether *point* lies inside the closed surface *mesh*."""
    query = wp.mesh_query_point_sign_winding_number(mesh, point, 1.0e6, 2.0, 0.5)
    return query.result and query.sign < 0.0  # type: ignore[attr-defined,no-any-return]


@wp.kernel
def classify_nodes(
    mesh: wp.uint64,
    wall: wp.uint64,
    margin: float,
    origin: wp.vec3,
    spacing: float,
    shape: wp.vec3i,
    kind: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
) -> None:
    """Mark grid nodes inside the surface 1, and others within *margin* of
    the *wall* triangles 2."""
    index = int(wp.tid())  # type: ignore[arg-type]
    i = index // (shape[1] * shape[2])  # type: ignore[index]
    j = (index // shape[2]) % shape[1]  # type: ignore[index]
    k = index % shape[2]  # type: ignore[index]
    point = origin + spacing * wp.vec3(float(i), float(j), float(k))
    if inside_surface(mesh, point):  # type: ignore[arg-type]
        kind[index] = 1
    elif wp.mesh_query_point_no_sign(wall, point, margin).result:  # type: ignore[arg-type,attr-defined]
        kind[index] = 2


@wp.kernel
def connect_nodes(
    nodes: wp.array(dtype=wp.vec3i),  # type: ignore[valid-type]
    dense: wp.array3d(dtype=wp.int32),  # type: ignore[valid-type]
    velocities: wp.array(dtype=wp.vec3i),  # type: ignore[valid-type]
    lattice_neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
) -> None:
    """Find each lattice node's upstream lattice node ``x - c_i`` (or -1)."""
    direction, node = wp.tid()  # type: ignore[misc]
    source = nodes[node] - velocities[direction]
    upstream = wp.int32(-1)
    if (
        source[0] >= 0
        and source[1] >= 0
        and source[2] >= 0
        and source[0] < dense.shape[0]
        and source[1] < dense.shape[1]
        and source[2] < dense.shape[2]
    ):
        upstream = dense[source[0], source[1], source[2]]
    lattice_neighbor[direction, node] = upstream


@wp.kernel
def link_nodes(
    mesh: wp.uint64,
    selected: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    nodes: wp.array(dtype=wp.vec3i),  # type: ignore[valid-type]
    origin: wp.vec3,
    spacing: float,
    velocities: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    lattice_neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    face_slot: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    fraction: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    face: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    interpolated: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
) -> None:
    """Link each selected fluid node to its upstream fluid nodes or the surface.

    A link whose upstream node ``x - c_i`` is not a fluid node crosses the
    surface: it stores the triangle hit on the way from ``x`` toward
    ``x - c_i`` and the fraction ``q`` of the link inside the fluid. The
    node's wall treatment follows (see :meth:`WarpFlowLB._link`).
    """
    node = selected[wp.tid()]
    interpolated[node] = 0
    if fluid[node] == 0:
        return
    position = nodes[node]
    point = origin + spacing * wp.vec3(
        float(position[0]), float(position[1]), float(position[2])
    )
    port = wp.int32(0)
    wall = wp.int32(0)
    for i in range(1, 19):
        upstream = lattice_neighbor[i, node]
        # Nested: Warp evaluates both operands of ``and``.
        if upstream >= 0:  # noqa: SIM102
            if fluid[upstream] != 0:
                neighbor[i, node] = upstream
                continue
        neighbor[i, node] = -1
        step = -spacing * velocities[i]
        length = wp.length(step)
        ray = wp.mesh_query_ray(mesh, point, step / length, length)  # type: ignore[arg-type]
        if ray.result:  # type: ignore[attr-defined]
            face[i, node] = ray.face  # type: ignore[attr-defined]
            fraction[i, node] = wp.clamp(ray.t / length, 1.0e-3, 1.0)  # type: ignore[attr-defined]
        else:
            # The node lies on the surface within round-off of the inside test.
            nearest = wp.mesh_query_point_no_sign(mesh, point, length)  # type: ignore[arg-type]
            face[i, node] = nearest.face  # type: ignore[attr-defined]
            fraction[i, node] = 0.5
        if face_slot[face[i, node]] >= 0:
            port = wp.int32(1)
        else:
            wall = wp.int32(1)
    if port == 1:
        for i in range(1, 19):
            if neighbor[i, node] < 0 and face_slot[face[i, node]] < 0:
                fraction[i, node] = 0.5
    elif wall == 1:
        interpolated[node] = 1


@wp.kernel
def reclassify_nodes(
    mesh: wp.uint64,
    selected: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    nodes: wp.array(dtype=wp.vec3i),  # type: ignore[valid-type]
    origin: wp.vec3,
    spacing: float,
    fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    lattice_neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    velocities: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    weights: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    rho: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    populations: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    next_fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    change: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
) -> None:
    """Classify the selected nodes against the moved surface and refill.

    A node that becomes fluid takes the equilibrium at the mean density and
    velocity of its fluid lattice neighbors; a node that becomes solid drops
    its populations. ``change`` collects the population sum gained.
    """
    node = selected[wp.tid()]
    position = nodes[node]
    point = origin + spacing * wp.vec3(
        float(position[0]), float(position[1]), float(position[2])
    )
    now = wp.int32(0)
    if inside_surface(mesh, point):  # type: ignore[arg-type]
        now = wp.int32(1)
    next_fluid[node] = now
    if now == fluid[node]:
        return
    total = wp.float64(0.0)
    if now == 1:
        count = wp.float32(0.0)
        density = wp.float32(0.0)
        momentum = wp.vec3(0.0)
        for i in range(1, 19):
            upstream = lattice_neighbor[i, node]
            if upstream >= 0:  # noqa: SIM102
                if fluid[upstream] != 0:
                    count += 1.0
                    density += rho[upstream]
                    momentum += velocity[upstream]
        if count > 0.0:
            density = density / count
            momentum = momentum / count
        rho[node] = density
        velocity[node] = momentum
        for i in range(19):
            populations[i, node] = equilibrium(
                weights[i], density, momentum, velocities[i]
            )
            total += wp.float64(populations[i, node])
    else:
        for i in range(19):
            total -= wp.float64(populations[i, node])
    wp.atomic_add(change, 0, total)


@wp.kernel
def wall_flux(
    fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    face: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    face_slot: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    wall_velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    velocities: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    weights: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    total: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
) -> None:
    """Sum the mass that the moving walls add per lattice step.

    Every wall link adds its moving-wall term ``6 w_i c_i . u_w`` (see
    :func:`stream_collide`).
    """
    node = wp.tid()
    if fluid[node] == 0:
        return
    part = wp.float32(0.0)
    for i in range(1, 19):
        if neighbor[i, node] < 0 and face_slot[face[i, node]] < 0:
            part += (
                6.0 * weights[i] * wp.dot(velocities[i], wall_velocity[face[i, node]])
            )
    if part != 0.0:
        wp.atomic_add(total, 0, wp.float64(part))  # type: ignore[arg-type]


@wp.kernel
def outlet_sums(
    source: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    link_node: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    link_direction: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    link_slot: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    velocities: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    weights: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    opposite: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    known: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
) -> None:
    """Sum each outlet's outward link mass at zero outlet density deviation.

    The anti-bounce-back of :func:`stream_collide` makes a link's outward
    mass ``2 f_out - 2 w (rho_b + 4.5 (c.u)^2 - 1.5 u^2)`` in populations and
    density deviations; this sums all but the ``-2 w rho_b`` term, so an
    outlet's outflow is ``known - B rho_b``.
    """
    link = wp.tid()
    node = link_node[link]
    i = link_direction[link]
    u = velocity[node]
    projection = wp.dot(velocities[i], u)
    part = 2.0 * source[opposite[i], node] - 2.0 * weights[i] * (
        4.5 * projection * projection - 1.5 * wp.dot(u, u)
    )
    wp.atomic_add(known, link_slot[link], wp.float64(part))


@wp.kernel
def update_boundaries(
    counter: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    substeps: int,
    inflow: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    inlet_flow: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    known: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    rho_gain: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    flux_sum: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    rcr: wp.array(dtype=wp.vec3d),  # type: ignore[valid-type]
    capacitor: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    outlet_pressure: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    outlet_rho: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    flux_to_flow: wp.float64,
    reference_pressure: wp.float64,
    pressure_unit: wp.float64,
) -> None:
    """Set one lattice step's inflow and outlet densities (a single thread).

    The inflow ramps linearly from the previous step's value ``inflow[0]``
    to this step's ``inflow[1]`` over the lattice steps. Each outlet's
    Windkessel advances implicitly with this lattice step's outflow, as
    :meth:`Windkessel.advance` does: ``rcr`` holds its proximal resistance
    and the gain and decay of its capacitor update. With the outflow
    ``known - rho_gain rho_b`` of :func:`outlet_sums` and the density
    deviation ``rho_b = 3 (P - P_ref) / pressure_unit`` of the outlet pressure
    ``P``, the step solves one linear equation per outlet. ``flux_sum``
    collects every port's outward lattice mass.
    """
    step = counter[0]
    weight = wp.float64(step + 1) / wp.float64(substeps)
    current = wp.float32((wp.float64(1.0) - weight) * inflow[0] + weight * inflow[1])
    inlet_flow[0] = current
    flux_sum[0] = flux_sum[0] - wp.float64(current)  # type: ignore[arg-type]
    one = wp.float64(1.0)
    three = wp.float64(3.0)
    for index in range(rcr.shape[0]):
        slot = index + 1
        coefficients = rcr[index]
        total = (coefficients[0] + coefficients[1]) * flux_to_flow
        held = coefficients[2] * capacitor[index]
        density = (
            three * (total * known[slot] + held - reference_pressure) / pressure_unit
        ) / (one + three * total * rho_gain[slot] / pressure_unit)
        outflow = known[slot] - rho_gain[slot] * density
        flow = outflow * flux_to_flow
        capacitor[index] = held + coefficients[1] * flow
        outlet_pressure[index] = coefficients[0] * flow + capacitor[index]
        outlet_rho[slot] = wp.float32(density)
        flux_sum[slot] = flux_sum[slot] + outflow
        known[slot] = wp.float64(0.0)
    counter[0] = step + 1


@wp.kernel
def stream_collide(
    source: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    target: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    neighbor: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    fraction: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    interpolated: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    face: wp.array2d(dtype=wp.int32),  # type: ignore[valid-type]
    face_slot: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    slot_kind: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    wall_start: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    wall_velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    counter: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    substeps: int,
    inlet_profile: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    inlet_flow: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    outlet_rho: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    relaxation: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    smagorinsky: float,
    wall_trt: int,
    rho: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
) -> None:
    """Pull-stream with the link boundary conditions, then collide.

    ``source`` holds post-collision populations at their nodes; ``target``
    receives the next post-collision populations. Nodes flagged
    ``interpolated`` collide with TRT (``wall_trt`` 1) or BGK (0), all others
    with regularized BGK; all relax the stress at the Smagorinsky time. Solid
    nodes are skipped. The wall velocity ramps linearly from ``wall_start``
    to ``wall_velocity`` over the lattice steps, as the inflow does in
    :func:`update_boundaries`.

    Taking the lattice from compile-time constants instead of array inputs
    nearly halves the run time.
    """
    node = wp.tid()
    if fluid[node] == 0:
        return
    ramp = float(counter[0]) / float(substeps)
    f = wp.vector(dtype=wp.float32, length=19)
    defect = wp.float32(0.0)
    for i in range(19):
        upstream = neighbor[i, node]
        if upstream >= 0:
            f[i] = source[i, upstream]  # type: ignore[index]
        else:
            back = BACK[i]
            outgoing = source[back, node]
            slot = face_slot[face[i, node]]
            kind = WALL
            if slot >= 0:
                kind = slot_kind[slot]
            c = DIRECTION[i]
            w = WEIGHT[i]
            if kind == WALL:
                q = fraction[i, node]
                wall = face[i, node]
                moving = (
                    6.0
                    * w
                    * wp.dot(
                        c,
                        wall_start[wall]
                        + ramp * (wall_velocity[wall] - wall_start[wall]),
                    )
                )
                if q < 0.5:
                    further = neighbor[back, node]
                    if further >= 0:
                        f[i] = (  # type: ignore[index]
                            2.0 * q * outgoing
                            + (1.0 - 2.0 * q) * source[back, further]
                            + moving
                        )
                    else:
                        f[i] = outgoing + moving  # type: ignore[index]
                else:
                    f[i] = (  # type: ignore[index]
                        outgoing / (2.0 * q)
                        + (2.0 * q - 1.0) / (2.0 * q) * source[i, node]
                        + moving / (2.0 * q)
                    )
                defect += f[i] - outgoing - moving  # type: ignore[index]
            elif kind == INLET:
                entering = 6.0 * w * wp.dot(c, inlet_profile[node]) * inlet_flow[0]
                f[i] = outgoing + entering  # type: ignore[index]
            else:
                u = velocity[node]
                projection = wp.dot(c, u)
                f[i] = -outgoing + 2.0 * w * (  # type: ignore[index]
                    outlet_rho[slot]
                    + 4.5 * projection * projection
                    - 1.5 * wp.dot(u, u)
                )

    # The interpolation gains or loses mass that plain bounce-back would not;
    # the rest population, which carries no momentum, returns it.
    f[0] = f[0] - defect  # type: ignore[index]
    density = wp.float32(0.0)
    momentum = wp.vec3(0.0)
    for i in range(19):
        density += f[i]  # type: ignore[index]
        momentum += f[i] * DIRECTION[i]  # type: ignore[index]
    # Non-equilibrium momentum flux Pi (xx, yy, zz, xy, xz, yz).
    pxx = wp.float32(0.0)
    pyy = wp.float32(0.0)
    pzz = wp.float32(0.0)
    pxy = wp.float32(0.0)
    pxz = wp.float32(0.0)
    pyz = wp.float32(0.0)
    for i in range(19):
        c = DIRECTION[i]
        balance = equilibrium(WEIGHT[i], density, momentum, c)
        part = f[i] - balance  # type: ignore[index]
        pxx += part * c[0] * c[0]
        pyy += part * c[1] * c[1]
        pzz += part * c[2] * c[2]
        pxy += part * c[0] * c[1]
        pxz += part * c[0] * c[2]
        pyz += part * c[1] * c[2]
    norm = wp.sqrt(
        pxx * pxx + pyy * pyy + pzz * pzz + 2.0 * (pxy * pxy + pxz * pxz + pyz * pyz)
    )
    # Smagorinsky: tau_eff solves the eddy viscosity's quadratic (Hou 1996).
    tau = relaxation[node]
    eddy = 0.5 * (
        tau + wp.sqrt(tau * tau + 18.0 * 1.41421356 * smagorinsky**2.0 * norm)
    )
    keep = 1.0 - 1.0 / eddy
    # TRT: 1 - 1 / tau_odd, with (tau_even - 1/2)(tau_odd - 1/2) = MAGIC.
    # BGK relaxes both parts alike.
    keep_odd = wp.where(
        wall_trt != 0, 1.0 - (eddy - 0.5) / (MAGIC + 0.5 * (eddy - 0.5)), keep
    )
    trace = (pxx + pyy + pzz) / 3.0
    for i in range(19):
        c = DIRECTION[i]
        projected = (
            c[0] * c[0] * pxx
            + c[1] * c[1] * pyy
            + c[2] * c[2] * pzz
            + 2.0 * (c[0] * c[1] * pxy + c[0] * c[2] * pxz + c[1] * c[2] * pyz)
            - trace
        )
        balance = equilibrium(WEIGHT[i], density, momentum, c)
        if interpolated[node]:
            # Relax the parts even and odd in the direction separately.
            back = BACK[i]
            part = f[i] - balance  # type: ignore[index]
            opposite = equilibrium(WEIGHT[i], density, momentum, -c)
            mirror = f[back] - opposite  # type: ignore[index]
            target[i, node] = (
                balance
                + 0.5 * keep * (part + mirror)
                + 0.5 * keep_odd * (part - mirror)
            )
        else:
            target[i, node] = balance + keep * 4.5 * WEIGHT[i] * projected
    rho[node] = density
    velocity[node] = momentum


@wp.kernel
def reduce_state(
    fluid: wp.array(dtype=wp.int32),  # type: ignore[valid-type]
    populations: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
    velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    totals: wp.array(dtype=wp.float64),  # type: ignore[valid-type]
    peak: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    """Sum the fluid populations (lattice mass) in float64 and find the top
    speed."""
    node = wp.tid()
    if fluid[node] == 0:
        return
    mass = wp.float64(0.0)
    for i in range(19):
        mass += wp.float64(populations[i, node])
    wp.atomic_add(totals, 0, mass)
    wp.atomic_max(peak, 0, wp.length(velocity[node]))


@wp.kernel
def initialize(
    rho: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    velocity: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    velocities: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    weights: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
    populations: wp.array2d(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    """Set the populations to equilibrium at each node's density and velocity."""
    node = wp.tid()
    for i in range(19):
        populations[i, node] = equilibrium(
            weights[i], rho[node], velocity[node], velocities[i]
        )


@wp.kernel
def distance_to_mesh(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),  # type: ignore[valid-type]
    distance: wp.array(dtype=wp.float32),  # type: ignore[valid-type]
) -> None:
    """Distance from each point to the closest point of the mesh."""
    index = wp.tid()
    query = wp.mesh_query_point_no_sign(mesh, points[index], 1.0e6)
    if query.result:  # type: ignore[attr-defined]
        closest = wp.mesh_eval_position(
            mesh,
            query.face,  # type: ignore[attr-defined]
            query.u,  # type: ignore[attr-defined]
            query.v,  # type: ignore[attr-defined]
        )
        distance[index] = wp.length(points[index] - closest)


class WarpFlowLB(WarpFlowBase):
    """D3Q19 lattice-Boltzmann flow with a velocity inlet and RCR outlets.

    The lumen is a closed, outward oriented triangle surface whose
    triangles are labelled 0 (no-slip wall) or by a port region id. Velocity
    and pressure arrays exchanged with callers are per lattice node, in the
    order of :attr:`node_points`. With a ``margin`` the lattice also holds
    solid nodes outside the surface near its wall, and :meth:`move` moves
    the wall (not the ports) within that margin.

    Each outlet must be a :class:`Windkessel`: its capacitor advances on the
    GPU every lattice step, and :meth:`step` writes the state back to its
    ``pressure``, which a caller may also reset between steps.
    """

    #: Bytes of GPU memory per lattice node: two population sets, lattice
    #: and fluid neighbor, crossing fraction and triangle tables (19 entries
    #: each), the three fluid flags (current, next and, once the wall
    #: moves, previous), collision flag, relaxation time and density, and
    #: the grid index, velocity and inlet profile.
    NODE_BYTES: ClassVar[int] = 19 * 4 * 6 + 6 * 4 + 3 * 12
    #: Bytes per node of the dense grid while the lattice is built.
    GRID_BYTES: ClassVar[int] = 8

    def __init__(
        self,
        surface_points: np.ndarray,
        surface_faces: np.ndarray,
        surface_regions: np.ndarray,
        *,
        inlet_region: int,
        outlets: dict[int, Windkessel],
        dt: float,
        spacing: float,
        density: float = 1060.0,
        viscosity: float = 0.004,
        sound_speed: float = 20.0,
        smagorinsky: float = 0.1,
        blunt_fraction: float = 0.2,
        sponge_width: float = 3e-3,
        sponge_relaxation: float = 0.52,
        margin: float = 0.0,
        memory_limit_gb: float = 12.0,
    ) -> None:
        """Build the lattice, its links and the boundary data, at rest.

        Args:
            surface_points: Surface vertex positions in metres.
            surface_faces: Outward oriented surface triangles.
            surface_regions: 0 for wall triangles, otherwise the port region
                id.
            inlet_region: Region id of the velocity inlet.
            outlets: Windkessel of every outlet region; updated in place.
            dt: Time step of :meth:`step` in seconds.
            spacing: Lattice spacing in metres.
            density: Fluid density in kg/m^3.
            viscosity: Dynamic viscosity in Pa s.
            sound_speed: Artificial sound speed in m/s; it sets the lattice
                time step ``spacing / (sqrt(3) sound_speed)`` (rounded down
                to an even fraction of *dt*).
            smagorinsky: Smagorinsky constant (0 disables the eddy
                viscosity).
            blunt_fraction: The inlet speed rises linearly from the wall over
                this fraction of the inlet's equivalent radius, then is flat.
            sponge_width: Width in m of the outlet sponges (0 for none).
            sponge_relaxation: Relaxation time at the outlets; it falls
                quadratically to the fluid's over *sponge_width*.
            margin: Farthest distance in m that :meth:`move` may move the
                wall: lattice nodes outside the surface within this distance
                of its wall triangles are kept as solid nodes, which become
                fluid when the wall moves past them. It also selects the
                collision beside the wall (see :meth:`_link`).
            memory_limit_gb: Largest GPU memory the lattice may take, as
                estimated from its grid and node tables (the wall band, the
                collision flags and the outlet link lists, under 2% more,
                are not counted).

        Raises:
            ValueError: If a region is neither the wall, the inlet nor an
                outlet, if an outlet is not a :class:`Windkessel`, if the
                lattice exceeds *memory_limit_gb*, or if the inlet crosses no
                lattice link.
        """
        super().__init__(class_name=self.__class__.__name__)
        started = time.perf_counter()
        regions = np.asarray(surface_regions, dtype=np.int64)
        if set(np.unique(regions)) != {0, inlet_region, *outlets} or not outlets:
            raise ValueError("Every port must be the inlet or an outlet")
        if not all(isinstance(model, Windkessel) for model in outlets.values()):
            raise ValueError("Every outlet must be a Windkessel")
        self.dt, self.spacing, self.density = float(dt), float(spacing), float(density)
        self.viscosity, self.outlets = float(viscosity), outlets
        self.inlet_region = int(inlet_region)
        self.substeps = self.lattice_substeps(dt, spacing, sound_speed)
        self.lattice_dt = self.dt / self.substeps
        self.sound_speed = self.spacing / (np.sqrt(3) * self.lattice_dt)
        self.speed_unit = self.spacing / self.lattice_dt
        self.pressure_unit = self.density * self.speed_unit**2
        self.tau = (
            0.5 + 3 * self.viscosity / self.density * self.lattice_dt / spacing**2
        )
        self.smagorinsky = float(smagorinsky)
        # Lattice mass per lattice step -> m^3/s.
        self.flux_to_flow = spacing**3 / self.lattice_dt
        self.reference_pressure = float(
            np.mean([model.pressure for model in outlets.values()])
        )

        # A copy: :meth:`move` measures the motion from it.
        points = np.array(surface_points, dtype=np.float64)
        faces = np.asarray(surface_faces, dtype=np.int32)
        self.surface_points, self.surface_faces = points, faces
        self.margin = float(margin)
        self.wall_trt = int(self.margin == 0)
        self.mesh = wp.Mesh(
            points=wp.array(points, dtype=wp.vec3),
            indices=wp.array(faces.ravel(), dtype=wp.int32),
        )
        wall = wp.Mesh(
            points=wp.array(points, dtype=wp.vec3),
            indices=wp.array(faces[regions == 0].ravel(), dtype=wp.int32),
        )
        self.origin = points.min(axis=0) - self.margin - spacing / 2
        shape = (
            np.ceil((points.max(axis=0) + self.margin - self.origin) / spacing).astype(
                int
            )
            + 1
        )
        self._check_memory(int(np.prod(shape)) * self.GRID_BYTES, memory_limit_gb)
        kind = wp.zeros(int(np.prod(shape)), dtype=wp.int32)
        wp.launch(
            classify_nodes,
            dim=int(np.prod(shape)),
            inputs=[
                self.mesh.id,
                wall.id,
                self.margin,
                wp.vec3(*self.origin),
                spacing,
                wp.vec3i(*shape),
                kind,
            ],
        )
        kinds = kind.numpy().reshape(shape)
        del kind
        mask = kinds > 0
        self.nodes = np.argwhere(mask).astype(np.int32)
        self.n = len(self.nodes)
        self._check_memory(self.n * self.NODE_BYTES, memory_limit_gb)
        self.node_points = self.origin + self.nodes * spacing
        dense = np.full(shape, -1, dtype=np.int32)
        dense[mask] = np.arange(self.n, dtype=np.int32)
        self.fluid_flag = wp.array((kinds[mask] == 1).astype(np.int32), dtype=wp.int32)
        self.next_fluid_flag = wp.clone(self.fluid_flag)
        # The flags before a move, allocated by the first move.
        self.previous_fluid_flag: Optional[wp.array] = None
        self.node_index = wp.array(self.nodes, dtype=wp.vec3i)

        self.velocities = wp.array(VELOCITIES.astype(np.float32), dtype=wp.vec3)
        self.weights = wp.array(WEIGHTS.astype(np.float32), dtype=wp.float32)
        self.opposite = wp.array(OPPOSITE.astype(np.int32), dtype=wp.int32)
        self.lattice_neighbor = wp.empty((19, self.n), dtype=wp.int32)
        wp.launch(
            connect_nodes,
            dim=(19, self.n),
            inputs=[
                self.node_index,
                wp.array(dense, dtype=wp.int32),
                wp.array(VELOCITIES, dtype=wp.vec3i),
                self.lattice_neighbor,
            ],
        )
        del dense
        self.neighbor = wp.clone(self.lattice_neighbor)
        self.fraction = wp.zeros((19, self.n), dtype=wp.float32)
        self.face = wp.zeros((19, self.n), dtype=wp.int32)
        self.interpolated = wp.zeros(self.n, dtype=wp.int32)
        # Nodes that the wall can reach or whose links it can cross.
        self.band = wp.empty(0, dtype=wp.int32)
        if self.margin > 0:
            clearance = wp.zeros(self.n, dtype=wp.float32)
            wp.launch(
                distance_to_mesh,
                dim=self.n,
                inputs=[wall.id, wp.array(self.node_points, dtype=wp.vec3), clearance],
            )
            reach = self.margin + 1.5 * spacing
            self.band = wp.array(
                np.flatnonzero(clearance.numpy() <= reach).astype(np.int32),
                dtype=wp.int32,
            )

        # Port slots: the inlet, then the outlets in key order.
        self.ports = [self.inlet_region, *sorted(outlets)]
        slot_of = {region: slot for slot, region in enumerate(self.ports)}
        face_slots = np.array([slot_of.get(int(r), -1) for r in regions], np.int32)
        self.face_slot = wp.array(face_slots, dtype=wp.int32)
        self.port_vertices = np.unique(faces[face_slots >= 0])
        self.slot_kind = wp.array(
            np.array([INLET] + [OUTLET] * len(outlets), dtype=np.int32),
            dtype=wp.int32,
        )
        self._link(wp.array(np.arange(self.n, dtype=np.int32), dtype=wp.int32))
        self.port_links = self._port_links()
        self.wall_start = wp.zeros(len(faces), dtype=wp.vec3)
        self.wall_velocity = wp.zeros(len(faces), dtype=wp.vec3)
        self.wall_moving = False
        self.inlet_profile = wp.array(
            self._inlet_profile(points, faces, regions, blunt_fraction), dtype=wp.vec3
        )
        self._outlet_links(face_slots)
        self.relaxation = wp.array(
            self._relaxation(sponge_width, sponge_relaxation), dtype=wp.float32
        )
        self.rcr = wp.array(
            np.array([self._rcr(outlets[region]) for region in sorted(outlets)]),
            dtype=wp.vec3d,
        )
        self.capacitor = wp.zeros(len(outlets), dtype=wp.float64)
        self.outlet_pressure = wp.zeros(len(outlets), dtype=wp.float64)
        self.outlet_rho = wp.zeros(len(self.ports), dtype=wp.float32)
        self.counter = wp.zeros(1, dtype=wp.int32)
        self.inflow = wp.zeros(2, dtype=wp.float64)
        self.inlet_flow = wp.zeros(1, dtype=wp.float32)
        self.known = wp.zeros(len(self.ports), dtype=wp.float64)
        self.flux_sum = wp.zeros(len(self.ports), dtype=wp.float64)
        self.totals = wp.zeros(1, dtype=wp.float64)
        self.peak = wp.zeros(1, dtype=wp.float32)

        self.rho = wp.zeros(self.n, dtype=wp.float32)
        self.u = wp.zeros(self.n, dtype=wp.vec3)
        self.populations = [wp.empty((19, self.n), dtype=wp.float32) for _ in range(2)]
        self.reset(self.rho.numpy(), self.u.numpy())
        self._previous_inflow = 0.0
        self.graph: Any = None
        self.log_info(
            "%d lattice nodes (%d fluid) of %s at %.3g mm, %d lattice steps of %.3g us per "
            "step, tau %.5f, Smagorinsky %.3g, sound speed %.3g m/s, setup %.1f s",
            self.n,
            int(self.fluid_nodes().sum()),
            "x".join(str(s) for s in shape),
            spacing * 1e3,
            self.substeps,
            self.lattice_dt * 1e6,
            self.tau,
            self.smagorinsky,
            self.sound_speed,
            time.perf_counter() - started,
        )

    @staticmethod
    def lattice_substeps(dt: float, spacing: float, sound_speed: float) -> int:
        """Return the even number of lattice steps in *dt*.

        The fewest that keep the lattice sound speed
        ``spacing / (sqrt(3) lattice_dt)`` at or above *sound_speed*.
        """
        return 2 * int(np.ceil(dt * np.sqrt(3) * sound_speed / spacing / 2))

    def port_weights(self, region: int) -> np.ndarray:
        """Return per-node weights of a port's crossing links, summing to one.

        A node's weight is the sum of the lattice weights ``w_i`` of its
        links that cross the port, which approximates the port area it
        borders; the weighted mean of a nodal field is its mean over the
        nodes half a spacing inside the port.
        """
        slot = self.ports.index(region)
        crossing = self._crossing() & (
            self.face_slot.numpy()[self.face.numpy()] == slot
        )
        weights = WEIGHTS @ crossing
        return np.asarray(weights / weights.sum(), dtype=np.float64)

    def _relaxation(self, width: float, outlet: float) -> np.ndarray:
        """Return each node's relaxation time with the outlet sponges.

        Backflow through an outlet carries vortices in, which grow at
        relaxation times near 1/2 and have diverged at the outlets of narrow
        arches. Within *width* of an outlet's crossing links the relaxation
        time rises quadratically, as the distance falls, to *outlet* (never
        below the fluid's). The sponge viscosity ``(tau - 1/2) / 3`` lattice
        units is proportional to the spacing at a fixed sound speed, so it
        vanishes as the lattice is refined.
        """
        relaxation = np.full(self.n, self.tau, dtype=np.float32)
        if width > 0:
            outlet_nodes = self.node_points[np.unique(self.link_node.numpy())]
            distance = cKDTree(outlet_nodes).query(self.node_points)[0]
            ramp = np.clip(1 - distance / width, 0, 1) ** 2
            relaxation = np.maximum(relaxation, self.tau + (outlet - self.tau) * ramp)
        return np.asarray(relaxation, dtype=np.float32)

    def _check_memory(self, size: int, memory_limit_gb: float) -> None:
        """Raise ValueError if *size* bytes exceed the memory limit."""
        if size > memory_limit_gb * 2**30:
            raise ValueError(
                f"The lattice needs {size / 2**30:.2f} GB, more than the "
                f"{memory_limit_gb} GB limit; raise the spacing or the limit"
            )

    def _link(self, selected: wp.array) -> None:
        """Link the *selected* fluid nodes and choose their wall treatment.

        Regularized BGK keeps only the second-order non-equilibrium, which
        Bouzidi's interpolation does not preserve: with ``tau`` near 1/2
        (blood on millimetre lattices) the pair grows spurious currents along
        walls. Nodes with interpolated wall links therefore collide with BGK
        if the wall can move (``margin``), and otherwise with TRT, whose
        second relaxation time makes the wall's position depend less on the
        viscosity. Beside a moving wall TRT made :class:`WarpFluidStructureLB`
        iterate more. In a pulsatile tube with five nodes per radius TRT's
        velocity changes by 2-8 % from beat to beat, where BGK's repeats,
        though it is closer to a fine lattice's; with ten nodes per radius
        both repeat. All other nodes stay regularized, because TRT everywhere
        gave unsteady flow with ten nodes per radius too. Nodes beside a port
        also bounce back from walls halfway (``q = 1/2``).
        """
        wp.launch(
            link_nodes,
            dim=len(selected),
            inputs=[
                self.mesh.id,
                selected,
                self.node_index,
                wp.vec3(*self.origin),
                self.spacing,
                self.velocities,
                self.lattice_neighbor,
                self.fluid_flag,
                self.face_slot,
                self.neighbor,
                self.fraction,
                self.face,
                self.interpolated,
            ],
        )

    def _crossing(self) -> np.ndarray:
        """Return the (19, nodes) flags of fluid links that cross the surface."""
        return np.asarray(
            (self.neighbor.numpy() < 0) & self.fluid_flag.numpy().astype(bool)
        )

    def _port_links(self) -> np.ndarray:
        """Return the (19, nodes) flags of fluid links that cross a port."""
        slots = self.face_slot.numpy()[self.face.numpy()]
        return np.asarray(self._crossing() & (slots >= 0))

    def _outlet_links(self, face_slots: np.ndarray) -> None:
        """List the outlet links and each outlet's density gain.

        Each outlet's density gain ``B`` is the sum of ``2 w_i`` over its
        links, so the anti-bounce-back outflow falls by ``B`` per unit outlet
        density.
        """
        slots = face_slots[self.face.numpy()]
        directions, nodes = np.nonzero(self._crossing() & (slots > 0))
        link_slots = slots[directions, nodes]
        self.link_node = wp.array(nodes.astype(np.int32), dtype=wp.int32)
        self.link_direction = wp.array(directions.astype(np.int32), dtype=wp.int32)
        self.link_slot = wp.array(link_slots.astype(np.int32), dtype=wp.int32)
        gain = np.zeros(len(self.ports))
        np.add.at(gain, link_slots, 2 * WEIGHTS[directions])
        if not np.all(gain[1:] > 0):
            raise ValueError("An outlet crosses no lattice link")
        self.rho_gain = wp.array(gain, dtype=wp.float64)

    def _rcr(self, model: Windkessel) -> tuple[float, float, float]:
        """Return the proximal resistance, gain and decay of a lattice step."""
        rc = model.distal_resistance * model.compliance
        denominator = rc + self.lattice_dt
        return (
            model.proximal_resistance,
            model.distal_resistance * self.lattice_dt / denominator,
            rc / denominator,
        )

    def _inlet_profile(
        self,
        points: np.ndarray,
        faces: np.ndarray,
        regions: np.ndarray,
        blunt_fraction: float,
    ) -> np.ndarray:
        """Blunt inflow velocity per node carrying one lattice mass per step.

        The direction is into the lumen, normal to the inlet; the speed rises
        linearly with the distance from the wall triangles over
        ``blunt_fraction`` of the inlet's equivalent radius. Only nodes with
        inlet links matter; the profile is scaled so that their links carry
        exactly unit mass inward (see :func:`stream_collide`).
        """
        corners = points[faces]
        area_vectors = (
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) / 2
        )
        selected = regions == self.inlet_region
        area = area_vectors[selected].sum(axis=0)
        normal = area / np.linalg.norm(area)
        radius = np.sqrt(np.linalg.norm(area) / np.pi)
        inlet_links = self._crossing() & selected[self.face.numpy()]
        nodes = np.flatnonzero(inlet_links.any(axis=0))
        if not len(nodes):
            raise ValueError("The inlet crosses no lattice link")
        wall = wp.Mesh(
            points=wp.array(points, dtype=wp.vec3),
            indices=wp.array(faces[regions == 0].ravel(), dtype=wp.int32),
        )
        clearance = wp.zeros(len(nodes), dtype=wp.float32)
        wp.launch(
            distance_to_mesh,
            dim=len(nodes),
            inputs=[
                wall.id,
                wp.array(self.node_points[nodes], dtype=wp.vec3),
                clearance,
            ],
        )
        speed = np.minimum(clearance.numpy() / (blunt_fraction * radius), 1.0)
        profile = np.zeros((self.n, 3))
        profile[nodes] = -speed[:, None] * normal
        # Inward mass of every inlet link: 6 w_i c_i . u per unit inflow.
        carried = 6 * np.einsum(
            "i,in,in->",
            WEIGHTS,
            inlet_links,
            VELOCITIES.astype(np.float64) @ profile.T,
        )
        return profile / carried  # type: ignore[no-any-return]

    def reset(self, rho: np.ndarray, velocity: np.ndarray) -> None:
        """Set the populations to equilibrium at lattice density deviations and
        velocities."""
        self.rho.assign(np.asarray(rho, dtype=np.float32))
        self.u.assign(np.asarray(velocity, dtype=np.float32))
        wp.launch(
            initialize,
            dim=self.n,
            inputs=[
                self.rho,
                self.u,
                self.velocities,
                self.weights,
                self.populations[0],
            ],
        )
        fluid = self.fluid_flag.numpy().astype(bool)
        self.mass = float(
            np.sum(self.populations[0].numpy()[:, fluid], dtype=np.float64)
        )

    def _capture(self) -> Any:
        """Capture the lattice steps of one :meth:`step` as a CUDA graph."""
        with wp.ScopedCapture() as capture:
            for index in range(self.substeps):
                source = self.populations[index % 2]
                wp.launch(
                    outlet_sums,
                    dim=len(self.link_node),
                    inputs=[
                        source,
                        self.u,
                        self.link_node,
                        self.link_direction,
                        self.link_slot,
                        self.velocities,
                        self.weights,
                        self.opposite,
                        self.known,
                    ],
                )
                wp.launch(
                    update_boundaries,
                    dim=1,
                    inputs=[
                        self.counter,
                        self.substeps,
                        self.inflow,
                        self.inlet_flow,
                        self.known,
                        self.rho_gain,
                        self.flux_sum,
                        self.rcr,
                        self.capacitor,
                        self.outlet_pressure,
                        self.outlet_rho,
                        wp.float64(self.flux_to_flow),
                        wp.float64(self.reference_pressure),
                        wp.float64(self.pressure_unit),
                    ],
                )
                wp.launch(
                    stream_collide,
                    dim=self.n,
                    inputs=[
                        source,
                        self.populations[1 - index % 2],
                        self.fluid_flag,
                        self.neighbor,
                        self.fraction,
                        self.interpolated,
                        self.face,
                        self.face_slot,
                        self.slot_kind,
                        self.wall_start,
                        self.wall_velocity,
                        self.counter,
                        self.substeps,
                        self.inlet_profile,
                        self.inlet_flow,
                        self.outlet_rho,
                        self.relaxation,
                        self.smagorinsky,
                        self.wall_trt,
                        self.rho,
                        self.u,
                    ],
                )
        return capture.graph

    def step(self, inlet_flow: float) -> dict[str, Any]:
        """Advance ``dt`` and update the outlet Windkessels.

        Args:
            inlet_flow: Volume flow entering through the inlet in m^3/s at
                the end of the step; the lattice steps ramp to it linearly
                from the previous step's value.

        Returns:
            The outward flow of every port in m^3/s (the mean over the step),
            the pressure of every outlet in Pa (of the last lattice step),
            ``"residual"``, the lattice mass change unexplained by the port
            fluxes relative to the mass that crossed the ports (or to
            ``1e-6`` per node at rest), and ``"mach"``, the
            largest speed over the lattice sound speed.
        """
        if self.graph is None:
            self.graph = self._capture()
        scale = self.lattice_dt / self.spacing**3
        self.inflow.assign(
            np.array([self._previous_inflow, inlet_flow], dtype=np.float64) * scale
        )
        self._previous_inflow = float(inlet_flow)
        self.counter.zero_()
        self.flux_sum.zero_()
        self.capacitor.assign(
            np.array([self.outlets[r].pressure for r in sorted(self.outlets)])
        )
        # Mass the walls add over the ramp of (k + 1) / N, k = 0..N-1.
        wall_mass = 0.0
        if self.wall_moving:
            wall_mass = (
                self._wall_flux(self.wall_start) * (self.substeps - 1)
                + self._wall_flux(self.wall_velocity) * (self.substeps + 1)
            ) / 2
        wp.capture_launch(self.graph)
        wp.copy(self.wall_start, self.wall_velocity)
        crossed = self.flux_sum.numpy()
        self.totals.zero_()
        self.peak.zero_()
        wp.launch(
            reduce_state,
            dim=self.n,
            inputs=[
                self.fluid_flag,
                self.populations[0],
                self.u,
                self.totals,
                self.peak,
            ],
        )
        mass = float(self.totals.numpy()[0])
        balance = mass - self.mass + float(crossed.sum()) - wall_mass
        size = max(float(np.abs(crossed).sum()), 1e-6 * self.n)
        self.mass = mass
        flows = {
            region: float(crossed[slot]) * self.flux_to_flow / self.substeps
            for slot, region in enumerate(self.ports)
        }
        capacitor = self.capacitor.numpy()
        outlet_pressure = self.outlet_pressure.numpy()
        pressures = {}
        for index, region in enumerate(sorted(self.outlets)):
            self.outlets[region].pressure = float(capacitor[index])
            pressures[region] = float(outlet_pressure[index])
        return {
            "flows_m3_s": flows,
            "pressures_pa": pressures,
            "residual": abs(balance) / size,
            "mach": float(self.peak.numpy()[0]) * np.sqrt(3),
        }

    def fluid_nodes(self) -> np.ndarray:
        """Return whether each lattice node is currently a fluid node."""
        return np.asarray(self.fluid_flag.numpy().astype(bool))

    def velocity(self) -> np.ndarray:
        """Return the current velocity in m/s at the lattice nodes (zero at
        solid nodes)."""
        velocity = np.asarray(self.u.numpy() * self.speed_unit, dtype=np.float64)
        velocity[~self.fluid_nodes()] = 0.0
        return velocity

    def pressure(self) -> np.ndarray:
        """Return the current pressure in Pa at the lattice nodes (NaN at
        solid nodes)."""
        lattice = np.asarray(self.rho.numpy(), dtype=np.float64) / 3.0
        pressure = self.reference_pressure + lattice * self.pressure_unit
        pressure[~self.fluid_nodes()] = np.nan
        return pressure

    def weighted_pressure(self, points: np.ndarray, weights: np.ndarray) -> float:
        """Return the weighted sum in Pa of the pressure at some nodes (NaN if
        any is solid).

        Only those nodes are read from the GPU, not the whole field.
        """
        # Indexing as NumPy does: Warp does not check indices on the GPU.
        index = np.arange(self.n, dtype=np.int32)[points]
        nodes = wp.array(index, dtype=wp.int32, device=self.rho.device)
        if not self.fluid_flag[nodes].numpy().all():
            return float("nan")
        lattice = np.asarray(self.rho[nodes].numpy(), dtype=np.float64) / 3.0
        return float(weights @ (self.reference_pressure + lattice * self.pressure_unit))

    def move(self, surface_points: np.ndarray) -> None:
        """Move the surface to new vertex positions and update the lattice.

        Lattice nodes within the margin of the wall are reclassified against
        the moved surface: a node that becomes fluid is filled with the
        equilibrium at the mean density and velocity of its fluid
        neighbors, and a node that becomes solid drops out; the mass that
        this adds or removes is counted in the :meth:`step` balance. The
        links of the nodes near the wall are then rebuilt. The links through
        the ports must stay those of construction, which the inlet profile
        and the outlet Windkessels are built on: keep the wall still near
        the ports. Set the wall velocity with :meth:`set_wall_velocity`.

        Args:
            surface_points: Vertex positions in m of the surface given at
                construction, in its order.

        Raises:
            ValueError: If the lattice has no margin, if a vertex moves
                farther than the margin, if a port vertex moves, or if the
                move changes the links through a port. The solver is then
                as it was before the call, and can step or move again.
        """
        points = np.asarray(surface_points, dtype=np.float64)
        motion = np.linalg.norm(points - self.surface_points, axis=1)
        if self.margin <= 0:
            raise ValueError("Moving the surface needs a lattice margin")
        if motion.max() > self.margin:
            raise ValueError(
                f"The wall moved {motion.max() * 1e3:.3g} mm, farther than "
                f"the {self.margin * 1e3:.3g} mm margin"
            )
        if np.any(motion[self.port_vertices] > 0):
            raise ValueError("Port vertices must not move")
        # Kept to undo a move the port check rejects. The CUDA graph holds
        # the flag buffer, so the flags are copied back, not swapped.
        previous_points = self.mesh.points.numpy()
        if self.previous_fluid_flag is None:
            self.previous_fluid_flag = wp.empty_like(self.fluid_flag)
        wp.copy(self.previous_fluid_flag, self.fluid_flag)
        self.mesh.points.assign(points.astype(np.float32))
        self.mesh.refit()
        change = wp.zeros(1, dtype=wp.float64)
        wp.launch(
            reclassify_nodes,
            dim=len(self.band),
            inputs=[
                self.mesh.id,
                self.band,
                self.node_index,
                wp.vec3(*self.origin),
                self.spacing,
                self.fluid_flag,
                self.lattice_neighbor,
                self.velocities,
                self.weights,
                self.rho,
                self.u,
                self.populations[0],
                self.next_fluid_flag,
                change,
            ],
        )
        wp.copy(self.fluid_flag, self.next_fluid_flag)
        self._link(self.band)
        if not np.array_equal(self._port_links(), self.port_links):
            # Nodes the move made fluid are solid again, so the populations
            # it wrote there are unused; the links are rebuilt from the
            # previous surface and flags.
            self.mesh.points.assign(previous_points)
            self.mesh.refit()
            wp.copy(self.fluid_flag, self.previous_fluid_flag)
            wp.copy(self.next_fluid_flag, self.previous_fluid_flag)
            self._link(self.band)
            raise ValueError(
                "The wall move changed the lattice links through a port; "
                "keep the wall still near the ports"
            )
        self.mass += float(change.numpy()[0])

    def set_wall_velocity(self, face_velocity: np.ndarray) -> None:
        """Set the velocity in m/s of every surface triangle (zero on ports).

        Over the lattice steps of the next :meth:`step` the wall velocity
        ramps linearly from the previous step's to this one, as the inflow
        does: a sudden change would make the weakly compressible lattice
        ring. The moving-wall bounce-back adds mass where the wall moves into
        the fluid and removes it where the wall moves away; the :meth:`step`
        balance counts it.
        """
        self.wall_velocity.assign(
            np.asarray(face_velocity, dtype=np.float32) / self.speed_unit
        )
        self.wall_moving = True

    def _wall_flux(self, wall_velocity: wp.array) -> float:
        """Return the lattice mass that walls at *wall_velocity* add per
        lattice step."""
        total = wp.zeros(1, dtype=wp.float64)
        wp.launch(
            wall_flux,
            dim=self.n,
            inputs=[
                self.fluid_flag,
                self.neighbor,
                self.face,
                self.face_slot,
                wall_velocity,
                self.velocities,
                self.weights,
                total,
            ],
        )
        return float(total.numpy()[0])

    def state(self) -> dict[str, Any]:
        """Return a copy of the flow state that :meth:`restore` resets to.

        It holds the populations, the macroscopic fields, the inflow and wall
        velocity ramp starts, the lattice mass and the outlet pressures, not
        the surface position or the wall velocity set for the next step.
        """
        return {
            "populations": wp.clone(self.populations[0]),
            "wall_start": wp.clone(self.wall_start),
            "rho": wp.clone(self.rho),
            "velocity": wp.clone(self.u),
            "inflow": self._previous_inflow,
            "mass": self.mass,
            "outlets": {r: model.pressure for r, model in self.outlets.items()},
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Reset the flow to a :meth:`state` taken at the same surface position."""
        wp.copy(self.populations[0], state["populations"])
        wp.copy(self.wall_start, state["wall_start"])
        wp.copy(self.rho, state["rho"])
        wp.copy(self.u, state["velocity"])
        self._previous_inflow = state["inflow"]
        self.mass = state["mass"]
        for region, pressure in state["outlets"].items():
            self.outlets[region].pressure = pressure

    def close(self) -> None:
        """Release the CUDA graph."""
        self.graph = None
