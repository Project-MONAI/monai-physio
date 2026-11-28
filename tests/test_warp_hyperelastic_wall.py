"""Analytic straight-tube checks of the Warp hyperelastic wall."""

import numpy as np
import pytest
from scipy.spatial import Delaunay

from monai_physio.warp_hyperelastic_wall import WarpHyperelasticWall

from .test_warp_flow_ns import disk, extrude, outer_faces, require_cudss

RADIUS, THICKNESS, LENGTH = 0.005, 0.001, 0.1
YOUNG, POISSON, DENSITY, VISCOSITY = 1e5, 0.45, 1060.0, 0.004


def compact(tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the used vertex ids and the tetrahedra renumbered over them."""
    ids, inverse = np.unique(tets, return_inverse=True)
    return ids, inverse.reshape(tets.shape)


def tube_mesh(
    rings: int = 4, wall_rings: int = 2, layers: int = 25
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Structured blood core and wall annulus extruded along z.

    Returns the shared points and the fluid and wall tetrahedra (about 10k
    each with the defaults).
    """
    core = disk(RADIUS, rings)
    rim = core[-8 * rings :]
    xy = np.concatenate(
        [core]
        + [
            rim * (1 + THICKNESS / RADIUS * k / wall_rings)
            for k in range(1, wall_rings + 1)
        ]
    )
    triangles = np.sort(Delaunay(xy).simplices, axis=1)
    radial = np.linalg.norm(xy, axis=1)[triangles]
    fluid = np.all(radial < RADIUS * (1 + 1e-9), axis=1)
    assert np.all(fluid ^ np.all(radial > RADIUS * (1 - 1e-9), axis=1))
    points, fluid_tets = extrude(xy, triangles[fluid], LENGTH, layers)
    return points, fluid_tets, extrude(xy, triangles[~fluid], LENGTH, layers)[1]


def tube_wall(points: np.ndarray, tets: np.ndarray) -> WarpHyperelasticWall:
    """Wall with clamped end annuli and no tether."""
    ids, local = compact(tets)
    z = points[ids, 2]
    return WarpHyperelasticWall(
        points[ids],
        local,
        (z < 1e-12) | (z > LENGTH - 1e-12),
        young_modulus=YOUNG,
        poisson_ratio=POISSON,
    )


def lame_compliance() -> float:
    """Plane-strain thick-wall inner radius change per pressure (m/Pa)."""
    a, b = RADIUS, RADIUS + THICKNESS
    return (
        a * (1 + POISSON) * ((1 - 2 * POISSON) * a**2 + b**2) / (YOUNG * (b**2 - a**2))
    )


@pytest.mark.requires_gpu
def test_wall_matches_lame_thick_wall() -> None:
    """Inner radius change under 100 Pa matches the Lame solution within 5%.

    Prestressed by the same load, the undeformed tube is then in equilibrium.
    """
    require_cudss()
    points, _, solid = tube_mesh()
    wall = tube_wall(points, solid)
    try:
        faces = outer_faces(wall.tetrahedra)
        radial = np.linalg.norm(wall.points[:, :2], axis=1)
        inner = faces[np.all(radial[faces] < RADIUS * (1 + 1e-9), axis=1)]
        # Solid faces point into the lumen; the blood pressure pushes outward.
        load = wall.pressure_load(inner[:, [0, 2, 1]], 100.0)
        result = wall.solve(load)
        assert result["residual"] <= 1e-6
        nodes = np.flatnonzero(
            (radial < RADIUS * (1 + 1e-9))
            & (np.abs(wall.points[:, 2] - LENGTH / 2) < LENGTH / 6)
        )
        displacement = wall.displacement()[nodes]
        outward = np.sum(displacement[:, :2] * wall.points[nodes, :2], axis=1)
        measured = float(np.mean(outward / radial[nodes]))
        expected = 100.0 * lame_compliance()
        print(f"Lame: measured {measured:.4e} m, expected {expected:.4e} m")
        assert abs(measured / expected - 1) < 0.05
        wall.prestress(load)
        wall.solve(load)
        assert np.abs(wall.displacement()).max() < 1e-3 * measured
    finally:
        wall.close()
