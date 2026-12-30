"""The ``physio:`` attributes of MONAI Physio USD files.

OpenUSD has prims for geometry, but none for medical images, tissue properties,
what drives a simulation or how it is first shown. MONAI Physio files hold those
in attributes of the namespace ``physio:``, grouped into applied API schemas.
:data:`SCHEMAS` names every attribute and its type; :func:`write_attributes` and
:func:`read_attributes` are the only code that forms their full names.
:func:`write_part`, :func:`write_regions` and :func:`write_material` say what a
prim is, name pieces of its surface and give its physical properties, and
:func:`describe_fields` what its fields are. The meaning of each attribute is
described in ``docs/developer/usd_medical_schema.rst``.

A value that is absent is unknown: exporters write no placeholders.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Optional, Union

import numpy as np
from numpy.typing import NDArray
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt

from .anatomy_codes import snomed_ct_codes
from .anatomy_taxonomy import Tissue, TissueProperty

#: Version of the attributes below, written to every file.
SCHEMA_VERSION = 1
NAMESPACE = "physio"
#: What the name of a primvar that holds a field starts with, as in
#: ``primvars:physio:velocity_m_s``.
FIELD_PREFIX = f"{NAMESPACE}:"
#: Family of the ``GeomSubset`` prims that are the regions of a surface.
REGION_FAMILY = "physioRegion"
#: Family of the ``GeomSubset`` prims that name some of the points of a mesh.
POINT_FAMILY = "physioPoints"
#: Label vocabularies of a part: the organ names of the segmenter, and SNOMED CT.
ORGAN_NAMES = "class"
SNOMED_CT = "snomed_ct"

_Type = Sdf.ValueTypeNames

#: Schema -> property -> type, or ``None`` for a relationship to a prim.
#: ``PhysioFieldAPI`` is applied once per field, with the name of the field, and
#: ``PhysioMaterialAPI`` once per kind of physics, such as ``fluid``.
SCHEMAS: Mapping[str, Mapping[str, Optional[Sdf.ValueTypeName]]] = {
    "PhysioSceneAPI": {
        "schema_version": _Type.Int,
        "cycle": _Type.Token,
        "cycle_period_s": _Type.Double,
        "phase_at_zero_percent": _Type.Double,
        "time_basis": _Type.Token,
    },
    "PhysioFieldAPI": {
        "quantity": _Type.Token,
        "unit": _Type.String,
        "rank": _Type.Token,
        "colormap": _Type.String,
        "display_range": _Type.Double2,
    },
    "PhysioGridAPI": {"dimensions": _Type.Int3},
    "PhysioAnatomyAPI": {
        "label_id": _Type.Int,
        "source_image": None,
    },
    "PhysioMaterialAPI": {
        "model": _Type.Token,
        "density_kg_m3": _Type.Double,
        "viscosity_pa_s": _Type.Double,
        "young_modulus_pa": _Type.Double,
        "poisson_ratio": _Type.Double,
        "wall_thickness_mm": _Type.Double,
    },
    "PhysioConditionAPI": {
        "type": _Type.Token,
        "applies_to": None,
        "flow_m3_s": _Type.Double,
        "interval_flow_m3_s": _Type.DoubleArray,
        "interval_s": _Type.Double,
        "smoothing_s": _Type.Double,
        "proximal_resistance_pa_s_m3": _Type.Double,
        "distal_resistance_pa_s_m3": _Type.Double,
        "compliance_m3_pa": _Type.Double,
        "initial_pressure_pa": _Type.Double,
        "stiffness_pa_m": _Type.Double,
    },
    "PhysioSimulationAPI": {
        "solver": _Type.Token,
        "workflow": _Type.String,
        "software_version": _Type.String,
        "anatomy": None,
        "heart_rate_bpm": _Type.Double,
        "systolic_pressure_mmhg": _Type.Double,
        "diastolic_pressure_mmhg": _Type.Double,
        "start_time_s": _Type.Double,
        "cycles": _Type.Int,
        "dt_s": _Type.Double,
        "frame_interval_s": _Type.Double,
        "element_size_mm": _Type.Double,
        "spacing_mm": _Type.Double,
        "precision": _Type.Token,
        "sound_speed_m_s": _Type.Double,
        "smagorinsky": _Type.Double,
        "geometry_spacing_mm": _Type.Double,
        "margin_mm": _Type.Double,
        "collar_mm": _Type.Double,
        "meshed_wall_thickness_mm": _Type.Double,
    },
    "PhysioImageAPI": {
        "dimensions": _Type.Int3,
        "voxels": _Type.IntArray,
        "voxels_float": _Type.FloatArray,
        "voxels_double": _Type.DoubleArray,
        "voxel_type": _Type.Token,
        "quantity": _Type.Token,
        "unit": _Type.String,
        "role": _Type.Token,
        "phase_percent": _Type.Double,
        "source_time_s": _Type.Double,
    },
    "PhysioDicomAPI": {
        "modality": _Type.Token,
        "series_description": _Type.String,
        "body_part_examined": _Type.String,
        "patient_position": _Type.Token,
        "manufacturer": _Type.String,
        "manufacturer_model_name": _Type.String,
        "slice_thickness_mm": _Type.Double,
        "spacing_between_slices_mm": _Type.Double,
        "kvp_kv": _Type.Double,
        "xray_tube_current_ma": _Type.Double,
        "exposure_time_ms": _Type.Double,
        "convolution_kernel": _Type.String,
        "gantry_detector_tilt_deg": _Type.Double,
        "reconstruction_diameter_mm": _Type.Double,
        "magnetic_field_strength_t": _Type.Double,
        "repetition_time_ms": _Type.Double,
        "echo_time_ms": _Type.Double,
        "flip_angle_deg": _Type.Double,
        "trigger_time_ms": _Type.Double,
        "nominal_percentage_of_cardiac_phase": _Type.Double,
        "window_center": _Type.Double,
        "window_width": _Type.Double,
    },
    "PhysioViewAPI": {
        "camera": None,
        "start_time_s": _Type.Double,
        "rate": _Type.Double,
        "loop": _Type.Bool,
        "play": _Type.Bool,
        "cut_enabled": _Type.Bool,
        "cut_origin_mm": _Type.Double3,
        "cut_normal": _Type.Double3,
        "cut_opacity": _Type.Double,
    },
    "PhysioSurfaceDisplayAPI": {"color_by": _Type.String},
    "PhysioFlowDisplayAPI": {
        "mode": _Type.Token,
        "seeding": _Type.Token,
        "cut_face": _Type.String,
        "max_speed_m_s": _Type.Double,
        "streamline_count": _Type.Int,
        "streamline_length_mm": _Type.Double,
        "arrow_count": _Type.Int,
        "arrow_scale_s": _Type.Double,
        "particle_count": _Type.Int,
        "particle_step_s": _Type.Double,
        "particle_radius_mm": _Type.Double,
        "trail_length": _Type.Int,
    },
    "PhysioImageDisplayAPI": {
        "planes": _Type.TokenArray,
        "axial_mm": _Type.Double,
        "coronal_mm": _Type.Double,
        "sagittal_mm": _Type.Double,
        "window_center": _Type.Double,
        "window_width": _Type.Double,
    },
}

#: Field -> what it is, by the names of ``PhysioFieldAPI``.
FIELDS: Mapping[str, Mapping[str, str]] = {
    "velocity_m_s": {
        "quantity": "velocity",
        "unit": "m/s",
        "rank": "vector",
        "colormap": "turbo",
    },
    "mean_velocity_m_s": {
        "quantity": "velocity",
        "unit": "m/s",
        "rank": "scalar",
        "colormap": "turbo",
    },
    "pressure_pa": {
        "quantity": "pressure",
        "unit": "Pa",
        "rank": "scalar",
        "colormap": "plasma",
    },
    "displacement_m": {
        "quantity": "displacement",
        "unit": "m",
        "rank": "vector",
        "colormap": "viridis",
    },
    "flow_m3_s": {
        "quantity": "flow_rate",
        "unit": "m3/s",
        "rank": "scalar",
        "colormap": "turbo",
    },
}


#: Quantity of a field -> how it can be drawn, the values of the ``mode`` of
#: ``PhysioFlowDisplayAPI``; the last one is shown when a file names none.
FLOW_MODES: Mapping[str, tuple[str, ...]] = {
    "velocity": ("none", "streamlines", "arrows", "particles"),
    "displacement": ("none", "streamlines", "arrows"),
}


def attribute_name(schema: str, name: str, instance: str = "") -> str:
    """Return the full name of an attribute, such as ``physio:image:voxels``.

    Raises:
        ValueError: If :data:`SCHEMAS` has no such attribute.
    """
    if name not in SCHEMAS.get(schema, {}):
        raise ValueError(f"{schema} has no attribute {name}")
    group = schema.removeprefix("Physio").removesuffix("API")
    group = re.sub(r"(?<!^)(?=[A-Z])", "_", group).lower()
    return ":".join(part for part in (NAMESPACE, group, instance, name) if part)


def write_attributes(
    prim: Usd.Prim,
    schema: str,
    values: Mapping[str, Any],
    *,
    instance: str = "",
    time: Optional[float] = None,
) -> None:
    """Apply a schema to a prim and author its attributes.

    Args:
        prim: Prim that carries the attributes.
        schema: A key of :data:`SCHEMAS`.
        values: Attribute name -> value, or prim path for a relationship;
            ``None`` is left out.
        instance: Name of the field or of the physics, for ``PhysioFieldAPI`` and
            ``PhysioMaterialAPI``.
        time: Time code of the values; without one they hold at all times.
    """
    token = f"{schema}:{instance}" if instance else schema
    if token not in prim.GetPrimTypeInfo().GetAppliedAPISchemas():
        prim.AddAppliedSchema(token)
    when = Usd.TimeCode.Default() if time is None else Usd.TimeCode(time)
    for name, value in values.items():
        if value is None:
            continue
        full_name = attribute_name(schema, name, instance)
        value_type = SCHEMAS[schema][name]
        if value_type is None:
            prim.CreateRelationship(full_name, custom=False).SetTargets([value])
        else:
            prim.CreateAttribute(full_name, value_type, custom=False).Set(value, when)


def read_attributes(
    prim: Usd.Prim, schema: str, *, instance: str = ""
) -> dict[str, Any]:
    """Return the authored attributes of a schema, by name.

    A time-sampled attribute gives its first sample, and a relationship the path
    of its prim. The schema need not be registered with OpenUSD, or applied to
    the prim.
    """
    values: dict[str, Any] = {}
    for name, value_type in SCHEMAS[schema].items():
        full_name = attribute_name(schema, name, instance)
        if value_type is None:
            targets = prim.GetRelationship(full_name).GetTargets()
            if targets:
                values[name] = str(targets[0])
            continue
        attribute = prim.GetAttribute(full_name)
        value = attribute.Get(Usd.TimeCode.EarliestTime()) if attribute else None
        if value is not None:
            values[name] = value
    return values


def describe_fields(prim: Usd.Prim, *names: str) -> None:
    """Say what fields of :data:`FIELDS` that a prim has are, and the range of the
    scalar ones over their time samples."""
    for name in names:
        values: dict[str, Any] = dict(FIELDS[name])
        primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(f"{FIELD_PREFIX}{name}")
        samples = primvar.GetAttr().GetTimeSamples()
        if values["rank"] == "scalar" and samples:
            frames = [np.asarray(primvar.Get(time)) for time in samples]
            values["display_range"] = Gf.Vec2d(
                min(float(frame.min()) for frame in frames),
                max(float(frame.max()) for frame in frames),
            )
        write_attributes(prim, "PhysioFieldAPI", values, instance=name)


def write_labels(prim: Usd.Prim, vocabulary: str, labels: Sequence[str]) -> None:
    """Label a prim in a vocabulary, as OpenUSD's ``UsdSemantics.LabelsAPI`` does."""
    prim.AddAppliedSchema(f"SemanticsLabelsAPI:{vocabulary}")
    prim.CreateAttribute(
        f"semantics:labels:{vocabulary}", _Type.TokenArray, custom=False
    ).Set(list(labels))


def read_labels(prim: Usd.Prim, vocabulary: str) -> list[str]:
    """Return the labels of a prim in a vocabulary; empty without any."""
    labels = prim.GetAttribute(f"semantics:labels:{vocabulary}")
    return list(labels.Get() or []) if labels else []


def write_part(prim: Usd.Prim, organ_name: str, label_id: Optional[int] = None) -> None:
    """Say which organ a prim is, by name and by SNOMED CT code.

    Args:
        prim: Prim of the organ.
        organ_name: Name in the taxonomy of the segmenter.
        label_id: Value of the organ in the labelmaps of the segmenter.
    """
    write_labels(prim, ORGAN_NAMES, [organ_name])
    codes = snomed_ct_codes(organ_name)
    # An empty list replaces the codes of the organ that the prim was before.
    if codes or read_labels(prim, SNOMED_CT):
        write_labels(prim, SNOMED_CT, codes)
    if label_id is not None:
        write_attributes(prim, "PhysioAnatomyAPI", {"label_id": label_id})


def write_regions(
    mesh: Union[UsdGeom.Mesh, UsdGeom.TetMesh],
    faces: Mapping[str, NDArray[np.integer[Any]]],
) -> None:
    """Name pieces of a surface, as ``GeomSubset`` prims under it.

    Regions that the prim has already, from a file that it references, and that
    *faces* does not name are deactivated.

    Args:
        mesh: The surface, or a tetrahedral mesh with surface faces.
        faces: Region name -> indices of its faces. No face is in two regions.

    Raises:
        ValueError: If two names give the same prim name.
    """
    regions = {Tf.MakeValidIdentifier(name): index for name, index in faces.items()}
    if len(regions) != len(faces):
        raise ValueError(f"Two of the regions {list(faces)} have the same prim name")
    for name, index in regions.items():
        UsdGeom.Subset.CreateGeomSubset(
            mesh,
            name,
            UsdGeom.Tokens.face,
            Vt.IntArray.FromNumpy(np.asarray(index, dtype=np.int32)),
            REGION_FAMILY,
            UsdGeom.Tokens.nonOverlapping,
        )
    for subset in UsdGeom.Subset.GetGeomSubsets(
        mesh, UsdGeom.Tokens.face, REGION_FAMILY
    ):
        if subset.GetPrim().GetName() not in regions:
            subset.GetPrim().SetActive(False)


def read_regions(
    mesh: Union[UsdGeom.Mesh, UsdGeom.TetMesh],
) -> dict[str, NDArray[np.int32]]:
    """Return the regions of a surface: name -> indices of its faces."""
    return {
        subset.GetPrim().GetName(): np.asarray(subset.GetIndicesAttr().Get())
        for subset in UsdGeom.Subset.GetGeomSubsets(
            mesh, UsdGeom.Tokens.face, REGION_FAMILY
        )
    }


def write_material(
    prim: Usd.Prim,
    physics: str,
    model: str,
    tissue: Tissue,
    values: Mapping[str, Optional[float]],
) -> None:
    """Write how a prim behaves in one kind of physics, with the sources.

    Args:
        prim: Prim that has the material.
        physics: Kind of physics, such as ``"fluid"``, the name of the instance.
        model: Material model, such as ``"newtonian"``.
        tissue: Tissue whose published values :func:`cite` compares with.
        values: Attribute name -> value; ``None`` is unknown and left out.
    """
    values = {name: value for name, value in values.items() if value is not None}
    if not values:
        return
    write_attributes(
        prim, "PhysioMaterialAPI", {"model": model, **values}, instance=physics
    )
    for name in values:
        cite(
            prim.GetAttribute(attribute_name("PhysioMaterialAPI", name, physics)),
            tissue.properties.get(name),
        )


def cite(attribute: Usd.Attribute, known: Optional[TissueProperty]) -> None:
    """Say in ``customData`` of an attribute where its value is from.

    ``source`` is a citation when the value is the default of *known*,
    ``unsourced`` when that default has none, and ``user`` for any other value.
    ``low`` and ``high`` are the published range.
    """
    source = "user"
    if known is not None:
        attribute.SetCustomDataByKey("low", known.low)
        attribute.SetCustomDataByKey("high", known.high)
        if attribute.Get() == known.value:
            source = known.source or "unsourced"
    attribute.SetCustomDataByKey("source", source)
