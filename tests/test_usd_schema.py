"""Tests of the attributes that MONAI Physio adds to USD files."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from pxr import Usd, UsdGeom

from monai_physio.anatomy_taxonomy import TISSUES
from monai_physio.usd_schema import (
    attribute_name,
    read_attributes,
    read_labels,
    read_regions,
    write_attributes,
    write_material,
    write_part,
    write_regions,
)


@pytest.fixture
def prim() -> Iterator[Usd.Prim]:
    stage = Usd.Stage.CreateInMemory()
    yield stage.DefinePrim("/World", "Xform")


def test_attributes_read_back_as_written(prim: Usd.Prim) -> None:
    """Values, relationships and absent values, on a prim with the schema."""
    write_attributes(
        prim,
        "PhysioViewAPI",
        {"camera": "/World/Camera", "start_time_s": 0.5, "loop": True, "rate": None},
    )
    assert prim.GetPrimTypeInfo().GetAppliedAPISchemas() == ["PhysioViewAPI"]
    assert read_attributes(prim, "PhysioViewAPI") == {
        "camera": "/World/Camera",
        "start_time_s": 0.5,
        "loop": True,
    }
    assert prim.GetRelationship("physio:view:camera")
    assert not prim.GetAttribute("physio:view:rate")


def test_a_schema_per_field(prim: Usd.Prim) -> None:
    """Each field has attributes of its own under its name."""
    write_attributes(prim, "PhysioFieldAPI", {"unit": "Pa"}, instance="pressure_pa")
    write_attributes(prim, "PhysioFieldAPI", {"unit": "m/s"}, instance="velocity_m_s")
    assert prim.GetAttribute("physio:field:pressure_pa:unit").Get() == "Pa"
    velocity = read_attributes(prim, "PhysioFieldAPI", instance="velocity_m_s")
    assert velocity == {"unit": "m/s"}


def test_a_time_sampled_attribute_gives_its_first_sample(prim: Usd.Prim) -> None:
    for time in (3, 1, 2):
        write_attributes(
            prim, "PhysioConditionAPI", {"flow_m3_s": 0.1 * time}, time=time
        )
    values = read_attributes(prim, "PhysioConditionAPI")
    assert values == {"flow_m3_s": pytest.approx(0.1)}


def test_an_unknown_attribute_is_refused(prim: Usd.Prim) -> None:
    with pytest.raises(ValueError, match="no attribute patient_name"):
        write_attributes(prim, "PhysioDicomAPI", {"patient_name": "x"})
    with pytest.raises(ValueError, match="no attribute"):
        attribute_name("PhysioNoneAPI", "unit")


def test_material_properties_say_where_they_are_from(prim: Usd.Prim) -> None:
    """A default is cited, another value is the user's, an unknown one is absent."""
    blood = TISSUES["blood"]
    density = blood.properties["density_kg_m3"]
    values = {"density_kg_m3": density.value, "viscosity_pa_s": 0.0042}
    write_material(prim, "fluid", "newtonian", blood, values)
    attribute = prim.GetAttribute("physio:material:fluid:density_kg_m3")
    assert attribute.Get() == density.value
    assert attribute.GetCustomDataByKey("source") == (density.source or "unsourced")
    assert attribute.GetCustomDataByKey("low") == density.low
    viscosity = prim.GetAttribute("physio:material:fluid:viscosity_pa_s")
    assert viscosity.GetCustomDataByKey("source") == "user"
    assert read_attributes(prim, "PhysioMaterialAPI", instance="fluid") == {
        "model": "newtonian",
        **values,
    }
    # A prim has one material per kind of physics; one without values is not written.
    write_material(prim, "solid", "neo_hookean", TISSUES["aortic_wall"], {"x": None})
    assert not read_attributes(prim, "PhysioMaterialAPI", instance="solid")


def test_a_part_has_its_name_and_its_code(prim: Usd.Prim) -> None:
    """The labels are those that OpenUSD's own schema for labels reads."""
    write_part(prim, "kidney_left", 3)
    assert read_labels(prim, "class") == ["kidney_left"]
    assert read_labels(prim, "snomed_ct") == ["64033007", "7771000"]
    assert read_attributes(prim, "PhysioAnatomyAPI") == {"label_id": 3}
    schemas = prim.GetPrimTypeInfo().GetAppliedAPISchemas()
    assert {"SemanticsLabelsAPI:class", "SemanticsLabelsAPI:snomed_ct"} <= set(schemas)
    lesion = prim.GetStage().DefinePrim("/World/Lesion")
    write_part(lesion, "bone_lesion")
    assert read_labels(lesion, "class") == ["bone_lesion"]
    assert read_labels(lesion, "snomed_ct") == []
    assert not lesion.HasAttribute("semantics:labels:snomed_ct")
    # A prim that becomes an organ without a code does not keep the old one.
    write_part(prim, "bone_lesion")
    assert read_labels(prim, "snomed_ct") == []


def test_regions_are_subsets_of_the_faces(prim: Usd.Prim) -> None:
    mesh = UsdGeom.Mesh.Define(prim.GetStage(), "/World/Lumen")
    write_regions(mesh, {"wall": np.array([0, 2, 3]), "root": np.array([1])})
    regions = read_regions(mesh)
    assert list(regions) == ["wall", "root"]
    assert regions["wall"].tolist() == [0, 2, 3]
    # A region that is gone, such as a branch, is not read any more.
    write_regions(mesh, {"wall": np.array([0, 1])})
    regions = read_regions(mesh)
    assert list(regions) == ["wall"] and regions["wall"].tolist() == [0, 1]
    with pytest.raises(ValueError, match="same prim name"):
        write_regions(mesh, {"lsa 1": np.array([0]), "lsa-1": np.array([1])})
