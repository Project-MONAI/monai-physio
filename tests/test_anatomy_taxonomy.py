"""Unit tests for :class:`monai_physio.AnatomyTaxonomy`.

These tests exercise the pure-data taxonomy in isolation - no ITK, no pxr,
no GPU. They are fast and run unconditionally in the default test suite.
"""

from __future__ import annotations

import pytest

from monai_physio import TISSUES, AnatomyGroup, AnatomyTaxonomy


def test_add_organ_creates_group_lazily() -> None:
    tax = AnatomyTaxonomy()
    assert tax.group_names() == []

    tax.add_organ("heart", 51, "heart")
    assert tax.group_names() == ["heart"]
    assert tax.labels_in_group("heart") == {51: "heart"}


def test_group_names_preserve_insertion_order() -> None:
    tax = AnatomyTaxonomy()
    tax.add_organ("lung", 10, "lung_upper_lobe_left")
    tax.add_organ("heart", 51, "heart")
    tax.add_organ("bone", 91, "skull")
    assert tax.group_names() == ["lung", "heart", "bone"]


def test_labels_in_group_unknown_returns_empty_dict() -> None:
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    assert tax.labels_in_group("does_not_exist") == {}


def test_labels_in_group_returns_copy_not_alias() -> None:
    """Caller mutation of the returned dict must not corrupt the taxonomy."""
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    snapshot = tax.labels_in_group("heart")
    snapshot[999] = "bogus"
    assert tax.labels_in_group("heart") == {51: "heart"}


def test_all_labels_merges_every_group() -> None:
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    tax.add_organ("heart", 61, "atrial_appendage_left")
    tax.add_organ("lung", 10, "lung_upper_lobe_left")
    assert tax.all_labels() == {
        51: "heart",
        61: "atrial_appendage_left",
        10: "lung_upper_lobe_left",
    }


def test_group_for_label_finds_by_organ_name() -> None:
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    tax.add_organ("heart", 61, "atrial_appendage_left")
    tax.add_organ("lung", 10, "lung_upper_lobe_left")
    assert tax.group_for_label("atrial_appendage_left") == "heart"
    assert tax.group_for_label("lung_upper_lobe_left") == "lung"


def test_group_for_label_unknown_falls_back_to_other() -> None:
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    assert tax.group_for_label("not_in_any_group") == "other"


def test_group_for_id_finds_by_id() -> None:
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    tax.add_organ("lung", 10, "lung_upper_lobe_left")
    assert tax.group_for_id(51) == "heart"
    assert tax.group_for_id(10) == "lung"
    assert tax.group_for_id(9999) == "other"


def test_fill_other_group_only_claims_unassigned_ids() -> None:
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    tax.add_organ("lung", 10, "lung_upper_lobe_left")
    tax.fill_other_group(id_range=range(1, 12))

    # Existing assignments untouched.
    assert tax.group_for_id(51) == "heart"
    assert tax.group_for_id(10) == "lung"

    # Unclaimed ids in [1, 12) all landed under 'other' with synthetic names.
    other_labels = tax.labels_in_group("other")
    expected_ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 11}
    assert set(other_labels.keys()) == expected_ids
    for label_id in expected_ids:
        assert other_labels[label_id] == f"other_{label_id}"


def test_fill_other_group_idempotent_for_already_claimed_other() -> None:
    """Calling fill_other_group twice must not duplicate or overwrite."""
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    tax.fill_other_group(id_range=range(50, 53))
    snapshot = dict(tax.labels_in_group("other"))
    tax.fill_other_group(id_range=range(50, 53))
    assert tax.labels_in_group("other") == snapshot


def test_label_id_finds_one_organ_and_rejects_absent_or_ambiguous() -> None:
    """A unique name gives its id; an absent or repeated name raises."""
    tax = AnatomyTaxonomy()
    tax.add_organ("heart", 51, "heart")
    tax.add_organ("lung", 10, "lung_upper_lobe_left")
    tax.add_organ("other", 20, "duplicate")
    tax.add_organ("lung", 21, "duplicate")
    assert tax.label_id("lung_upper_lobe_left") == 10
    assert tax.label_id("heart") == 51
    with pytest.raises(ValueError, match="no label"):
        tax.label_id("aorta")
    with pytest.raises(ValueError, match=r"labels \[20, 21\]"):
        tax.label_id("duplicate")


def test_tissue_properties_have_a_unit_a_range_and_a_source() -> None:
    """Only the external support of the aorta has a default without a source."""
    units = ("_kg_m3", "_pa_s", "_pa", "_pa_m", "_mm", "_ratio")
    unsourced = []
    for name, tissue in TISSUES.items():
        assert tissue.name == name
        for property_name, item in tissue.properties.items():
            assert property_name.endswith(units)
            assert item.low <= item.value <= item.high
            assert item.source or item.range_source
            if item.source is None:
                unsourced.append((name, property_name))
    assert unsourced == [("aortic_wall", "tether_stiffness_pa_m")]


def test_tissues_for_label() -> None:
    """Organs name their tissues; unknown ones and cartilage have none."""
    from monai_physio import SegmentChestTotalSegmentator, SegmentHeartSimpleware

    chest = SegmentChestTotalSegmentator().taxonomy
    expected = {
        "aorta": ["blood", "aortic_wall"],
        "superior_vena_cava": ["blood", "vessel_wall"],
        "lung_upper_lobe_left": ["lung"],
        "lung_airways": [],
        "vertebrae_L3": ["cortical_bone", "trabecular_bone"],
        "costal_cartilages": [],
        "gluteus_maximus_left": ["skeletal_muscle"],
        "liver": ["liver"],
        "spleen": [],
        "not_an_organ": [],
    }
    for label_name, tissues in expected.items():
        assert [t.name for t in chest.tissues_for_label(label_name)] == tissues
    heart = SegmentHeartSimpleware().taxonomy
    assert [t.name for t in heart.tissues_for_label("left_ventricle")] == ["blood"]
    assert [t.name for t in heart.tissues_for_label("myocardium")] == ["myocardium"]


def test_anatomy_group_dataclass_default_organs() -> None:
    group = AnatomyGroup(name="heart")
    assert group.name == "heart"
    assert group.organs == {}


def test_segment_anatomy_base_default_taxonomy_seeded() -> None:
    # Import lazily to avoid pulling itk in test collection if it's unused
    # by sibling tests in this module.
    from monai_physio import SegmentAnatomyBase

    seg = SegmentAnatomyBase()
    assert len(seg.taxonomy.all_labels()) == 0


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
