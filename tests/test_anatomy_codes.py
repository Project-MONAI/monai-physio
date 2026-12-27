"""Tests of the SNOMED CT codes of the organ names."""

from __future__ import annotations

from typing import Any

import pytest
from pydicom.sr._concepts_dict import concepts

from monai_physio import SegmentNVSegmentCTMRI
from monai_physio.anatomy_codes import _CODES, _SIDED, _SIDES, snomed_ct_codes

#: SNOMED CT code -> its meanings in the DICOM standard.
DICOM_CODES: dict[str, set[str]] = {}
_SCT: dict[str, Any] = concepts["SCT"]
for _entries in _SCT.values():
    for _code, (_meaning, _) in _entries.items():
        DICOM_CODES.setdefault(_code, set()).add(_meaning)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("aorta", ["15825003"]),
        ("highres_aorta", ["15825003"]),
        ("kidney_left", ["64033007", "7771000"]),
        ("left_atrium", ["82471001"]),
        ("atrium_left", ["82471001"]),
        ("ventricle_right", ["53085002"]),
        ("subclavian_artery_left", ["85235006"]),
        ("vertebrae_T4", ["73071006"]),
        ("vertebra_L4", ["11994002"]),
        ("vertebrae_c1", ["14806007"]),
        ("rib_left_10", ["113197003", "7771000"]),
        ("rib_1_right", ["113197003", "24028007"]),
        ("bone_lesion", []),
        ("vertebrae", []),
        ("other_100", []),
    ],
)
def test_names_have_their_codes(name: str, expected: list[str]) -> None:
    assert list(snomed_ct_codes(name)) == expected


def test_every_code_is_one_that_dicom_uses() -> None:
    """Only codes of the DICOM standard are part of the package."""
    shipped = {*_CODES.values(), *_SIDED.values(), *_SIDES.values()}
    assert shipped <= set(DICOM_CODES)


def test_the_meaning_of_a_code_is_that_of_the_name() -> None:
    """A word of each name, or its Latin, is in what DICOM calls the code."""
    other: dict[str, str] = {
        "3rd_ventricle": "third",
        "4th_ventricle": "fourth",
        "bladder": "bladder",
        "body_skin": "skin",
        "celiac_trunk": "celiac",
        "clavicula": "clavicle",
        "cerebellum_exterior": "cerebell",
        "cerebellum_white_matter": "cerebell",
        "cerebral_white_matter": "cerebral",
        "ent_entorhinal_area": "entorhinal",
        "iliac_vena": "iliac vein",
        "inf_lat_vent": "horn",
        "internal_auditory_canal": "auditory",
        "larynx_glottic": "glottis",
        "larynx_supraglot": "supraglott",
        "lung_arteries": "pulmonary artery",
        "lung_veins": "pulmonary vein",
        "prostate_transitional_zone": "transition",
        "pallidum": "pallidus",
        "small_bowel": "small",
        "brain_stem": "brain",
    }
    names: dict[str, Any] = dict(_CODES)
    names.update({f"{base}_{side}": code for (base, side), code in _SIDED.items()})
    wrong = {}
    for name, code in names.items():
        meaning = " / ".join(sorted(DICOM_CODES[code])).lower()
        words = [other[name]] if name in other else name.replace("_", " ").split()
        if name.startswith("vertebra_"):
            words = ["vertebra"]
        if name not in other:
            words = [word.rstrip("s") for word in words if word not in ("proper",)]
        if not any(word in meaning for word in words):
            wrong[name] = meaning
    assert not wrong


def test_the_chest_organs_have_codes() -> None:
    """What the chest tutorials show is coded, sides included."""
    taxonomy = SegmentNVSegmentCTMRI().taxonomy
    organs = {
        name
        for group in ("heart", "lung", "major_vessels")
        for name in taxonomy.labels_in_group(group).values()
    }
    without = {name for name in organs if not snomed_ct_codes(name)}
    assert "aorta" in organs
    assert without == {
        "heart_tissue",
        "hepatic_vessel",
        "lung_tumor",
        "portal_vein_and_splenic_vein",
    }
