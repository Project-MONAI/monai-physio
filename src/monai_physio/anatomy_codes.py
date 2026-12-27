"""SNOMED CT codes of the organs that the segmenters name.

:func:`snomed_ct_codes` gives the codes of an organ name of any
:class:`monai_physio.AnatomyTaxonomy`. All of them are codes that the DICOM
standard uses. A name whose meaning has no such code, such as a tumor or a gyrus,
has none here, rather than the code of something near it.

This module is pure stdlib.
"""

from __future__ import annotations

import re

#: SNOMED CT qualifiers of the side of an organ whose code does not say it.
_SIDES = {"left": "7771000", "right": "24028007"}

#: Codes that say the side: (name without the side, side) -> code.
_SIDED = {
    ("atrial_appendage", "left"): "33626005",
    ("atrium", "left"): "82471001",
    ("atrium", "right"): "73829009",
    ("breast", "left"): "80248007",
    ("breast", "right"): "73056007",
    ("common_carotid_artery", "left"): "113263003",
    ("common_carotid_artery", "right"): "65355003",
    ("coronary_artery", "left"): "50018008",
    ("coronary_artery", "right"): "13647002",
    ("lung_middle_lobe", "right"): "72481006",
    ("subclavian_artery", "left"): "85235006",
    ("subclavian_artery", "right"): "29700009",
    ("thyroid", "left"): "79163004",
    ("thyroid", "right"): "29565003",
    ("ventricle", "left"): "87878005",
    ("ventricle", "right"): "53085002",
    ("ventricle_myocardium", "left"): "49848007",
}

#: Codes of names without a side, or whose side is a second code.
_CODES = {
    "3rd_ventricle": "49841001",
    "4th_ventricle": "35918002",
    "accumbens_area": "427667007",
    "adrenal_gland": "23451007",
    "airway": "89187006",
    "amygdala": "4958002",
    "aorta": "15825003",
    "bladder": "89837001",
    "bone": "272673000",
    "brachiocephalic_trunk": "12691009",
    "brachiocephalic_vein": "8887007",
    "brain": "12738006",
    "brain_stem": "119238007",
    "caudate": "11000004",
    "celiac_trunk": "57850000",
    "cerebellum_exterior": "25991003",
    "cerebellum_white_matter": "33060004",
    "cerebral_white_matter": "68523003",
    "cheek": "60819002",
    "chiasm": "244453006",
    "clavicula": "51299004",
    "colon": "71854001",
    "costal_cartilages": "50016007",
    "duodenum": "38848004",
    "ent_entorhinal_area": "3937002",
    "esophagus": "32849002",
    "ethmoid_bone": "52374004",
    "eye": "81745001",
    "eyeball": "79652003",
    "fat": "55603005",
    "femur": "71341001",
    "gallbladder": "28231008",
    "heart": "80891009",
    "hippocampus": "5366008",
    "humerus": "85050009",
    "iliac_artery": "10293006",
    "iliac_vena": "244411005",
    "inf_lat_vent": "53118009",
    "inferior_vena_cava": "64131007",
    "internal_auditory_canal": "361078006",
    "kidney": "64033007",
    "larynx": "4596009",
    "larynx_glottic": "1307006",
    "larynx_supraglot": "119255006",
    "lateral_ventricle": "66720007",
    "lens": "78076003",
    "liver": "10200004",
    "lung": "39607008",
    "lung_arteries": "81040000",
    "lung_lower_lobe": "90572001",
    "lung_upper_lobe": "45653009",
    "lung_veins": "122972007",
    "mandible": "91609006",
    "mastoid": "59066005",
    "middle_ear": "25342003",
    "optic_nerve": "18234004",
    "oral_cavity": "74262004",
    "pallidum": "14738005",
    "pancreas": "15776009",
    "parotid": "45289007",
    "pituitary": "56329008",
    "prostate": "41216001",
    "prostate_peripheral_zone": "279706003",
    "prostate_transitional_zone": "399384005",
    "pulmonary_artery": "81040000",
    "pulmonary_vein": "122972007",
    "putamen": "89278009",
    "rectum": "34402009",
    "rib": "113197003",
    "sacrum": "54735007",
    "scapula": "79601000",
    "skin": "39937001",
    "body_skin": "39937001",
    "skull": "89546000",
    "small_bowel": "30315005",
    "spinal_cord": "2748008",
    "spleen": "78961009",
    "sternum": "56873002",
    "stomach": "69695003",
    "submandibular": "54019009",
    "superior_vena_cava": "48345005",
    "temporal_lobe": "78277001",
    "temporomandibular_joint": "53620006",
    "thalamus_proper": "42695009",
    "thymus": "9875009",
    "thyroid_gland": "69748006",
    "tissue_skeletal_muscle": "127954009",
    "trachea": "44567001",
    "urinary_bladder": "89837001",
    "vertebra_c1": "14806007",
    "vertebra_c2": "39976000",
    "vertebra_c3": "113205007",
    "vertebra_c4": "5329002",
    "vertebra_c5": "36978003",
    "vertebra_c6": "36054005",
    "vertebra_c7": "87391001",
    "vertebra_t1": "64864005",
    "vertebra_t2": "53733008",
    "vertebra_t3": "1626008",
    "vertebra_t4": "73071006",
    "vertebra_t5": "56401006",
    "vertebra_t6": "45296009",
    "vertebra_t7": "62487009",
    "vertebra_t8": "11068009",
    "vertebra_t9": "82687006",
    "vertebra_t10": "7610001",
    "vertebra_t11": "12989004",
    "vertebra_t12": "23215003",
    "vertebra_l1": "66794005",
    "vertebra_l2": "14293000",
    "vertebra_l3": "36470004",
    "vertebra_l4": "11994002",
    "vertebra_l5": "49668003",
}


def snomed_ct_codes(organ_name: str) -> tuple[str, ...]:
    """Return the SNOMED CT codes of an organ.

    Args:
        organ_name: Name in a segmenter's taxonomy, such as ``"kidney_left"``,
            ``"left_atrium"`` or ``"vertebrae_T4"``.

    Returns:
        The code of the organ, then that of its side when the first does not say
        it. A rib has the code of any rib: its number is in the name only. Empty
        when DICOM has no code for the organ.
    """
    name = organ_name.lower().removeprefix("highres_")
    words = re.sub(r"^vertebrae_(?=[a-z]\d)", "vertebra_", name).split("_")
    side = next((word for word in words if word in _SIDES), "")
    base = "_".join(word for word in words if word != side)
    base = re.sub(r"^rib_\d+$", "rib", base)
    if (base, side) in _SIDED:
        return (_SIDED[base, side],)
    if base not in _CODES:
        return ()
    code = _CODES[base]
    return (code, _SIDES[side]) if side else (code,)
