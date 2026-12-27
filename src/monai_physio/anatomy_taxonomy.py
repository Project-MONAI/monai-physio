"""Pure-data anatomy taxonomy shared by segmenters and USD renderers.

This module defines :class:`AnatomyTaxonomy` and :class:`AnatomyGroup`, a
minimal data type that maps anatomical groups (``heart``, ``lung``, ``bone``,
...) to the organ labels they contain.

The taxonomy is the single source of truth for the label hierarchy. Both
:class:`monai_physio.SegmentAnatomyBase` (which populates one via its
subclasses) and :class:`monai_physio.ProcessUSDAnatomy` (which consumes one
when applying materials) depend on this class. The two consumers do not
depend on each other, which lets either side be used without the other.

It is also the single source of truth for the physical properties of tissues.
:data:`TISSUES` holds each :class:`Tissue` with a default, a published range and
a source per property, and :meth:`AnatomyTaxonomy.tissues_for_label` names the
tissues of an organ. The simulation parameters
(:class:`monai_physio.aorta.AortaFlowParameters`) take their defaults from it.

The class is pure stdlib (`dataclasses`, `typing`); it does not import
``itk``, ``pxr``, or any other heavy dependency.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TissueProperty:
    """One physical property of a tissue: a default, its range and its source.

    Attributes:
        value: Default value, in the unit that ends the property's name.
        low: Low end of the published range, in the same unit.
        high: High end of the published range, in the same unit.
        source: Publication or database that gives *value*; ``None`` when no
            published source for *value* is known.
        range_source: Publications that give *low* and *high*; empty when
            *source* gives them too.
        note: Test conditions and limits of the value.
    """

    value: float
    low: float
    high: float
    source: Optional[str]
    range_source: str = ""
    note: str = ""


@dataclass(frozen=True)
class Tissue:
    """A tissue and its physical properties.

    Attributes:
        name: Tissue name, its key in :data:`TISSUES`.
        properties: Maps a property name that ends in its unit (for example
            ``"density_kg_m3"``) to the property. A property without a usable
            published value is absent.
    """

    name: str
    properties: Mapping[str, TissueProperty]

    def value(self, property_name: str) -> float:
        """Return the default value of *property_name*.

        Raises:
            KeyError: If the tissue has no such property.
        """
        return self.properties[property_name].value


_ITIS = (
    "Baumgartner C et al., IT'IS Database for thermal and electromagnetic "
    "parameters of biological tissues, version 5.0, 2025, "
    "doi:10.13099/VIP21000-05-0"
)
_ZHU = "Zhu Y et al., Front Physiol 2022, doi:10.3389/fphys.2022.913457"
_CUOMO = "Cuomo F et al., PLoS One 2017;12:e0173177, doi:10.1371/journal.pone.0173177"

#: Physical properties of the tissues of the taxonomy, by tissue name.
TISSUES: Mapping[str, Tissue] = {
    tissue.name: tissue
    for tissue in (
        Tissue(
            "blood",
            {
                "density_kg_m3": TissueProperty(
                    1060.0,
                    1025.0,
                    1060.0,
                    _ZHU,
                    range_source=_ITIS,
                    note="Common in flow simulation; the IT'IS average is 1050.",
                ),
                "viscosity_pa_s": TissueProperty(
                    0.004,
                    0.00326,
                    0.00437,
                    _ZHU,
                    range_source="Rosenson RS et al., Clin Chem 1996;42:1189-95",
                    note=(
                        "Newtonian value. The range is the mean of 126 healthy "
                        "adults at 100 and 50 1/s, 37 C; viscosity rises as the "
                        "shear rate falls."
                    ),
                ),
            },
        ),
        Tissue(
            "aortic_wall",
            {
                "density_kg_m3": TissueProperty(
                    1084.0,
                    1077.0,
                    1085.0,
                    "Yokawa K et al., Interdiscip Cardiovasc Thorac Surg "
                    "2024;39:ivae157, doi:10.1093/icvts/ivae157",
                    note="Fixed media of five normal ascending aortas.",
                ),
                "young_modulus_pa": TissueProperty(
                    1.0e6,
                    0.40e6,
                    1.02e6,
                    _CUOMO,
                    note=(
                        "Circumferential stiffness of the thoracic aorta "
                        "linearized at mean pressure, from age 40 to 75; the "
                        "default is that of an older adult."
                    ),
                ),
                "poisson_ratio": TissueProperty(
                    0.45,
                    0.44,
                    0.49,
                    "Pahlevan NM, Gharib M, PLoS One 2011;6:e23106, "
                    "doi:10.1371/journal.pone.0023106",
                    range_source=(
                        "Nolan DR, McGarry JP, Ann Biomed Eng 2016;44:993-1007, "
                        f"doi:10.1007/s10439-015-1417-1; {_ZHU}"
                    ),
                    note=(
                        "A model input; 0.44 is measured in sheep. Uniaxial "
                        "tests of pig arteries give 0.3-0.4 in the plane of the "
                        "wall (doi:10.1016/j.jmbbm.2022.105229)."
                    ),
                ),
                "wall_thickness_mm": TissueProperty(
                    1.5,
                    1.15,
                    1.99,
                    "Mensel B et al., Eur Radiol 2014;24:2038-44, "
                    "doi:10.1007/s00330-014-3188-8",
                    note=(
                        "Ascending aorta: medians 1.46 mm (women) and 1.56 mm "
                        "(men), range from the 5th to the 95th percentile. The "
                        "descending aorta is about 0.2 mm thinner."
                    ),
                ),
                "tether_stiffness_pa_m": TissueProperty(
                    5.0e5,
                    1.5e5,
                    1.45e6,
                    None,
                    range_source=_CUOMO,
                    note=(
                        "Elastic support of the outer surface by the surrounding "
                        "tissue. The range was tuned in a model of the thoracic "
                        "aorta from age 40 to 75, not measured."
                    ),
                ),
            },
        ),
        Tissue(
            "vessel_wall",
            {"density_kg_m3": TissueProperty(1102.0, 1056.0, 1147.0, _ITIS)},
        ),
        Tissue(
            "myocardium",
            {"density_kg_m3": TissueProperty(1081.0, 1059.0, 1143.0, _ITIS)},
        ),
        Tissue(
            "lung",
            {
                "density_kg_m3": TissueProperty(
                    394.0,
                    255.0,
                    604.0,
                    _ITIS,
                    note="Inflated lung; the density falls with inflation.",
                ),
                "poisson_ratio": TissueProperty(
                    0.43,
                    0.30,
                    0.43,
                    "Lai-Fook SJ et al., J Appl Physiol 1976;40:508-13, "
                    "doi:10.1152/jappl.1976.40.4.508",
                    range_source=(
                        "Hoppin FG et al., J Appl Physiol 1975;39:742-51, "
                        "doi:10.1152/jappl.1975.39.5.742"
                    ),
                    note="Inflated dog lungs, small strain.",
                ),
            },
        ),
        Tissue(
            "cortical_bone",
            {
                "density_kg_m3": TissueProperty(1908.0, 1800.0, 2100.0, _ITIS),
                "young_modulus_pa": TissueProperty(
                    18.6e9,
                    15.1e9,
                    22.1e9,
                    "Rho JY et al., J Biomech 1993;26:111-9, "
                    "doi:10.1016/0021-9290(93)90042-d",
                    note=(
                        "Tensile tests of dried specimens; the range is one "
                        "standard deviation either side of the mean."
                    ),
                ),
            },
        ),
        Tissue(
            "trabecular_bone",
            {
                "density_kg_m3": TissueProperty(
                    1178.0, 1080.0, 1350.0, _ITIS, note="Bone with its marrow."
                )
            },
        ),
        Tissue(
            "adipose",
            {
                "density_kg_m3": TissueProperty(911.0, 812.0, 961.0, _ITIS),
                "young_modulus_pa": TissueProperty(
                    1.6e3,
                    0.8e3,
                    2.4e3,
                    "Alkhouli N et al., Am J Physiol Endocrinol Metab "
                    "2013;305:E1427-35, doi:10.1152/ajpendo.00111.2013",
                    note=(
                        "Initial tensile modulus of subcutaneous fat; the range "
                        "is one standard deviation either side of the mean. It "
                        "is about 7 times stiffer near 30% strain."
                    ),
                ),
            },
        ),
        Tissue(
            "skeletal_muscle",
            {
                "density_kg_m3": TissueProperty(1090.0, 1041.0, 1178.0, _ITIS),
                "young_modulus_pa": TissueProperty(
                    62.2e3,
                    51.9e3,
                    72.5e3,
                    "Isogai K et al., J Phys Ther Sci 2022;34:777-83, "
                    "doi:10.1589/jpts.34.777",
                    note=(
                        "Gluteal compression with 5 N; the range is one standard "
                        "deviation either side of the mean. It is about 7 times "
                        "stiffer with 30 N."
                    ),
                ),
            },
        ),
        Tissue(
            "liver",
            {
                "density_kg_m3": TissueProperty(1079.0, 1050.0, 1158.0, _ITIS),
                "young_modulus_pa": TissueProperty(
                    5.49e3,
                    3.90e3,
                    7.08e3,
                    "Roulot D et al., J Hepatol 2008;48:606-13, "
                    "doi:10.1016/j.jhep.2007.11.020",
                    note=(
                        "Transient elastography, small strain; the range is one "
                        "standard deviation either side of the mean."
                    ),
                ),
            },
        ),
    )
}

# Tissues of the organ names the segmenters use. An empty tuple keeps an organ
# out of the tissues of its group.
_ORGAN_TISSUES: Mapping[str, tuple[str, ...]] = {
    **dict.fromkeys(("aorta", "highres_aorta"), ("blood", "aortic_wall")),
    "heart": ("blood", "myocardium"),
    **dict.fromkeys(
        ("myocardium", "highres_myocardium", "ventricle_myocardium_left"),
        ("myocardium",),
    ),
    **dict.fromkeys(
        (
            "left_ventricle",
            "right_ventricle",
            "left_atrium",
            "right_atrium",
            "highres_ventricle_left",
            "highres_ventricle_right",
            "highres_atrium_left",
            "highres_atrium_right",
            "ventricle_left",
            "ventricle_right",
            "atrium_left",
            "atrium_right",
        ),
        ("blood",),
    ),
    **dict.fromkeys(
        (
            "lung",
            "lung_left",
            "lung_right",
            "lung_upper_lobe_left",
            "lung_lower_lobe_left",
            "lung_upper_lobe_right",
            "lung_middle_lobe_right",
            "lung_lower_lobe_right",
        ),
        ("lung",),
    ),
    "liver": ("liver",),
    **dict.fromkeys(
        (
            "fat",
            "tissue_subcutaneous_fat",
            "tissue_torso_fat",
            "tissue_intermuscular_fat",
        ),
        ("adipose",),
    ),
    **dict.fromkeys(
        (
            "muscles",
            "tissue_skeletal_muscle",
            *(
                f"{muscle}_{side}"
                for muscle in (
                    "gluteus_maximus",
                    "gluteus_medius",
                    "gluteus_minimus",
                    "iliopsoas",
                    "autochthon",
                )
                for side in ("left", "right")
            ),
        ),
        ("skeletal_muscle",),
    ),
    **dict.fromkeys(("costal_cartilages", "intervertebral_discs", "bone_lesion"), ()),
}

# Tissues of the other organs of a group.
_GROUP_TISSUES: Mapping[str, tuple[str, ...]] = {
    "major_vessels": ("blood", "vessel_wall"),
    "bone": ("cortical_bone", "trabecular_bone"),
}


@dataclass
class AnatomyGroup:
    """One named anatomy group together with the organ labels it contains.

    Attributes:
        name: Group name (e.g. ``"heart"``, ``"lung"``).
        organs: Maps integer label id to organ name within this group.
    """

    name: str
    organs: dict[int, str] = field(default_factory=dict)


class AnatomyTaxonomy:
    """Mapping of anatomical groups to the organs each group contains.

    Groups are added in insertion order, which determines the order returned
    by :meth:`group_names` and the iteration order of :meth:`all_labels`.

    Example:
        >>> tax = AnatomyTaxonomy()
        >>> tax.add_organ("heart", 51, "heart")
        >>> tax.add_organ("heart", 61, "atrial_appendage_left")
        >>> tax.add_organ("lung", 10, "lung_upper_lobe_left")
        >>> tax.group_for_label("atrial_appendage_left")
        'heart'
        >>> tax.labels_in_group("lung")
        {10: 'lung_upper_lobe_left'}
    """

    OTHER_GROUP = "other"
    """Sentinel group name used by :meth:`fill_other_group` for unclaimed ids."""

    def __init__(self) -> None:
        self._groups: dict[str, AnatomyGroup] = {}

    def add_group(self, name: str) -> AnatomyGroup:
        """Ensure a group exists and return it.

        Args:
            name: Group name.

        Returns:
            The (new or existing) :class:`AnatomyGroup`.
        """
        if name not in self._groups:
            self._groups[name] = AnatomyGroup(name=name)
        return self._groups[name]

    def add_organ(self, group: str, label_id: int, organ_name: str) -> None:
        """Add one organ label to the named group.

        Creates the group if it does not yet exist. Reassigning the same
        label id within the same group is silently allowed (last write wins).
        If the same id is already registered in a *different* group, a warning
        is logged and the new assignment is dropped, so the first registration
        wins and :meth:`group_for_id` remains deterministic.

        Args:
            group: Target group name.
            label_id: Integer label id (e.g. TotalSegmentator class index).
            organ_name: Human-readable organ name.
        """
        for existing in self._groups.values():
            if existing.name == group:
                continue
            if label_id in existing.organs:
                logger.warning(
                    "label_id %d already registered in group %r as %r; "
                    "ignoring duplicate add to group %r as %r",
                    label_id,
                    existing.name,
                    existing.organs[label_id],
                    group,
                    organ_name,
                )
                return
        self.add_group(group).organs[label_id] = organ_name

    def group_names(self) -> list[str]:
        """Return group names in the order they were first added."""
        return list(self._groups.keys())

    def labels_in_group(self, group: str) -> dict[int, str]:
        """Return ``{label_id: organ_name}`` for *group*; empty dict if absent."""
        anatomy_group = self._groups.get(group)
        return dict(anatomy_group.organs) if anatomy_group is not None else {}

    def all_labels(self) -> dict[int, str]:
        """Return the union of every group's organs as a single id→name dict."""
        merged: dict[int, str] = {}
        for anatomy_group in self._groups.values():
            merged.update(anatomy_group.organs)
        return merged

    def group_for_label(self, label_name: str) -> str:
        """Return the group containing *label_name*.

        Falls back to :data:`OTHER_GROUP` if no group contains the name; this
        keeps :class:`monai_physio.ConvertVTKToUSD` happy when it encounters
        labels the segmenter did not classify.
        """
        for anatomy_group in self._groups.values():
            if label_name in anatomy_group.organs.values():
                return anatomy_group.name
        return self.OTHER_GROUP

    def group_for_id(self, label_id: int) -> str:
        """Return the group containing *label_id*; :data:`OTHER_GROUP` if absent."""
        for anatomy_group in self._groups.values():
            if label_id in anatomy_group.organs:
                return anatomy_group.name
        return self.OTHER_GROUP

    def tissues_for_label(self, label_name: str) -> tuple[Tissue, ...]:
        """Return the tissues inside the label *label_name*.

        A label can hold more than one: ``aorta`` holds ``blood`` and
        ``aortic_wall``. The tuple is empty for a label whose tissue
        :data:`TISSUES` does not describe.
        """
        names = _ORGAN_TISSUES.get(label_name)
        if names is None:
            names = _GROUP_TISSUES.get(self.group_for_label(label_name), ())
        return tuple(TISSUES[name] for name in names)

    def label_id(self, organ_name: str) -> int:
        """Return the label id of the organ named *organ_name*.

        Raises:
            ValueError: If no organ or more than one organ has this name.
        """
        ids = [
            label_id
            for anatomy_group in self._groups.values()
            for label_id, name in anatomy_group.organs.items()
            if name == organ_name
        ]
        if len(ids) != 1:
            found = "no label" if not ids else f"labels {sorted(ids)}"
            raise ValueError(f"Organ name {organ_name!r} has {found}; need one")
        return ids[0]

    def fill_other_group(
        self,
        id_range: range = range(1, 256),
        name_template: str = "other_{id}",
    ) -> None:
        """Populate the ``other`` group with any ids not already claimed.

        Called by :class:`monai_physio.SegmentAnatomyBase` subclasses at the
        end of ``__init__`` to mark every id in the segmenter's class index
        space that no specific group claimed.

        Args:
            id_range: Inclusive-lower / exclusive-upper id space to scan.
            name_template: ``str.format`` template for synthetic organ names;
                receives the unclaimed id as ``{id}``.
        """
        claimed_ids: set[int] = set()
        for anatomy_group in self._groups.values():
            if anatomy_group.name == self.OTHER_GROUP:
                continue
            claimed_ids.update(anatomy_group.organs.keys())
        for label_id in id_range:
            if label_id not in claimed_ids:
                self.add_organ(
                    self.OTHER_GROUP, label_id, name_template.format(id=label_id)
                )
