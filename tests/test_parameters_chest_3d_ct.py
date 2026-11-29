"""Tests for the shared Chest-CT tutorial parameters.

The label ids Tutorials 13 and 19-21 use come from organ names resolved in
the segmenters' taxonomies; these tests pin them to the ids the merged
labelmap carries.  Requires the ``[aorta]`` extra (``monai-physio[aorta]``).
"""

from __future__ import annotations

import pytest

pytest.importorskip("skimage")

from parameters_chest_3d_ct import CHEST_3D_CT
from parameters_duke_heart_4d_labelmaps import DUKE_HEART_4D_LABELMAPS

from monai_physio.aorta import AortaProcessFlow


def test_label_ids_resolve_from_organ_names() -> None:
    """The NV-Segment CT/MRI ids of the aorta, branches, LV and remap."""
    taxonomy = CHEST_3D_CT.segmenter().taxonomy
    assert CHEST_3D_CT.aorta_label_ids(taxonomy) == (6,)
    assert CHEST_3D_CT.branch_label_ids(taxonomy) == {
        "BCT": 109,
        "LCCA": 112,
        "LSA": 123,
    }
    assert CHEST_3D_CT.lv_label_ids(taxonomy) == [151]
    assert taxonomy.label_id(CHEST_3D_CT.mediastinal_tissue_name) == 159
    heart_taxonomy = DUKE_HEART_4D_LABELMAPS.segmenter(True).taxonomy
    assert CHEST_3D_CT.heart_label_remap(heart_taxonomy, taxonomy) == {
        1: 151,
        2: 152,
        3: 149,
        4: 153,
        5: 154,
        6: 115,
    }


def test_flow_parameters_hold_the_example_patient() -> None:
    """60 bpm and 112/78 mmHg."""
    flow_parameters = CHEST_3D_CT.flow_parameters()
    assert flow_parameters.heart_rate_bpm == 60.0
    assert flow_parameters.systolic_pressure_mmhg == 112.0
    assert flow_parameters.diastolic_pressure_mmhg == 78.0


def test_reference_lv_volumes_mirror_tutorial_13() -> None:
    """Three 31.5 mL beats from 72 mL, 0.03 s per frame at 60 bpm."""
    volumes = CHEST_3D_CT.reference_lv_volumes_ml()
    assert volumes.shape == (100,)
    assert volumes.max() == pytest.approx(72.0)
    assert volumes.min() == pytest.approx(40.5)
    flux, interval_s = AortaProcessFlow.lv_inflow(volumes, 60.0)
    assert interval_s == pytest.approx(0.03)
    assert AortaProcessFlow._beat_count(volumes) == 3
    assert AortaProcessFlow.beat_start_s(flux, interval_s) == pytest.approx(-0.225)
    assert flux.sum() * interval_s * 1e6 == pytest.approx(3 * 31.5)
    assert flux.max() * 1e6 == pytest.approx(137.0, rel=0.01)


def test_retimed_interval_matches_experiments() -> None:
    """Three beats in 100 frames give the experiments' 0.03 s at 60 bpm."""
    volumes = CHEST_3D_CT.reference_lv_volumes_ml()
    assert AortaProcessFlow.lv_inflow(volumes, 60.0)[1] == pytest.approx(0.03)
    assert AortaProcessFlow.lv_inflow(volumes, 75.0)[1] == pytest.approx(0.024)


def test_test_mode_lv_volumes_are_the_reference_curve() -> None:
    """Test mode reads no frames."""
    taxonomy = CHEST_3D_CT.segmenter().taxonomy
    assert (
        CHEST_3D_CT.lv_volumes_ml(True, taxonomy)
        == CHEST_3D_CT.reference_lv_volumes_ml()
    ).all()
