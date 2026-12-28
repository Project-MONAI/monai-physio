"""Shared parameters for the Chest-CT tutorials.

Chest-CT is one ungated breath-hold 3D chest CT (``data/Chest-CT/Chest-CT.mha``).
Tutorial 13 segments and animates it; Tutorials 19-21 simulate blood flow in
the aorta of Tutorial 13's merged labelmap, driven by the left-ventricle (LV)
volume of its warped labelmaps.  This module holds what they share: the
segmenter whose label ids the merged labelmap carries, the organ names the
tutorials select (never the ids, which belong to the segmenter), the paths of
Tutorial 13's output, the example patient inputs of the flow simulations, the
reference LV volume curve of test runs, the run settings of each flow tutorial
and the CT that their USD files show behind the aorta.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import itk
import numpy as np
from parameters_base import ParametersBase
from pxr import Usd

from monai_physio import (
    AnatomyTaxonomy,
    ConvertImageToUSD,
    SegmentAnatomyBase,
    SegmentNVSegmentCTMRI,
)
from monai_physio.aorta import (
    AortaFlowParameters,
    AortaProcessFlow,
    AortaProcessFlowUSD,
)
from monai_physio.usd_schema import write_attributes


@dataclass(frozen=True)
class ParametersChest3DCT(ParametersBase):
    """Settings shared by the Chest-CT tutorials.

    Attributes:
        segmenter_class: Segmenter of the chest labelmap; Tutorial 13 writes
            its merged labelmap under this segmenter's ids.
        heart_organ_names: Organ name of the heart segmenter (Tutorial 13's
            Simpleware heart) -> name of the chest segmenter's organ it is
            written as in the merged labelmap.
        mediastinal_tissue_name: Chest organ the chest segmenter's own heart
            labels are demoted to before the Simpleware heart is painted in.
        aorta_organ_names: Chest organs whose union is the aortic lumen.
        branch_organ_names: Aortic arch branch (brachiocephalic trunk, left
            common carotid and left subclavian artery) -> chest organ.
        lv_organ_names: Chest organs whose union is the LV cavity.
        heart_rate_bpm: Example patient heart rate.
        systolic_pressure_mmhg: Example patient systolic blood pressure, an
            input the flow tutorials calibrate their outlets to.
        diastolic_pressure_mmhg: Example patient diastolic blood pressure.
        flow_1d_ns_beats: Heart beats Tutorial 19 simulates.
        flow_3d_ns_beats: Heart beats Tutorial 20 simulates.
        flow_3d_ns_dt_s: Tutorial 20's solver time step.
        fsi_ns_beats: Heart beats Tutorial 21 simulates.
        fsi_ns_dt_s: Tutorial 21's solver time step.
        fsi_ns_spacing_mm: Grid spacing of the prepared geometry of
            Tutorials 21 and 23, which sets their mesh size.
        element_size_mm: Lumen element size of Tutorials 20, 21 and 23.
        flow_3d_lb_beats: Heart beats Tutorial 22 simulates.
        flow_3d_lb_dt_s: Tutorial 22's series and inflow sample interval.
        lattice_spacing_mm: Lattice spacing of Tutorials 22 and 23.
        fsi_lb_beats: Heart beats Tutorial 23 simulates.
        fsi_lb_dt_s: Tutorial 23's coupling step and series interval.
        frame_interval_s: Interval of the fields Tutorials 20-23 save.
        share_case: Whether the USD files of Tutorials 19-23 refer to one case
            file with the aorta and the chest CT, instead of holding both each.
    """

    segmenter_class: type[SegmentAnatomyBase] = SegmentNVSegmentCTMRI
    heart_organ_names: dict[str, str] = field(
        default_factory=lambda: {
            "left_ventricle": "ventricle_left",
            "right_ventricle": "ventricle_right",
            "left_atrium": "atrium_left",
            "right_atrium": "atrium_right",
            "myocardium": "ventricle_myocardium_left",
            "heart": "heart",
        }
    )
    mediastinal_tissue_name: str = "mediastinal_tissue"
    aorta_organ_names: tuple[str, ...] = ("aorta",)
    branch_organ_names: dict[str, str] = field(
        default_factory=lambda: {
            "BCT": "brachiocephalic_trunk",
            "LCCA": "common_carotid_artery_left",
            "LSA": "subclavian_artery_left",
        }
    )
    lv_organ_names: tuple[str, ...] = ("ventricle_left",)

    heart_rate_bpm: float = 60.0
    systolic_pressure_mmhg: float = 112.0
    diastolic_pressure_mmhg: float = 78.0

    flow_1d_ns_beats: int = 3
    flow_3d_ns_beats: int = 3
    flow_3d_ns_dt_s: float = 0.005
    fsi_ns_beats: int = 3
    fsi_ns_dt_s: float = 0.0025
    fsi_ns_spacing_mm: float = 1.25
    element_size_mm: float = 2.0
    flow_3d_lb_beats: int = 3
    flow_3d_lb_dt_s: float = 0.001
    lattice_spacing_mm: float = 1.0
    fsi_lb_beats: int = 3
    fsi_lb_dt_s: float = 0.0025
    frame_interval_s: float = 0.03
    share_case: bool = False

    # ---- Segmentation -------------------------------------------------------

    def segmenter(self, log_level: int | str = logging.INFO) -> SegmentAnatomyBase:
        """Return the chest segmenter; constructing it downloads nothing."""
        return self.segmenter_class(log_level=log_level)

    def aorta_label_ids(self, taxonomy: AnatomyTaxonomy) -> tuple[int, ...]:
        """Return the labels of :attr:`aorta_organ_names` in *taxonomy*."""
        return tuple(taxonomy.label_id(name) for name in self.aorta_organ_names)

    def branch_label_ids(self, taxonomy: AnatomyTaxonomy) -> dict[str, int]:
        """Return branch name -> label of :attr:`branch_organ_names`."""
        return {
            branch: taxonomy.label_id(name)
            for branch, name in self.branch_organ_names.items()
        }

    def lv_label_ids(self, taxonomy: AnatomyTaxonomy) -> list[int]:
        """Return the labels of :attr:`lv_organ_names` in *taxonomy*."""
        return [taxonomy.label_id(name) for name in self.lv_organ_names]

    def heart_label_remap(
        self, heart_taxonomy: AnatomyTaxonomy, chest_taxonomy: AnatomyTaxonomy
    ) -> dict[int, int]:
        """Return heart segmenter label -> chest segmenter label.

        Args:
            heart_taxonomy: Taxonomy of the heart segmenter.
            chest_taxonomy: Taxonomy of :attr:`segmenter_class`.
        """
        return {
            heart_taxonomy.label_id(heart): chest_taxonomy.label_id(chest)
            for heart, chest in self.heart_organ_names.items()
        }

    # ---- Chest CT -----------------------------------------------------------

    def chest_ct_file(self, test_mode: bool) -> Path:
        """Return the chest CT that Tutorial 13 segments and animates."""
        return self.data_directory(test_mode) / "Chest-CT" / "Chest-CT.mha"

    def add_chest_ct(self, usd_file: str, coronal_mm: float, test_mode: bool) -> None:
        """Add the chest CT to the USD file of a flow simulation.

        Args:
            usd_file: File to add the image to.
            coronal_mm: LPS y coordinate of the coronal slice shown first.
            test_mode: Add the downsampled CT of the test data.
        """
        image = ConvertImageToUSD("chest_ct", [self.chest_ct_file(test_mode)])
        image.set_quantity("attenuation", "[hnsf'U]")
        image.set_dicom_details({"modality": "CT", "body_part_examined": "CHEST"})
        image.set_display(
            planes=("coronal",),
            positions_mm={"coronal": coronal_mm},
            window=(40.0, 400.0),
        )
        image.add_to_usd(usd_file)
        stage = Usd.Stage.Open(usd_file)
        write_attributes(
            stage.GetPrimAtPath(AortaProcessFlowUSD.PART_PATH),
            "PhysioAnatomyAPI",
            {"source_image": "/World/Images/chest_ct"},
        )
        stage.Save()

    def flow_case_file(self, result: Mapping[str, Any], test_mode: bool) -> str | None:
        """Return the case file of the flow simulations, if they share one.

        The first tutorial to run writes it, from the aorta that it prepared. The
        file of a run whose aorta differs, for example on a coarser grid, holds its
        own.

        Args:
            result: Result of a flow workflow.
            test_mode: Use the output directory and the CT of the test data.

        Returns:
            The path, or ``None`` when :attr:`share_case` is false.
        """
        if not self.share_case:
            return None
        directory = self.output_directory(test_mode) / "aorta_flow_case_chest_3d_ct"
        path = directory / "case.usd"
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            # Only a case that has its CT gets the name that other runs look for. Of
            # tutorials that write one at the same time, the first gives it.
            with TemporaryDirectory(dir=directory, ignore_cleanup_errors=True) as own:
                partial = Path(own) / "case.usd"
                AortaProcessFlowUSD().save_case(
                    result["geometry"], result["flow_parameters"], str(partial)
                )
                coronal_mm = result["geometry"]["surface"].bounds[3]
                self.add_chest_ct(str(partial), coronal_mm, test_mode)
                if not path.exists():
                    partial.replace(path)
        return str(path)

    # ---- Tutorial 13 output -------------------------------------------------

    def tutorial_13_directory(self, test_mode: bool) -> Path:
        """Return the directory Tutorial 13 writes its results to."""
        return (
            self.output_directory(test_mode)
            / "tutorial_13_combine_heart_and_lung_motion_chest_3d_ct"
        )

    def merged_labelmap_file(self, test_mode: bool) -> Path:
        """Return Tutorial 13's chest labelmap with the Simpleware heart."""
        return self.tutorial_13_directory(test_mode) / "chest_ct_merged_labelmap.mha"

    def lv_frame_files(self, test_mode: bool) -> list[Path]:
        """Return Tutorial 13's warped labelmaps, one per frame, in order."""
        return sorted(
            self.tutorial_13_directory(test_mode).glob("combined_labelmap_*.mha")
        )

    # ---- Flow inputs --------------------------------------------------------

    def flow_parameters(self) -> AortaFlowParameters:
        """Return the flow parameters with the example patient inputs."""
        return AortaFlowParameters(
            heart_rate_bpm=self.heart_rate_bpm,
            systolic_pressure_mmhg=self.systolic_pressure_mmhg,
            diastolic_pressure_mmhg=self.diastolic_pressure_mmhg,
        )

    @staticmethod
    def reference_lv_volumes_ml() -> np.ndarray:
        """Return reference LV volumes for test-mode runs: three beats, 100 frames.

        This is reference data, not a measurement of the patient.  It follows
        the LV volume of the full-resolution Tutorial 13 labelmaps of the
        Chest-CT scan: end-diastolic 72 mL, end-systolic 40.5 mL (a 31.5 mL
        stroke), ejection over 36% of the beat, a plateau, rapid filling to
        64 mL, diastasis and the atrial kick back to 72 mL.  Volumes move
        between these knots along half-cosines, so the inflow rises and falls
        smoothly.  :meth:`AortaProcessFlow.lv_inflow` retimes it like a
        measured series, to 0.03 s per frame at 60 bpm.  The tutorials use it
        in place of the measured series where the heart barely moves, as in
        the small test-mode run of Tutorial 13.

        Returns:
            LV volume of each of the 100 frames in mL.
        """
        phase_knots = np.array([0.0, 0.09, 0.45, 0.57, 0.81, 0.90, 1.0])
        volume_knots = np.array([72.0, 72.0, 40.5, 40.5, 64.0, 64.0, 72.0])
        phase = np.arange(100) * 3 / 100 % 1.0
        segment = np.searchsorted(phase_knots, phase, side="right") - 1
        start, end = phase_knots[segment], phase_knots[segment + 1]
        blend = (1.0 - np.cos(np.pi * (phase - start) / (end - start))) / 2.0
        low, high = volume_knots[segment], volume_knots[segment + 1]
        return np.asarray(low + (high - low) * blend)

    def lv_volumes_ml(self, test_mode: bool, taxonomy: AnatomyTaxonomy) -> np.ndarray:
        """Return the LV volume of each of Tutorial 13's frames in mL.

        A test run's Tutorial 13 heart, from a 3 mm copy of the scan and a
        briefly trained network, barely moves (about 2 mL), so test mode
        returns :meth:`reference_lv_volumes_ml` instead.  Otherwise the
        frames are read one at a time, since a hundred full-resolution
        labelmaps do not fit in memory together.

        Args:
            test_mode: Return the reference curve.
            taxonomy: Taxonomy of :attr:`segmenter_class`, which names the
                LV label of the frames.
        """
        if test_mode:
            return self.reference_lv_volumes_ml()
        return np.asarray(
            AortaProcessFlow.lv_volumes_ml(
                (itk.imread(str(frame)) for frame in self.lv_frame_files(test_mode)),
                self.lv_label_ids(taxonomy),
            )
        )


#: The single instance every Chest-CT tutorial imports.
CHEST_3D_CT = ParametersChest3DCT()
