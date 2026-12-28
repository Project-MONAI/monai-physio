# MONAI Physio roadmap

## Now

- **MP-003 · Export inferred deformation vectors and fields.** Reuse predicted motion in downstream analysis with CSV displacement vectors and spatial and temporal metadata. [#157](https://github.com/Project-MONAI/monai-physio/issues/157)
- **MP-011 · Physiological validation of cardiac and respiratory motion models.** Understand motion accuracy, ejection-fraction error and uncertainty against independent patient measurements. [#165](https://github.com/Project-MONAI/monai-physio/issues/165)
- **MP-017 · Shared visualization framework.** Inspect motion, flow and wall deformation on a common timeline in Python, 3D Slicer and OpenUSD/Omniverse. [#210](https://github.com/Project-MONAI/monai-physio/issues/210)
- **MP-018 · AI-driven tracing of vessel and airway trees.** Obtain centerlines, radii, directions and branch points as labeled artery, vein and airway trees, first in lung CT. [#218](https://github.com/Project-MONAI/monai-physio/issues/218)
- **MP-019 · Flow simulation in vascular networks.** Estimate how pressure and flow change with a blocked, reopened or embolized vessel, for example in stroke and clot removal. [#219](https://github.com/Project-MONAI/monai-physio/issues/219)
- **MP-020 · Cardiac disease from expected versus observed motion.** Localize scar, ischemia, left bundle branch block and other focal or diffuse changes where observed motion departs from predicted motion. [#220](https://github.com/Project-MONAI/monai-physio/issues/220)
- **MP-021 · Interactive real-time blood flow.** Explore flow with Warp particles informed by precomputed 3D solutions, and insert devices such as flow diverters. [#221](https://github.com/Project-MONAI/monai-physio/issues/221)
- **MP-022 · 3D Slicer extensions (ongoing).** Use the major MONAI Physio capabilities in Slicer, with a general-purpose Omniverse/Newton viewer for USD scenes. [#222](https://github.com/Project-MONAI/monai-physio/issues/222)

## Next

- **MP-010 · AI surrogates for physiological flow.** Estimate flow from patient and solver parameters and quantify prediction error, stability and speed against reference simulations. [#164](https://github.com/Project-MONAI/monai-physio/issues/164)
- **MP-023 · USDMedical schema.** Review with the community the schema proposed in [#217](https://github.com/Project-MONAI/monai-physio/pull/217), which describes patient-specific physiological simulations and stores their results in USD, then publish a stable version. [#223](https://github.com/Project-MONAI/monai-physio/issues/223)
- **MP-024 · Brain perfusion as advection and diffusion.** Estimate physical transport quantities from CT perfusion, including the vascular network that supplies the tissue. [#224](https://github.com/Project-MONAI/monai-physio/issues/224)
- **MP-025 · Multi-system cardiac and respiratory motion.** Predict one combined deformation informed by image-derived structures, such as vessel trees, and by health record data. [#225](https://github.com/Project-MONAI/monai-physio/issues/225)

## Proposing work

Use the existing [issue forms][new-issue] and [contributor guide][contributing].
Search existing issues/PRs first; cite an `MP-` identifier when applicable.
Describe the problem/feature and expected benefit and provide specific examples
or details regarding expected inputs, primary and secondary parameters, and
expected outputs.
Questions and early ideas can use [Discussions][discussions] where available.
Do not include private patient data in public reports.

`ROADMAP.md` is the authoritative source. The README links here and Sphinx includes
this file; edit this source rather than maintaining parallel priority lists.

[contributing]: https://github.com/Project-MONAI/monai-physio/blob/main/CONTRIBUTING.md
[new-issue]: https://github.com/Project-MONAI/monai-physio/issues/new/choose
[discussions]: https://github.com/Project-MONAI/monai-physio/discussions
