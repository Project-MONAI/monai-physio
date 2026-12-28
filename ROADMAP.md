# MONAI Physio roadmap

## Now

- **MP-003 · Export inferred deformation vectors and fields.** Reuse predicted motion in downstream analysis. [#157](https://github.com/Project-MONAI/monai-physio/issues/157)
- **MP-011 · Physiological validation of cardiac and respiratory motion models.** Establish the accuracy of the motion models and quantify the uncertainty of their predictions. [#165](https://github.com/Project-MONAI/monai-physio/issues/165)
- **MP-017 · Shared visualization framework.** Inspect motion, flow and wall deformation on a common timeline in Python, 3D Slicer and OpenUSD/Omniverse. [#210](https://github.com/Project-MONAI/monai-physio/issues/210)
- **MP-018 · AI-driven tracing of vessel and airway trees.** Turn the vessels and airways of the lung and other organs into connected trees, with arteries, veins and airways distinguished. [#218](https://github.com/Project-MONAI/monai-physio/issues/218)
- **MP-019 · Flow simulation in vascular networks.** Approximate the effects of stroke, clot removal, embolization and similar events on pressure and flow. [#219](https://github.com/Project-MONAI/monai-physio/issues/219)
- **MP-020 · Cardiac disease from expected versus observed motion.** Localize scar, ischemia, left bundle branch block and other focal and diffuse functional changes. [#220](https://github.com/Project-MONAI/monai-physio/issues/220)
- **MP-021 · Interactive real-time blood flow.** Interact with blood flow as it runs, and insert flow diverters and other devices. [#221](https://github.com/Project-MONAI/monai-physio/issues/221)
- **MP-022 · 3D Slicer extensions (ongoing).** Use the major capabilities of MONAI Physio in Slicer, with a general-purpose Omniverse/Newton viewer for USD. [#222](https://github.com/Project-MONAI/monai-physio/issues/222)

## Next

- **MP-010 · AI surrogates for physiological flow.** Estimate flow without running a full simulation. [#164](https://github.com/Project-MONAI/monai-physio/issues/164)
- **MP-023 · USDMedical schema.** Inform patient-specific physiological simulations and store their results in one format. [#217](https://github.com/Project-MONAI/monai-physio/pull/217) is a proposal for community review. [#223](https://github.com/Project-MONAI/monai-physio/issues/223)
- **MP-024 · Brain perfusion as advection and diffusion.** Model brain perfusion from CT perfusion images, including the vascular networks that supply the tissue. [#224](https://github.com/Project-MONAI/monai-physio/issues/224)
- **MP-025 · Multi-system cardiac and respiratory motion.** Model the motion of heart, lungs and vessels together, informed by patient data. [#225](https://github.com/Project-MONAI/monai-physio/issues/225)

## Proposing work

Use the existing [issue forms][new-issue] and [contributor guide][contributing].
Search [existing issues][issues] and PRs first; cite an `MP-` identifier when applicable.
Describe the problem/feature and expected benefit and provide specific examples
or details regarding expected inputs, primary and secondary parameters, and
expected outputs.
Questions and early ideas can use [Discussions][discussions] where available.
Do not include private patient data in public reports.

`ROADMAP.md` is the authoritative source. The README links here and Sphinx includes
this file; edit this source rather than maintaining parallel priority lists.

[contributing]: https://github.com/Project-MONAI/monai-physio/blob/main/CONTRIBUTING.md
[issues]: https://github.com/Project-MONAI/monai-physio/issues/views/MDQ6VmlldzQ2MDQ2
[new-issue]: https://github.com/Project-MONAI/monai-physio/issues/new/choose
[discussions]: https://github.com/Project-MONAI/monai-physio/discussions
