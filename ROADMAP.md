# MONAI Physio roadmap

## Now

- **MP-003 · Export inferred deformation vectors and fields.** Reuse predicted motion in downstream analysis with CSV displacement vectors and spatial and temporal metadata. [#157](https://github.com/Project-MONAI/monai-physio/issues/157)
- **MP-011 · Physiological validation of cardiac and respiratory motion models.** Understand motion accuracy, ejection-fraction error and uncertainty against independent patient measurements. [#165](https://github.com/Project-MONAI/monai-physio/issues/165)
- **MP-017 · Shared visualization framework.** Inspect motion, flow and wall deformation on a common timeline in Python, 3D Slicer and OpenUSD/Omniverse. [#210](https://github.com/Project-MONAI/monai-physio/issues/210)

## Next

- **MP-015 · GPU-accelerated lattice Boltzmann aortic flow simulation (P0).** Compare patient-specific rigid-aorta flow and coupled vessel-wall motion using a solver built on NVIDIA Warp. [#208](https://github.com/Project-MONAI/monai-physio/issues/208)
- **MP-016 · Blood-pressure-calibrated cardiac deformation (P1).** Use patient blood pressure to refine estimated cardiac displacement and assess the change against measured motion. [#209](https://github.com/Project-MONAI/monai-physio/issues/209)
- **MP-010 · AI surrogates for physiological flow.** Estimate flow from patient and solver parameters and quantify prediction error, stability and speed against reference simulations. [#164](https://github.com/Project-MONAI/monai-physio/issues/164)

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
